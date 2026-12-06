"""Attach AReS and rebuild the training W bank with first-ten-minute calibration."""
from pathlib import Path
import gzip
import importlib.util
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import dlsim

import prepare as bis
from prepare import common, OUT, HERE


def make_bank():
    spec=importlib.util.spec_from_file_location("hr_model",HERE.parent/"lowstim_HR_attenuation/run.py")
    hr=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hr)
    archive={}
    index=[]
    step_sizes=[]
    with np.load(HERE.parent/"lowstim_Wdrug/results/ce.npz") as ce:
        for cid in common.ids[:120]:
            d=common.read(cid)
            t0=common.manifest.set_index("caseid").at[cid,"maint_start"]
            b,_=bis.calibration(cid,t0)
            bv=np.array([b["B_MAP"],b["B_HR"]])
            w=d[["MAP_obs","HR_obs"]].values-d[["MAP_A","HR_A"]].values/common.ref(cid)*bv
            t=(d.case_time_sec.to_numpy()-t0)/60
            c=ce[str(cid)][:,1]
            cp=d[["Cp_prop","Cp_remi"]].values
            valid=(t>=20)&(t<t.max()-5)&np.isfinite(w).all(axis=1)&np.isfinite(cp).all(axis=1)&np.isfinite(c)
            starts=np.flatnonzero(np.convolve(valid,np.ones(60,dtype=int),"valid")==60)
            cuts=np.r_[False,abs(np.diff(t)*60-10)>.01]
            means=pd.DataFrame(cp).rolling(30).mean().to_numpy()
            starts=np.array([i for i in starts if not cuts[i+1:i+60].any() and
                             (abs(means[i+59]-means[i+29])<[.3,.5]).all()],dtype=int)
            if not len(starts):
                continue
            s,_=hr.detector(w,c,t,valid,.3)
            mask=hr.union_mask(len(t),starts)
            obs=d[["MAP_obs","HR_obs"]].to_numpy()
            step_sizes.append(np.abs(np.diff(obs,axis=0))[mask[1:]&mask[:-1]&~cuts[1:]])
            key=str(cid)
            archive[key+"_w"]=w; archive[key+"_s"]=s[:,1]; archive[key+"_ce"]=c
            archive[key+"_starts"]=starts
            index.append(dict(caseid=cid,B_MAP=bv[0],B_HR=bv[1],windows=len(starts)))
    np.savez_compressed(OUT/"training_W.npz",**archive)
    pd.DataFrame(index).to_csv(OUT/"training_W_index.csv",index=False)
    (OUT/"handoff_tolerance.json").write_text(json.dumps(np.quantile(np.concatenate(step_sizes),.9,axis=0).tolist()))


def pk_trace(par,rate):
    coeff=bis.pk_coefficients(par)
    m=np.eye(4); bis.advance_mass(m,0,par,coeff)
    v=np.zeros(4); bis.advance_mass(v,1,par,coeff)
    return dlsim((m,v[:,None],np.eye(4),np.zeros((4,1)),1),rate)[1]


def attach(cid):
    folder=OUT/f"case_{cid}"
    with gzip.open(folder/"handoff.pkl.gz","rb") as src:
        snap=pickle.load(src)
    case=bis.prepare_case(cid,bis.CFG)
    start=int(case["info"]["prop_start_case_sec"])
    mi=int(case["info"]["maintenance_start_index"]); end=start+mi+600
    t0=end-600; f=case["frame"]
    pop,rem=bis.build_population_center(case["demo"],case["E0"])
    prop_rate=np.r_[np.zeros(start),f.u_prop_mg_s.to_numpy()[:mi+601]]
    rem_rate=np.r_[case["preprop_remi_u"],f.u_remi_ug_s.to_numpy()[:mi+601]]
    a,p=pk_trace(pop,prop_rate),pk_trace(rem,rem_rate)
    np.testing.assert_allclose(a[-1],snap["nominal_state"]["x"][:,0],atol=1e-8)
    np.testing.assert_allclose(p[-1],snap["remi_x"][:,0],atol=1e-8)
    cp=np.stack([a[:,0]/pop["V1"],p[:,0]/rem["V1"]],axis=1)
    r=common.cases.loc[cid]
    h=common.HemodynamicModel(r.age,r.hr0,r.map0,r.sv0)
    y=np.empty((end+1,2))
    y[0]=h.output()[2],h.output()[0]
    for k in range(end):
        hr,_,mp,_,_=h.step(*cp[k],1)
        y[k+1]=mp,hr
    ref=common.ref(cid)
    _,g=bis.calibration(cid,t0)
    obs=g[["MAP_obs","HR_obs"]].values
    windows=(g.case_time_sec.values-4.5).astype(int)[:,None]+np.arange(10)
    assert windows.min()>=t0 and windows.max()<end
    q=y[windows].mean(axis=1)/ref
    b=np.nanmedian(obs/q,axis=0)
    prior=[snap["B_MAP"],snap["B_HR"]]
    snap.update(B_MAP=b[0],B_HR=b[1],hemo_state=h.state.copy(),hemo_ref=ref,
                hemo_init=[r.age,r.hr0,r.map0,r.sv0],hemo_at_handoff=y[-1],
                last_measured=np.array([v[np.isfinite(v)][-1] for v in obs.T]),
                last_measured_age_sec=np.array([end-(windows[np.isfinite(v),-1][-1]) for v in obs.T]))
    tmp=folder/"integrated.tmp"
    with gzip.open(tmp,"wb",compresslevel=3) as out:
        pickle.dump(snap,out,protocol=5)
    tmp.replace(folder/"integrated_handoff.pkl.gz")
    # Replay the full observed lead-in where signals exist, retaining actual gaps.
    g["q_MAP"],g["q_HR"]=q.T
    g[["case_time_sec","MAP_obs","HR_obs","q_MAP","q_HR"]].to_csv(folder/"hemo_warmup.csv",index=False)
    return dict(caseid=cid,B_MAP=b[0],B_HR=b[1],B_MAP_archived_q=prior[0],B_HR_archived_q=prior[1],
                MAP_last=snap["last_measured"][0],HR_last=snap["last_measured"][1],
                MAP_age_sec=snap["last_measured_age_sec"][0],HR_age_sec=snap["last_measured_age_sec"][1])


class Replay:
    """One continuous host clock. Donor selection occurs before comparing actions."""
    def __init__(self,cid,seed=1,rate=.10,selection="conditioned"):
        with gzip.open(OUT/f"case_{cid}"/"integrated_handoff.pkl.gz","rb") as f:
            self.s=pickle.load(f)
        self.cid=cid; self.t=600; self.rate=rate
        self.knots=pd.read_csv(OUT/f"case_{cid}"/"A2.csv")
        self.h=common.HemodynamicModel(*self.s["hemo_init"]);self.h.state=self.s["hemo_state"].copy()
        self.b=np.array([self.s["B_MAP"],self.s["B_HR"]])
        self.prng=np.random.default_rng()
        self.prng.bit_generator.state=self.s["pf_rng_state"]
        ix=pd.read_csv(OUT/"training_W_index.csv").set_index("caseid")
        bv=ix[["B_MAP","B_HR"]]
        iqr=bv.quantile(.75)-bv.quantile(.25)
        neighbors=(((bv-self.b)/iqr)**2).sum(axis=1).drop(cid,errors="ignore").nsmallest(20).index
        rng=np.random.default_rng(seed)
        wanted=self.s["last_measured"]-self.b*self.s["hemo_at_handoff"]/self.s["hemo_ref"]
        selected_start=None
        with np.load(OUT/"training_W.npz") as f:
            if selection=="random_B":
                self.donor=int(rng.choice(neighbors))
            elif selection=="conditioned":
                tolerance=np.array(json.loads((OUT/"handoff_tolerance.json").read_text()))
                candidates=[]
                for c in neighbors:
                    starts=f[f"{c}_starts"]
                    first=f[f"{c}_w"][starts]
                    first[:,1]-=rate*np.tanh(self.s["remi_x"][3,0]-f[f"{c}_ce"][starts])/np.tanh(1)*f[f"{c}_s"][starts]
                    error=np.max(abs(first-wanted)/tolerance,axis=1)
                    candidates.append((c,starts,error))
                allowed=[k for k,(_,_,v) in enumerate(candidates) if v.min()<=1]
                self.compatible_donors=len(allowed)
                k=int(rng.choice(allowed)) if allowed else int(np.argmin([v.min() for _,_,v in candidates]))
                c,starts,err=candidates[k]
                self.donor=int(c)
                selected_start=int(rng.choice(starts[err<=1])) if allowed else int(starts[err.argmin()])
            else:
                raise ValueError(selection)
            self.w,self.sh,self.ce,self.starts=[f[f"{self.donor}_{k}"] for k in ("w","s","ce","starts")]
        self.index=None
        self.scale=np.maximum(np.quantile(self.w[self.starts],[.75],axis=0)[0]-
                              np.quantile(self.w[self.starts],[.25],axis=0)[0],1e-6)
        if selected_start is None:
            self.block(wanted)
        else:
            self.index=selected_start
        self.last_y=self.output()

    def block(self,wanted):
        # A new 10-minute block preferentially continues the same donor record.
        if self.index is not None and self.index+1 in self.starts:
            self.index+=1
            return
        self.index=int(self.starts[np.argmin(np.sum(((self.w[self.starts]-wanted)/self.scale)**2,axis=1))])

    def output(self):
        hr,_,mp,_,_=self.h.output(); idx=self.index
        target=self.b*np.array([mp,hr])/self.s["hemo_ref"]+self.w[idx]
        target[1]-=self.rate*np.tanh(self.s["remi_x"][3,0]-self.ce[idx])/np.tanh(1)*self.sh[idx]
        return target

    def step(self,prop,remi):
        if self.t+10>3600:
            raise ValueError("60-minute A2 support exhausted")
        s=self.s
        for _ in range(10):
            pop=s["pop"]; nom=s["nominal_state"]; rs=s["remi_x"]
            cp=nom["x"][0,0]/pop["V1"],rs[0,0]/s["remi_pars"]["V1"][0]
            self.h.step(*cp,1)
            bis.apply_hidden_theta(s["true_state"],bis.dyn_theta_at(self.knots,self.t),pop)
            bis.advance_mass(rs,remi,s["remi_pars"],s["remi_coeff"])
            ce=float(rs[3,0])
            raw=bis.step_state(s["true_state"],prop,ce,pop)[0]
            bis.step_state(nom,prop,ce,pop);bis.step_state(s["pf_state"],prop,ce,pop)
            s["bis_history"].append(float(np.clip(raw,0,100)))
            self.t+=1
            if (s["phaseB_elapsed_sec"]+self.t-600)%60==0:
                bis.assimilate(s["pf_state"],float(np.median(s["bis_history"])),pop,self.prng,bis.CFG)
        if (self.t-600)%600==0:
            self.block(self.w[self.index])
        else:
            self.index+=1
        self.last_y=self.output()
        return [float(np.median(s["bis_history"])),*self.last_y]


if __name__=="__main__":
    make_bank()
    ids=pd.read_csv(OUT/"screening.csv").query("eligible").caseid.astype(int).tolist()
    with ProcessPoolExecutor(5,initializer=bis.init_worker) as pool:
        res=list(pool.map(attach,ids))
    pd.DataFrame(res).to_csv(OUT/"integrated_calibration.csv",index=False)
