"""BIS and hemodynamic state transitions from the verified ART handoff."""
from pathlib import Path
import gzip
import pickle
import json

import numpy as np
import pandas as pd

from . import bis_model as bis
from .bis_w import warmup_donor
from .hemodynamics import HemodynamicModel

OUT = Path(__file__).resolve().parent.parent / "data"

class Replay:
    """One continuous host clock. Donor selection occurs before comparing actions."""
    def __init__(self,cid,seed=1,rate=.10,selection="conditioned",*,bis_w=None,bis_w_gain=1.0,
                 spi_warmup_seconds=0):
        with gzip.open(OUT/f"case_{cid}"/"integrated_handoff.pkl.gz","rb") as f:
            self.s=pickle.load(f)
        self.cid=cid; self.t=600; self.rate=rate
        self.knots=pd.read_csv(OUT/f"case_{cid}"/"A2.csv")
        self.h=HemodynamicModel(*self.s["hemo_init"]);self.h.state=self.s["hemo_state"].copy()
        self.b=np.array([self.s["B_MAP"],self.s["B_HR"]])
        self.prng=np.random.default_rng()
        self.prng.bit_generator.state=self.s["pf_rng_state"]
        ix=pd.read_csv(OUT/"training_W_index.csv").set_index("caseid")
        bv=ix[["B_MAP","B_HR"]]
        iqr=bv.quantile(.75)-bv.quantile(.25)
        distances=(((bv-self.b)/iqr)**2).sum(axis=1).drop(cid,errors="ignore")
        if bis_w is not None:
            distances=distances.loc[distances.index.isin(bis_w.starts)]
            if distances.empty:
                raise ValueError("No eligible joint BIS/MAP/HR donor for this case")
        neighbors=distances.nsmallest(20).index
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
                    starts=f[f"{c}_starts"] if bis_w is None else bis_w.starts[c]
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
                if spi_warmup_seconds:
                    self.donor,selected_start=warmup_donor(
                        f,candidates,(self.donor,selected_start),self.s,spi_warmup_seconds,rate)
            else:
                raise ValueError(selection)
            self.w,self.sh,self.ce,self.starts=[f[f"{self.donor}_{k}"] for k in ("w","s","ce","starts")]
        self.bis_w = None if bis_w is None else bis_w.values[self.donor]
        if bis_w is not None:
            self.starts = bis_w.starts[self.donor]
        self.bis_w_gain = bis_w_gain
        self.index=None
        self.scale=np.maximum(np.quantile(self.w[self.starts],[.75],axis=0)[0]-
                              np.quantile(self.w[self.starts],[.25],axis=0)[0],1e-6)
        if selected_start is None:
            self.block(wanted)
        else:
            self.index=selected_start
        self.last_y=self.output()

    @property
    def bis_residual(self):
        return 0.0 if self.bis_w is None else self.bis_w_gain * self.bis_w[self.index]

    def bis_output(self):
        baseline = float(np.median(self.s["bis_history"]))
        return float(np.clip(baseline + self.bis_residual, 0, 100))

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

    def step(self,prop,remi,*,samples=None):
        if self.t+10>3600:
            raise ValueError("60-minute A2 support exhausted")
        s=self.s
        for substep in range(10):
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
            if substep == 9:
                if (self.t-600)%600==0:
                    self.block(self.w[self.index])
                else:
                    self.index+=1
            if (s["phaseB_elapsed_sec"]+self.t-600)%60==0:
                bis.assimilate(s["pf_state"],self.bis_output(),pop,self.prng,bis.CFG)
            # Read-only 1 s samples; the donor residual stays on its existing 10 s clock.
            if samples is not None and substep < 9:
                samples.append((self.t, self.bis_output(), *self.output()))
        self.last_y=self.output()
        result = [self.bis_output(), *self.last_y]
        if samples is not None:
            samples.append((self.t, *result))
        return result
