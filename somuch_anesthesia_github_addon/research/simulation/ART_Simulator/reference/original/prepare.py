"""Build ART BIS trajectories and the 10-minute handoff from the pinned RLexp5 notebook."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from collections import deque
import argparse
import ast
import gzip
import hashlib
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ANESTHESIA_PROJECT", "C:/projects/anesthesia_RL"))
NOTE = Path(os.environ.get("RLEXP5_NOTEBOOK", Path.home()/"Downloads/RLexp5_fixed(2).ipynb"))
OUT = HERE/"results"
sys.path.insert(0,str(HERE.parent/"lowstim_run"))
import common


def load_model():
    global CFG, CACHE, CASES_META, _TRACK_LOOKUP
    assert hashlib.sha256(NOTE.read_bytes()).hexdigest()=="4cbc6d2bbbc8155867b72a1346d8029bafee50620c5156bc3c92916cde6dc3dd"
    cells=json.loads(NOTE.read_text(encoding="utf-8"))["cells"]
    for i in [3,5,7,9,12,13,23]:
        tree=ast.parse("".join(cells[i]["source"]))
        if i==3:
            tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Exp5Config"]
        elif i!=5:
            tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name!="cached_csv"]
        exec(compile(tree,str(NOTE)+f":cell{i}","exec"),globals())
    CFG=Exp5Config(train_pf_particles=512,eval_pf_particles=512)
    CACHE=ROOT/"cache/vitaldb"
    CASES_META=pd.read_csv(CACHE/"cases.csv")
    tracks=pd.read_csv(CACHE/"trks.csv")
    global BASE_TRACKS
    BASE_TRACKS=["BIS/BIS","Orchestra/PPF20_RATE","Orchestra/RFTN20_RATE"]
    _TRACK_LOOKUP=tracks[tracks.tname.isin(BASE_TRACKS)].groupby(["caseid","tname"]).tid.agg(list).to_dict()


def cached_csv(endpoint,destination):
    return pd.read_csv(destination)


def calibration(cid,t0):
    df=common.read(cid)
    # Archived means refer to block midpoints. Only whole 10-second pre-handoff blocks.
    g=df.loc[(df.case_time_sec-4.5>=t0)&(df.case_time_sec+4.5<t0+600)].copy()
    ref=common.ref(cid)
    result={}
    for j,y in enumerate(["MAP","HR"]):
        q=g[y+"_A"]/ref[j]
        valid=np.isfinite(q)&(q>0)&np.isfinite(g[y+"_obs"])
        result["n_"+y]=int(valid.sum())
        result["B_"+y]=float(np.median(g.loc[valid,y+"_obs"]/q[valid])) if valid.sum()>=30 else np.nan
    return result,g


def warm(patient,traj,b):
    cid=patient["caseid"]
    seed=phaseB_seed(cid,0)
    snap=run_phaseB_pf(patient,seed,512)["snapshot"]
    # Recover the exact RNG state at t0 by recording it when the upstream code
    # constructs the observer. The caller supplies a single RNG across the boundary.
    rng=warm_rng
    fr=patient["case"]["frame"]
    mi=patient["case"]["info"]["maintenance_start_index"]
    pop=patient["pop"]; p=fr.u_prop_mg_s.to_numpy(); r=fr.u_remi_ug_s.to_numpy()
    trace=[]
    cols=["time_sec","BIS_raw","BIS","u_prop_mg_s","u_remi_ug_s"]
    trace.append([0,snap["last_bis_raw"],snap["last_bis_smooth"],p[mi],r[mi]])
    for t in range(600):
        apply_hidden_theta(snap["true_state"],dyn_theta_at(traj,t),pop)
        advance_mass(snap["remi_x"],r[mi+t],snap["remi_pars"],snap["remi_coeff"])
        ce=float(snap["remi_x"][3,0])
        raw=float(step_state(snap["true_state"],p[mi+t],ce,pop)[0])
        step_state(snap["nominal_state"],p[mi+t],ce,pop)
        step_state(snap["pf_state"],p[mi+t],ce,pop)
        snap["bis_history"].append(float(np.clip(raw,0,100)))
        smooth=float(np.median(snap["bis_history"]))
        if (mi+t+1)%60==0:
            assimilate(snap["pf_state"],smooth,pop,rng,CFG)
        trace.append([t+1,raw,smooth,p[mi+t+1] if t<599 else np.nan,r[mi+t+1] if t<599 else np.nan])
    apply_hidden_theta(snap["true_state"],dyn_theta_at(traj,600),pop)
    snap.update(B_MAP=b["B_MAP"],B_HR=b["B_HR"],last_bis_raw=raw,last_bis_smooth=smooth,
                last_prop_rate=float(p[mi+599]),last_remi_rate=float(r[mi+599]),phaseB_elapsed_sec=mi+600,
                maintenance_elapsed_sec=600,pf_rng_state=rng.bit_generator.state,
                previous_decision_BIS=trace[-11][2])
    assert snap["pf_state"]["x"].shape[1]==512 and np.isfinite(smooth)
    return snap,pd.DataFrame(trace,columns=cols)


def init_worker():
    load_model()
    # Expose the observer initializer's Generator so the original PF update stream
    # continues across t0 without a reseed. Model equations and RNG calls are identical.
    tree=ast.parse("".join(json.loads(NOTE.read_text(encoding="utf-8"))["cells"][23]["source"]))
    f=next(n for n in tree.body if getattr(n,"name","")=="run_phaseB_pf")
    index=next(i for i,n in enumerate(f.body) if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","")=="pf_rng")
    f.body[index+1:index+1]=ast.parse("global warm_rng\nwarm_rng=pf_rng").body
    exec(compile(ast.fix_missing_locations(ast.Module(body=[f],type_ignores=[])),"phaseB","exec"),globals())


def screen(cid):
    art=common.manifest.set_index("caseid").loc[cid]
    row=dict(caseid=cid,split=common.split[cid],t0=float(art.maint_start),handoff=float(art.maint_start+600))
    b,_=calibration(cid,row["t0"])
    row.update(b)
    try:
        case=prepare_case(cid,CFG)
    except ValueError as exc:
        row.update(bis_ok=False,eligible=False,reason=str(exc))
        return row
    assert abs(case["info"]["maintenance_start_case_sec"]-row["t0"])<1e-6
    enough=min(b["n_MAP"],b["n_HR"])>=30
    row.update(bis_ok=True,eligible=enough,reason="ok" if enough else "insufficient_first_10min_hemodynamics")
    return row


def fit(row):
    cid=row["caseid"]
    fn=OUT/f"case_{cid}"
    if (fn/"done.json").exists():
        return json.loads((fn/"done.json").read_text())
    fn.mkdir(exist_ok=True)
    case=prepare_case(cid,CFG)
    pop,_=build_population_center(case["demo"],case["E0"])
    pf=run_phaseA(case,pop,CFG,CFG.seed+cid)
    _,theta=select_joint_theta_star(pf["state"])
    pf["posterior"].to_csv(fn/"A1_posterior.csv",index=False)
    del pf
    patient=dict(case=case,caseid=cid,pop=pop,theta_base=theta)
    traj=run_phaseA2_dyn(patient,CFG,CFG.seed+4_000_000+cid)
    validate_dyn_trajectory(traj,patient,CFG)
    traj.to_csv(fn/"A2.csv",index=False)
    snap,trace=warm(patient,traj,row)
    trace.to_csv(fn/"BIS_warmup.csv",index=False)
    _,g=calibration(cid,row["t0"])
    g[["case_time_sec","MAP_obs","HR_obs","MAP_A","HR_A"]].to_csv(fn/"hemo_warmup.csv",index=False)
    with gzip.open(fn/"handoff.pkl.gz","wb",compresslevel=3) as out:
        pickle.dump(snap,out,protocol=5)
    result={**row,**theta,"BIS_handoff":snap["last_bis_smooth"],
            "A2_knots":len(traj),"A1_particles":10000,"A2_particles":10000,"online_particles":512}
    tmp=fn/"done.tmp"; tmp.write_text(json.dumps(result)); tmp.replace(fn/"done.json")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers,initializer=init_worker) as pool:
        rows=list(pool.map(screen,map(int,common.ids),chunksize=2))
        pd.DataFrame(rows).to_csv(OUT/"screening.csv",index=False)
        keep=[x for x in rows if x["bis_ok"]]
        print("Screening",pd.DataFrame(rows).groupby("split")[["bis_ok","eligible"]].sum().to_dict(),flush=True)
        results=[]
        futures={pool.submit(fit,row):row["caseid"] for row in keep}
        for future in as_completed(futures):
            result=future.result()
            results.append(result)
            print(f"Completed {len(results)}/{len(keep)} case {result['caseid']}",flush=True)
    pd.DataFrame(results).sort_values("caseid").to_csv(OUT/"patients.csv",index=False) if results else pd.DataFrame(columns=["caseid"]).to_csv(OUT/"patients.csv",index=False)
