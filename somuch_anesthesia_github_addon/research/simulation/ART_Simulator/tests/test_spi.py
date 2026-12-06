from dataclasses import asdict
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from gymnasium.utils.env_checker import check_env
from art_sim import Simulator, case_ids
from art_spi.core import (Bundle, OnlineSPI, SPIState, drug_rates, DRUGS, CORE,
                          CONTROL_START_SEC, WARMUP_SECONDS, MIN_CALIBRATION_POINTS)
from art_spi.simulator import SPISimulator
from art_spi.env import ARTSPEnv
from tests.reference import notebook as ref


def research_reward():
    return dict(bis_target=50,spi_target=35,map_floor=65,bis_scale=10,spi_scale=15,
                map_scale=10,bis_weight=1,spi_weight=1,map_weight=1,
                action_change_weight=.01,invalid_penalty=100)


def test_unit_conversion_and_rejection():
    x = drug_rates(.1,.2)
    np.testing.assert_allclose(x[:2], [18,36])
    assert np.isnan(x[2:]).all()
    np.testing.assert_allclose(drug_rates(0,0)[:2],[0,0])
    for args in [(-1,0), (np.nan,0), (7,0), (0,float('inf'))]:
        with pytest.raises(ValueError): drug_rates(*args)


def test_histogram_spi_smoothing_exact_notebook():
    rng = np.random.default_rng(71)
    ppga = np.r_[0.,1.,1.,100.,101.,1000.,rng.uniform(0,140,300)]
    hbi = np.r_[240.,2000.,2000.,700.,701.,2000.,rng.uniform(240,2000,300)]
    ppga[20:24]=np.nan; ppga[90]=-1; hbi[150]=2001
    times=np.arange(len(ppga))*5.
    raw,pn,hn=ref.calculate_spi(ppga,hbi)
    smooth=ref.median_ema(times,raw)
    online=SPIState(normalization="original")
    actual=np.array([online.update(t,p,h) for t,p,h in zip(times,ppga,hbi)])
    np.testing.assert_allclose(actual,np.c_[raw,smooth,pn,hn],rtol=0,atol=1e-12,equal_nan=True)
    assert online.hp.total==int(np.isfinite(raw).sum())


def sample_stream(n=400):
    rng=np.random.default_rng(42)
    t=np.arange(1,n+1,dtype=float)
    values=np.c_[80+8*np.sin(t/30),70+3*np.cos(t/20),50+4*np.sin(t/45),
                 .12+.03*np.sin(t/50),.10+.04*np.cos(t/40)]
    # Exercise limited LOCF, first-ever missing values and a >30 s outage.
    values[:12,0]=np.nan
    values[200:244,2]=np.nan
    values[310:319,1]=np.nan
    return t,values


def test_full_stream_matches_notebook_features_forecast_spi(bundle):
    times,values=sample_stream()
    class Capture:
        config,norm=bundle.config,bundle.norm
        def __init__(self):self.inputs=[]
        def predict(self,x):
            self.inputs.append(x.copy())
            return bundle.predict(x)
    capture=Capture(); engine=OnlineSPI(capture,start_time=0,normalization="original")
    results=[]
    for t,(mp,hr,bis,prop,remi) in zip(times,values):
        result=engine.push(t,bis,mp,hr,prop,remi)
        if result:results.append(asdict(result))
    grid=np.arange(5,len(times)+1,5,dtype=float)
    df=pd.DataFrame({'time_s':grid})
    raw=np.c_[values[:,:3],np.array([drug_rates(p,r) for p,r in values[:,3:]])]
    for j,c in enumerate(CORE+DRUGS):
        v,ob,age,_=ref.resample(pd.DataFrame(dict(time_s=times,value=raw[:,j])),grid,30,
                                'median' if j<3 else 'last')
        df[c]=v;df[c+'_observed']=ob;df[c+'_age_s']=age
    n=bundle.norm
    xc,vc=ref.encode(df,CORE,n['input_mean'],n['input_std'])
    xd,vd=ref.encode(df,DRUGS,[n['extra_statistics'][c]['mean'] for c in DRUGS],
                     [n['extra_statistics'][c]['std'] for c in DRUGS],log=True)
    features=np.c_[xc,xd]
    eligible=[];pred=np.full(len(grid),np.nan)
    for e in range(23,len(grid)):
        sl=slice(e-23,e+1)
        if (vc[sl].sum(0)>=math.ceil(.8*24-1e-9)).all() and (vd[sl,0]&(vd[sl,1]|vd[sl,2])).sum()>=math.ceil(.8*24-1e-9):
            eligible.append(features[sl])
            if e+1<len(grid):pred[e+1]=bundle.predict(features[sl])[0]
    np.testing.assert_allclose(capture.inputs,eligible,rtol=0,atol=0)
    actual=pd.DataFrame(results)
    np.testing.assert_allclose(actual.ppga,pred,rtol=0,atol=0,equal_nan=True)
    # Offline 1 s HR LOCF -> 5 s mean -> HBI.
    valid_hr=np.where((values[:,1]>=30)&(values[:,1]<=250),values[:,1],np.nan)
    filled=pd.Series(valid_hr).ffill(limit=30).to_numpy().reshape(-1,5)
    hbi=60000/np.mean(filled,axis=1)
    raw_spi,_,_=ref.calculate_spi(pred,hbi)
    spi=ref.median_ema(grid,raw_spi)
    np.testing.assert_allclose(actual.hbi_ms,hbi,rtol=0,atol=1e-10,equal_nan=True)
    np.testing.assert_allclose(actual.spi_raw,raw_spi,rtol=0,atol=1e-10,equal_nan=True)
    np.testing.assert_allclose(actual.spi,spi,rtol=0,atol=1e-10,equal_nan=True)
    assert np.flatnonzero(actual.valid)[0]==24


def test_no_future_input_and_no_episode_state_leak(bundle):
    a,b=OnlineSPI(bundle,start_time=0),OnlineSPI(bundle,start_time=0)
    for t in range(1,126):
        ra=a.push(t,50,80,70,.1,.1)
        rb=b.push(t,50,80,70,.1,.1)
        if ra and ra.valid:
            assert asdict(ra)==asdict(rb)
    pending=a.pending
    # Diverging future observations cannot change the already-made t=130 PPGA forecast.
    for t in range(126,131):
        ra=a.push(t,40,90,90,.2,.2)
        rb=b.push(t,60,70,50,.01,.01)
    assert ra.ppga==rb.ppga==pending[1]
    assert ra.origin_time_s==rb.origin_time_s==125
    assert ra.hbi_ms!=rb.hbi_ms
    fresh=OnlineSPI(bundle,start_time=0)
    assert fresh.state.hp.total==0 and fresh.pending is None
    with pytest.raises(ValueError):fresh.push(2,50,80,70,.1,.1)


def test_real_art_unchanged_and_timestamped(bundle):
    plain=Simulator(3732);linked=SPISimulator(3732,bundle,bis_w=False)
    assert not linked.observation.spi_valid
    for i in range(30):
        factor=1. if i<13 else (0.8 if i%2 else 1.2)
        p,r=np.array(plain.handoff_rates)*factor
        a=plain.step(prop_mg_s=p,remi_ug_s=r)
        b=linked.step(prop_mg_s=p,remi_ug_s=r)
        np.testing.assert_array_equal([a.bis,a.map_mmhg,a.hr_bpm],[b.bis,b.map_mmhg,b.hr_bpm])
        assert [v['time_s'] for v in linked.last_bins]==[a.maintenance_sec-5,a.maintenance_sec]
        if i>=12:
            assert b.spi_valid and b.spi_origin_sec==b.maintenance_sec-5
            assert 0<=b.spi<=100
    before=linked.base.observation
    with pytest.raises(ValueError):linked.step(prop_mg_s=-1,remi_ug_s=0)
    assert linked.base.observation==before


def test_gym_reproducibility_limits_and_vector_isolation(bundle):
    env=ARTSPEnv(bundle,action_high=[.5,.5],reward=research_reward(),ids=[case_ids('train')[0]],max_episode_steps=2)
    check_env(env,skip_render_check=True)
    a,_=env.reset(seed=1);s1=env.step(np.array([.2,.3],dtype=np.float32))
    b,_=env.reset(seed=1);s2=env.step(np.array([.2,.3],dtype=np.float32))
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(s1[0],s2[0]);assert s1[1:4]==s2[1:4]
    _,_,terminated,truncated,_=env.step(np.array([.2,.3]))
    assert truncated and not terminated
    with pytest.raises(RuntimeError):env.step(np.zeros(2))
    env.reset(seed=1)
    before=env.sim.observation
    with pytest.raises(ValueError):env.step(np.array([1.1,0]))
    assert env.sim.observation==before
    other=ARTSPEnv(bundle,action_high=[.5,.5],reward=research_reward(),ids=[case_ids('train')[0]])
    other.reset(seed=2)
    total=other.sim.engine.state.hp.total
    env.step(np.array([.2,.2]))
    assert other.sim.engine.state.hp.total==total
    with pytest.raises(ValueError):ARTSPEnv(bundle,action_high=[.5,.5],reward=research_reward(),ids=[case_ids('test')[0]])


def test_test_fixture_rejected_for_normal_loading(bundle):
    with pytest.raises(ValueError,match='not a trained'):
        Bundle(bundle.path)


def test_ppo_smoke_with_explicit_test_double(bundle):
    from stable_baselines3 import PPO
    env=ARTSPEnv(bundle,action_high=[.5,.5],reward=research_reward(),ids=[case_ids('train')[0]],max_episode_steps=8)
    agent=PPO('MlpPolicy',env,n_steps=8,batch_size=4,n_epochs=1,seed=7,device='cpu',verbose=0)
    before={k:v.detach().clone() for k,v in agent.policy.state_dict().items()}
    agent.learn(total_timesteps=16)
    assert agent.num_timesteps==16
    assert any(not torch.equal(before[k],v) for k,v in agent.policy.state_dict().items())


def test_exporter_transformer_serialization_and_roundtrip(tmp_path,bundle):
    import shutil
    from export_spi import export
    from tests.reference.transformer_fixture import RolloutModel
    root=tmp_path/'original';run=root/'B_drug';run.mkdir(parents=True)
    shutil.copy(Path(__file__).parent/'reference/transformer_fixture.py',root/'train.py')
    c=dict(bundle.config,d_model=64,latent_dim=32,heads=4,layers=2,dropout=.1)
    torch.manual_seed(3)
    original=RolloutModel(c).eval()
    checkpoint=dict(config=c,norm=bundle.norm,model=original.state_dict(),test_fixture=True)
    torch.save(checkpoint,run/'best.pt')
    out=tmp_path/'exported'
    result=export(run,out)
    assert result['test_fixture'] and result['export_parity']['passed']
    portable=Bundle(out,allow_test_fixture=True)
    x=np.random.default_rng(2).normal(size=(24,28)).astype('float32')
    with torch.inference_mode():
        expected=original(torch.tensor(x[None]))[0].numpy()[0]*bundle.norm['target_std']+bundle.norm['target_mean']
    np.testing.assert_allclose(portable.predict(x),expected,rtol=1e-5,atol=1e-6)
    with pytest.raises(FileExistsError):export(run,out)
    with pytest.raises(ValueError):Bundle(out)


def test_full_episode_and_done_guard(bundle):
    from art_sim.bis_w import default_joint_bank

    bank = default_joint_bank()
    plain=Simulator(2863,bis_w=bank,bis_w_gain=0,spi_warmup_seconds=WARMUP_SECONDS)
    linked=SPISimulator(2863,bundle)
    plain_replay, joint_replay = plain._replay, linked.base._replay
    assert joint_replay.donor != 2863
    changed = False
    for i in range(300):
        p,r=np.asarray(plain.handoff_rates)*(0.9 if i%30<15 else 1.1)
        a=plain.step(prop_mg_s=p,remi_ug_s=r)
        b=linked.step(prop_mg_s=p,remi_ug_s=r)
        assert (plain_replay.donor, plain_replay.index) == (joint_replay.donor, joint_replay.index)
        residual = bank.values[joint_replay.donor][joint_replay.index]
        assert b.bis == np.clip(a.bis + residual, 0, 100)
        np.testing.assert_array_equal([a.map_mmhg,a.hr_bpm],[b.map_mmhg,b.hr_bpm])
        changed |= a.bis != b.bis
    assert changed
    assert linked.done and b.maintenance_sec==3600
    with pytest.raises(RuntimeError):linked.step(prop_mg_s=p,remi_ug_s=r)


def test_joint_donor_supports_fixed_spi_handoff(bundle):
    from art_sim.bis_w import DATA, default_joint_bank, warmup_donor

    unfiltered = Simulator(1690, bis_w=default_joint_bank())
    candidates = [(2848, [205], [0.0]), (3700, [222], [1.0])]
    with np.load(DATA / "training_W.npz", allow_pickle=False) as hemo:
        chosen = warmup_donor(hemo, candidates, (2848, 205), unfiltered._replay.s,
                              WARMUP_SECONDS, .10)
    assert chosen == (3700, 222)
    sim = SPISimulator(1690, bundle)
    observation = sim.warmup()
    assert observation.maintenance_sec == CONTROL_START_SEC
    assert observation.spi_valid and observation.normalization_active
    assert observation.calibration_points >= MIN_CALIBRATION_POINTS


def test_invalid_prediction_terminates_without_fabricated_spi(bundle,monkeypatch):
    env=ARTSPEnv(bundle,action_high=[.5,.5],reward=research_reward(),ids=[case_ids('train')[0]])
    env.reset(seed=8)
    monkeypatch.setattr(bundle,'predict',lambda x:np.full(6,-1.))
    _,reward,terminated,truncated,info=env.step(np.array([.2,.2]))
    assert terminated and not truncated and reward==-100
    assert not info['observation']['spi_valid']
    assert np.isnan(info['observation']['spi'])
    assert info['stop_reason']=='invalid_spi'
