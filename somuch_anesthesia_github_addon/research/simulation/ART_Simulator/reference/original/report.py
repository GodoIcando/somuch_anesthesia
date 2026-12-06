"""Verify initialization, compare development handoffs and package the research run."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import base64
import gzip
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import prepare as bis
from integration import HERE,OUT,Replay,pk_trace,common


def source_history(cid):
    """Full pre-handoff model BIS and recorded hemodynamics, on their native clocks."""
    folder=OUT/f"case_{cid}"
    case=bis.prepare_case(cid,bis.CFG)
    with gzip.open(folder/"integrated_handoff.pkl.gz","rb") as f:
        snap=pickle.load(f)
    t0=int(case["info"]["maintenance_start_case_sec"])
    onset=int(case["info"]["prop_start_case_sec"])
    fr=case["frame"]
    pop,rem=bis.build_population_center(case["demo"],case["E0"])
    pars=dict(pop,**snap["theta_star"])
    prop=pk_trace(pars,np.r_[np.zeros(onset),fr.u_prop_mg_s.values[:t0-onset+1]])
    r=pk_trace(rem,np.r_[case["preprop_remi_u"],fr.u_remi_ug_s.values[:t0-onset+1]])
    conc=prop[:,3]
    u=conc/pars["Ce50"]+r[:,3]/19.3
    undelayed=pop["E0"]/(1+u**np.where(conc<pars["Ce50"],pop["gamma_low"],pop["gamma_high"]))
    delay=pop["BIS_delay"]+5
    raw=np.interp(np.arange(t0+1)-delay,np.arange(t0+1),undelayed,left=pop["E0"])
    smooth=pd.Series(raw).rolling(15,min_periods=1).median()
    trace=pd.read_csv(folder/"BIS_warmup.csv")
    np.testing.assert_allclose(smooth.iloc[-1],trace.BIS.iloc[0],atol=1e-8)
    pre=pd.DataFrame(dict(case_time_sec=np.arange(t0),BIS_raw=raw[:-1],BIS=smooth.iloc[:-1],
                          u_prop_mg_s=np.r_[np.zeros(onset),fr.u_prop_mg_s.values[:t0-onset]],
                          u_remi_ug_s=np.r_[case["preprop_remi_u"],fr.u_remi_ug_s.values[:t0-onset]]))
    trace=trace.rename(columns={"time_sec":"case_time_sec"})
    trace.case_time_sec+=t0
    full=pd.concat([pre,trace],ignore_index=True)
    measured=pd.read_csv(common.RES/"model_a"/"series"/f"a_{cid}.csv.gz")
    measured=measured.loc[measured.case_time_sec+4.5<t0+600,["case_time_sec","MAP_obs","HR_obs"]]
    return full,measured


def main():
    bis.init_worker()
    screening=pd.read_csv(OUT/"screening.csv")
    screening.loc[screening.n_MAP<30,"B_MAP"]=np.nan
    screening.loc[screening.n_HR<30,"B_HR"]=np.nan
    screening.to_csv(OUT/"screening.csv",index=False)
    patients=pd.DataFrame(json.loads(f.read_text()) for f in OUT.glob("case_*/done.json")).sort_values("caseid")
    ids=set(screening.query("bis_ok").caseid)
    assert set(patients.caseid)==ids and patients.A2_knots.eq(61).all()
    cal=pd.read_csv(OUT/"integrated_calibration.csv").set_index("caseid")
    assert set(cal.index)==set(screening.query("eligible").caseid)
    for i,r in patients.iterrows():
        fn=OUT/f"case_{r.caseid}"
        knots=pd.read_csv(fn/"A2.csv")
        np.testing.assert_array_equal(knots.time_sec,np.arange(0,3601,60))
        np.testing.assert_allclose(knots.loc[0,["ke0","V1","Ce50"]].astype(float),r[["ke0","V1","Ce50"]].astype(float))
        assert np.isfinite(knots[["ke0","V1","Ce50"]]).all().all()
        if r.caseid in cal.index:
            patients.loc[i,["B_MAP","B_HR"]]=cal.loc[r.caseid,["B_MAP","B_HR"]].to_numpy()
    patients.to_csv(OUT/"patients.csv",index=False)
    fig,axes=plt.subplots(3,2,figsize=(11,7),sharex=True,layout="constrained")
    # Assess the transition using development data only. Training and held-out data
    # are prepared without policy evaluation on held-out patients.
    sample=screening.query("eligible and split=='dev'").caseid.iloc[:2].astype(int).tolist()
    checks=[]
    for cid in screening.query("eligible and split=='dev'").caseid:
        env=Replay(int(cid),seed=20261202)
        s=env.s
        jump=env.last_y-s["last_measured"]
        previous=Replay(int(cid),seed=20261202,selection="random_B")
        old_jump=previous.last_y-s["last_measured"]
        checks.append(dict(caseid=cid,donor=env.donor,start=env.index,MAP_jump=jump[0],HR_jump=jump[1],
                           previous_MAP_jump=old_jump[0],previous_HR_jump=old_jump[1],compatible_donors=env.compatible_donors,
                           MAP_last_age=s["last_measured_age_sec"][0],HR_last_age=s["last_measured_age_sec"][1]))
        if cid not in sample:
            continue
        j=sample.index(cid);t0=float(screening.set_index("caseid").at[cid,"t0"])
        full,measured=source_history(cid)
        full.to_csv(OUT/f"history_BIS_{cid}.csv.gz",index=False)
        measured.to_csv(OUT/f"history_hemo_{cid}.csv.gz",index=False)
        prop,rem=s["last_prop_rate"],s["last_remi_rate"]
        alternate=Replay(int(cid),seed=20261202)
        output=[[600,s["last_bis_smooth"],*env.last_y]]
        for k in range(300):
            vals=env.step(prop,rem)
            if k<12:
                other=alternate.step(prop,rem*(1.1 if k>=6 else 1))
                if k<6:
                    np.testing.assert_allclose(vals,other,rtol=0,atol=0)
                if k==11 and rem>0:
                    assert abs(alternate.s["remi_x"][3,0]-s["remi_x"][3,0])>1e-8
            output.append([env.t,*vals])
        assert env.t==3600 and np.isfinite(output).all()
        y=pd.DataFrame(output,columns=["elapsed_sec","BIS","MAP","HR"])
        y.to_csv(OUT/f"constant_infusion_check_{cid}.csv",index=False)
        time=(full.case_time_sec-t0)/60
        axes[0,j].plot(time,full.BIS,color="#087e83",label="Model, recorded infusion")
        for i,sg in enumerate(["MAP","HR"],1):
            axes[i,j].plot((measured.case_time_sec+4.5-t0)/60,measured[sg+"_obs"],color="#253e54",label="Observed")
        for i,sg in enumerate(["BIS","MAP","HR"]):
            ax=axes[i,j];ax.plot(y.elapsed_sec/60,y[sg],color="#c36a31",label="Model, fixed test input")
            ax.axvline(10,color="0.35",ls=":",lw=1)
            ax.set_xlim(0,20);ax.grid(axis="y",alpha=.2)
            ax.set_ylabel(["BIS","MAP (mmHg)","HR (bpm)"][i])
            ax.legend(fontsize=7)
        axes[0,j].set_title(f"ART case {cid}")
        axes[2,j].set_xlabel("Minutes from maintenance onset")
    fig.savefig(OUT/"handoff_examples.png",dpi=140)
    plt.close(fig)
    jumps=pd.DataFrame(checks)
    jumps.to_csv(OUT/"development_handoff_checks.csv",index=False)
    counts=pd.read_csv(OUT/"training_W_index.csv")
    q=jumps[["MAP_jump","HR_jump"]].abs().quantile([.5,.9])
    oldq=jumps[["previous_MAP_jump","previous_HR_jump"]].abs().quantile(.9)
    tol=json.loads((OUT/"handoff_tolerance.json").read_text())
    maxage=jumps[["MAP_last_age","HR_last_age"]].max().to_list()
    report=f"""# ART 유지기 모델 통합과 10분 인계 결과

2026년 12월 2일. 실제 투여 이력에서 시작해 같은 환자의 BIS·혈역학 모델을 10분 인계 시점까지 준비했다.

## 대상과 계산 결과

ART 200례 중 RLexp5의 BIS 적격 기준을 통과한 116명 모두에서 A1과 A2를 각 10,000입자로 계산했다. A1은 전체 분석 기록에서 세 파라미터의 대표 입자를 뽑는다. A2는 이를 시작값으로 유지기 60분간 분별 61개 매듭을 저장한다. 온라인 PF는 512입자로 모의 BIS를 관찰한다. 10분 시점의 물리 상태·온라인 입자·난수 상태를 저장했다.

| 코호트 | 원래 배정 | BIS 적격 | 통합 적격 |
|---|---:|---:|---:|
| 학습 | 120 | 77 | 77 |
| 개발 | 40 | 20 | 19 |
| 최종 보류 | 40 | 19 | 19 |

1차 제외 사유는 전체 BIS 품질 미충족 63명, 유지기 60분 미만 13명, 사전 투여 이력 20분 미만 8명이다. BIS 적격 116명 중 개발 사례 4974는 유효 HR이 19개 10초 구간에만 있어 BIS 전용으로 남겼다. 최종 보류 환자는 고정한 규칙으로 상태만 준비했다.

## 한 에피소드의 시간축

1. 첫 프로포폴 양성 투여 시각에 600초를 더한 시각과 기록된 수술 시작 시각 중 늦은 시각을 유지기 기준 t₀로 한다. ART 200례에서는 모두 수술 시작 메타데이터와 일치했다. 이 시각은 수기 강도를 판정하는 표식이 아니다. RLexp5의 20분 사전 이력, 분석 가능 유지기 60분, BIS 관측률·결측 기준을 유지했다.
2. 최초 기록에서 t₀까지 실제 투여를 재생하고, 선행 레미펜타닐도 포함한다. 모델 BIS를 생성하며 인구집단 PK로 혈역학 상태도 진행시킨다. 측정된 MAP·HR은 유효 구간을 재생한다. 신호가 없던 시점은 결측으로 둔다.
3. t₀부터 600초 미만까지 실측 투여를 그대로 사용한다. BIS는 첫 순간부터 A2를 따라가며 15초 후향 중앙값으로 표시한다. B는 각 신호의 실측값을 그 시점의 AReS 반응 배율 q로 나눈 비율들의 중앙값이다. 첫 10분 안에서 완전히 끝난 10초 블록만 사용하고 각 신호 최소 30개의 유효 블록을 요구한다. 혈역학에서 사용한 프로포폴 농도는 기존에 검증한 인구집단 PK를 유지한다. BIS 쪽 개인화 PK와 투여량·시간축은 공통이고, 레미펜타닐 상태는 공유한다.
4. t₀+600초에서 약물량·효과처 농도, BIS 지연 및 평활화 이력, PF 입자와 갱신 시계, AReS의 혈역학 상태를 이어받는다. 첫 의사결정 관측은 직전 투여로 만들어진 상태다. 이후 10초마다 선택한 두 투여율을 다음 구간에 적용한다. 남은 A2 범위는 50분, 총 300회 행동이다. 각 행동 후 BIS·MAP·HR은 모두 모델에서 산출한다. 정책 관측에서 A1/A2 원본 파라미터, 잔차 제공자 Ce, 미래 실측 투여·신호는 제외한다.

## 혈역학과 인계 검사

MAP = B_MAP × q_MAP + W_MAP. HR = B_HR × q_HR + W_HR − [r/tanh(1)] × tanh[(Ce_sim−Ce_donor)/(1 ng/mL)] × S_HR. 기존 0·5·10·15% 설정을 사용할 수 있다. 아래 인계 검사는 10% 설정으로 진행했다.

첫 10분 기준으로 학습군의 W와 S를 다시 산출했다. 안정된 W 제공자는 {len(counts)}명이다. 처음에는 B가 가까운 학습 제공자 20명 중 한 명을 무작위로 뽑고 그 사람 안에서 시작 잔차를 맞췄다. 개발군에서 큰 인계 단차가 관측돼 첫 구간 배정만 조정했다. 이제 같은 20명 안에서 첫 모델 출력이 인계 직전 관측과 두 신호 모두 학습군의 통상적인 10초 변화폭 안에 드는 제공자와 구간을 차례로 무작위 추출한다. 통상 변화폭은 학습군의 안정 구간에서 절대 10초 변화량을 모아 구한 90백분위(MAP {tol[0]:.2f} mmHg, HR {tol[1]:.2f} bpm)다. 호환 구간이 없으면 두 신호를 이 변화폭으로 표준화한 최대 오차가 가장 작은 창을 쓴다. 이후 10분 블록을 연속 사용 가능하면 그대로 이어가고, 불가능하면 같은 제공자 안에서 직전 잔차에 가까운 안정 구간을 고른다. 정책이 투여를 변경하기 전에 첫 구간을 배정한다.

개발 19명에서 고정 시드 한 번으로 측정한 마지막 유효 실측에서 첫 모델 출력까지 차이의 절댓값은 MAP 중앙값 {q.loc[.5,'MAP_jump']:.2f} mmHg(90백분위 {q.loc[.9,'MAP_jump']:.2f}), HR 중앙값 {q.loc[.5,'HR_jump']:.2f} bpm(90백분위 {q.loc[.9,'HR_jump']:.2f})이었다. 이전 배정에서 90백분위는 각각 {oldq.iloc[0]:.2f} mmHg, {oldq.iloc[1]:.2f} bpm이었다. 개발군 {int((jumps.compatible_donors==0).sum())}명은 두 신호의 기준을 모두 만족하는 창이 없어 최소 오차 창을 사용했다. 직전 각 신호의 마지막 유효 블록이 끝난 뒤 지난 최대 시간은 MAP {maxage[0]:.0f}초, HR {maxage[1]:.0f}초였다. 긴 공백이 있는 사례에서는 이 차이에 실제 경과 시간의 영향도 있다. B 창이 10–20분에서 0–10분으로 바뀌었고 W 시작점 선택도 바뀌어, 이전 29/31 결과는 이번 구성의 분포 검증 성적으로 해석할 수 없다. 이 개발군을 보고 인계 규칙을 수정했으므로 이 결과는 독립 검증 결과가 아니다.

## 인계 전후 두 사례

{sample[0]}와 {sample[1]}는 기존 개발군 순서상 첫 두 통합 적격 사례다. 세로선은 유지기 10분이다. 이후 선은 경계 직전 실제 투여율을 일정하게 유지한 모의 입력의 출력이다. 각 환자에서 50분 전 구간의 출력을 확인했고, 같은 시나리오·초기 상태에서 입력을 갈라보기 전에는 두 실행 결과가 일치했다. PPO 학습이나 정책 성능 평가는 이번 실행에 포함하지 않았다.

![두 개발 사례의 BIS, MAP 및 HR](results/handoff_examples.png)

## 재현 및 파일

기존 프로젝트의 ART 원자료·lowstim_run·lowstim_Bmatched·lowstim_Wdrug·lowstim_HR_attenuation과 원본 RLexp5_fixed(2).ipynb에서 prepare.py → integration.py → report.py 순서로 실행한다. 노트북 경로는 RLEXP5_NOTEBOOK, 데이터 프로젝트 경로는 ANESTHESIA_PROJECT로 정할 수 있다. 환자별 A1_posterior.csv, A2.csv, BIS_warmup.csv, hemo_warmup.csv, 상태 스냅숏을 제공한다. 통합 시 integrated_handoff.pkl.gz와 patients.csv의 B를 사용한다. screening.csv의 B는 기존 AReS 캐시를 이용한 선별값이다. source_history 함수는 임의의 통합 환자에서 유지기 이전까지 포함한 전체 인계 전 이력을 재구성한다. 환자와 제공자 분할, 난수 시드 및 실제로 관측 가능한 시점을 유지해야 한다.
"""
    (HERE/"ART_PPO_Handoff.md").write_text(report,encoding="utf-8")
    import mistune
    html=mistune.create_markdown(plugins=["table"])(report)
    encoded=base64.b64encode((OUT/"handoff_examples.png").read_bytes()).decode()
    html=html.replace('src="results/handoff_examples.png"','src="data:image/png;base64,'+encoded+'"')
    css="body{margin:32px auto;max-width:940px;padding:0 20px;color:#1e3546;font:16px/1.7 system-ui,sans-serif}h2{color:#165660}img{max-width:100%}td,th{padding:5px 14px;border-bottom:1px solid #ccd9df}table{border-collapse:collapse}"
    (HERE/"ART_PPO_Handoff.html").write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>ART PPO 인계</title><style>'+css+'</style><main>'+html+'</main></html>',encoding="utf-8")
    with ZipFile(HERE/"ART_PPO_Handoff.zip","w",ZIP_DEFLATED,compresslevel=4) as archive:
        for path in [*HERE.glob("*.py"),HERE/"ART_PPO_Handoff.md",*OUT.rglob("*")]:
            if not path.is_file() or path.name.endswith(".tmp"):
                continue
            if path.name=="handoff.pkl.gz" and (path.parent/"integrated_handoff.pkl.gz").exists():
                continue
            archive.write(path,path.relative_to(HERE))
    with ZipFile(HERE/"ART_PPO_Handoff.zip") as archive:
        assert archive.testzip() is None
        assert sum(n.endswith("/A2.csv") for n in archive.namelist())==116
        assert sum(n.endswith("/integrated_handoff.pkl.gz") for n in archive.namelist())==115
    print(q.to_string(),flush=True)


if __name__=="__main__":
    main()
