"""A(BIS10+E2+SPI45, 관측 /100) · C(obs20+E2+SPI45) 대 BIS10 · E123 · 인계 투여율 유지 비교표 (2026-12-06).
실행 (프로젝트 루트): python experiments/e2s45/analyze_e2s45.py [--seeds 0 1 2] [--ac-eval eval_dev] [--out results_dev.md]
입력
- A-s<s>, C-s<s>: experiments/e2s45/<ac-eval>_seed<s>/episodes.csv (이어 학습한 모델은 --ac-eval로 다른 폴더 지정)
- BIS10-s<s>, E123-s<s>, hold_handoff: experiments/e123/eval_dev_seed<s>/episodes.csv
  (같은 dev 증례 16명, 같은 평가 seed 0·1·2. hold_handoff는 결정론적이라 seed 0 평가 파일 것을 쓴다)
요약
- 환자 값 = 평가 seed 3개의 중앙값. 학습 seed 통합은 환자별로 학습 seed 평균.
- 표 값은 환자 값의 중앙값 [IQR]. 비교는 환자별 차이의 중앙값과 Wilcoxon 부호순위 검정(양측, 보정 없음).
- 미회복: 시작 BIS<40 에피소드 중 BIS 40에 30초 연속 도달하지 못한 에피소드 수.
- 총 보상은 보상 정의가 달라 비교하지 않는다.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = [  # (열, 설명, 그룹 제한)
    ("all_bis_in_band", "BIS 40–60 유지율 (전체)", None),
    ("all_bis_under40", "BIS<40 시간 비율 (전체)", None),
    ("all_bis_over60", "BIS>60 시간 비율 (전체)", None),
    ("post_bis_in_band", "BIS 40–60 유지율 (회복 뒤)", None),
    ("min_to_40", "BIS 40 회복 시간 (분)", "<40"),
    ("all_spi_in_band", "SPI 25–50 유지율 (전체)", None),
    ("spi_over50_min_5min", "첫 5분 SPI>50 시간 (분)", None),
    ("remi_first_drop", "첫 레미펜타닐 감량 (µg/kg/min, +는 감량)", None),
    ("remi_min_60s", "첫 60초 최저 레미펜타닐 (µg/kg/min)", None),
    ("map_under65_min", "MAP<65 시간 (분)", None),
    ("hr_under50_min", "HR<50 시간 (분)", None),
    ("mean_remi_ugkgmin", "평균 레미펜타닐 (µg/kg/min)", None),
    ("mean_prop_ugkgmin", "평균 프로포폴 (µg/kg/min)", None),
]
POLICIES = ["hold", "BIS10", "E123", "A", "C"]
PAIRS = [("A", "BIS10"), ("C", "BIS10"), ("C", "A"), ("C", "E123")]
ROOT = Path("experiments")


def load(s, ac_eval):
    e = pd.read_csv(ROOT / f"e123/eval_dev_seed{s}/episodes.csv")
    h = pd.read_csv(ROOT / "e123/eval_dev_seed0/episodes.csv")
    n = pd.read_csv(ROOT / f"e2s45/{ac_eval}_seed{s}/episodes.csv")
    parts = [e[e.policy.isin([f"BIS10-s{s}", f"E123-s{s}"])], h[h.policy == "hold_handoff"].assign(policy="hold"),
             n[n.policy.isin([f"A-s{s}", f"C-s{s}"])]]
    ep = pd.concat(parts, ignore_index=True)
    ep["policy"] = ep.policy.str.replace(f"-s{s}", "", regex=False)
    ep["train_seed"] = s
    assert set(ep.policy) == set(POLICIES), set(ep.policy)
    return ep


def group_of(b):
    return np.where(b < 40, "<40", np.where(b > 60, ">60", "40-60"))


def patients(ep, by=("policy", "caseid")):
    num = [c for c, _, _ in METRICS] + ["bis_start"]
    pat = ep.groupby(list(by))[num].median()
    pat["start_group"] = group_of(pat.bis_start)
    return pat


def q(x):
    x = pd.Series(x).dropna()
    return "–" if x.empty else f"{x.median():.3g} [{x.quantile(.25):.3g}–{x.quantile(.75):.3g}]"


def table(pat, ep, group, label):
    grp = pat.xs("BIS10", level="policy")["start_group"]
    cases = grp.index if group == "all" else grp.index[grp == group]
    head = " | ".join(POLICIES)
    pair_h = " | ".join(f"{a}−{b}" for a, b in PAIRS)
    out = [f"#### {label} — 시작 BIS {group} (환자 {len(cases)}명)", "",
           f"| 지표 | {head} | {pair_h} |", "|---" * (1 + len(POLICIES) + len(PAIRS)) + "|"]
    for col, desc, only in METRICS:
        if only and group != only:
            continue
        v = {p: pat.xs(p, level="policy").reindex(cases)[col] for p in POLICIES}
        cells = []
        for a, b in PAIRS:
            d = (v[a] - v[b]).dropna()
            p = wilcoxon(d).pvalue if len(d) >= 5 and not np.allclose(d, 0) else np.nan
            star = "" if np.isnan(p) else ("**" if p < .01 else "*" if p < .05 else "")
            cells.append(f"{d.median():+.3g}{star} (p={'–' if np.isnan(p) else f'{p:.2g}'})")
        out.append(f"| {desc} | " + " | ".join(q(v[p]) for p in POLICIES) + " | " + " | ".join(cells) + " |")
    sub = ep[(ep.bis_start < 40) & ep.caseid.isin(cases)]
    if len(sub):
        cnt = []
        for p in POLICIES:
            x = sub[sub.policy == p]
            cnt.append(f"{int(x.never_recovered.sum())} ({x[x.never_recovered == 1].caseid.nunique()}) / {len(x)}")
        out.append("| BIS 40 미회복 에피소드 (환자 수) / 시작 BIS<40 에피소드 | " + " | ".join(cnt) + " |" + " |" * len(PAIRS))
    return out + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ac-eval", default="eval_dev")
    ap.add_argument("--out", default="experiments/e2s45/results_dev.md")
    ap.add_argument("--note", default="A·C final_model.zip (700,416 step)")
    args = ap.parse_args()
    eps = [load(s, args.ac_eval) for s in args.seeds]
    lines = [f"# A·C 대 BIS10·E123·인계 유지 — dev split", "",
             f"학습 seed {args.seeds}, 평가 seed 0·1·2. {args.note}. BIS10·E123은 final_model.zip (700,416 step). "
             "hold = 인계 투여율 유지. 표는 환자 값의 중앙값 [IQR]. 차이 열은 환자별 차이의 중앙값 "
             "(* p<0.05, ** p<0.01, Wilcoxon, 보정 없음). 총 보상은 보상 정의가 달라 비교하지 않음.", ""]
    for s, ep in zip(args.seeds, eps):
        lines += [f"## 학습 seed {s}", ""]
        pat = patients(ep)
        for g in ("all", "<40"):
            lines += table(pat, ep, g, f"seed {s}")
    if len(eps) > 1:
        allep = pd.concat(eps, ignore_index=True)
        pat = patients(allep, ("policy", "train_seed", "caseid")).groupby(level=["policy", "caseid"]).mean(numeric_only=True)
        pat["start_group"] = group_of(pat.bis_start)
        lines += [f"## 학습 seed {len(eps)}개 통합 (환자별 학습 seed 평균)", ""]
        for g in ("all", "<40"):
            lines += table(pat, allep, g, "통합")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
