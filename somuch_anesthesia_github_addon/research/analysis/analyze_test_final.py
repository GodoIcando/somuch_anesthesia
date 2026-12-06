"""test 최종 평가 비교: C s0 대 BIS10 s0 (2026-12-06).
실행: python analysis/analyze_test_final.py --input <original.zip> --out outputs/paired_summary.md
환자 값 = 평가 seed 3개 중앙값. 표 = 환자 값 중앙값 [IQR]. 차이 = 환자별 (C−BIS10) 중앙값, Wilcoxon (양측, 보정 없음)."""
import argparse
import io
import zipfile
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from analyze_e2s45 import METRICS, group_of, q
ap = argparse.ArgumentParser(description="Reproduce aggregate patient-paired test results from the original private/local archive or episodes CSV.")
ap.add_argument("--input", type=Path, required=True)
ap.add_argument("--out", type=Path, default=Path("outputs/paired_summary.md"))
args = ap.parse_args()
if args.input.suffix.lower() == ".zip":
    with zipfile.ZipFile(args.input) as z:
        names = [n for n in z.namelist() if n.endswith("/eval_test/episodes.csv") or n == "eval_test/episodes.csv"]
        if len(names) != 1:
            raise ValueError("Expected exactly one eval_test/episodes.csv in archive")
        ep = pd.read_csv(io.BytesIO(z.read(names[0])))
else:
    ep = pd.read_csv(args.input)
P = ['hold_handoff', 'drugs_off', 'BIS10-s0', 'C-s0']
num = [c for c, _, _ in METRICS] + ['bis_start']
pat = ep.groupby(['policy', 'caseid'])[num].median()
grp = pd.Series(group_of(pat.xs('BIS10-s0', level='policy').bis_start), index=pat.xs('BIS10-s0', level='policy').index)
L = ['# test 최종 평가: C s0 대 BIS10 s0', '', f'test {ep.caseid.nunique()}명 × 평가 seed 0·1·2. 각 final_model.zip (700,416 step). '
     '환자 값 = 평가 seed 3개 중앙값. 표 = 환자 값 중앙값 [IQR]. 차이 = 환자별 C−BIS10 중앙값 (Wilcoxon, 보정 없음). 총보상은 보상 정의가 달라 비교하지 않음.', '']
for g in ('all', '<40'):
    cases = grp.index if g == 'all' else grp.index[grp == g]
    L += [f'## 시작 BIS {g} (환자 {len(cases)}명)', '', '| 지표 | ' + ' | '.join(P) + ' | C−BIS10 | p | C가 큰 환자 |', '|---' * (len(P) + 4) + '|']
    for col, desc, only in METRICS:
        if only and g != only: continue
        v = {p: pat.xs(p, level='policy').reindex(cases)[col] for p in P}
        d = (v['C-s0'] - v['BIS10-s0']).dropna()
        p = wilcoxon(d).pvalue if len(d) >= 5 and not np.allclose(d, 0) else np.nan
        L.append(f'| {desc} | ' + ' | '.join(q(v[x]) for x in P) + f" | {d.median():+.3g} | {'–' if np.isnan(p) else f'{p:.2g}'} | {(d > 0).sum()}/{len(d)} |")
    sub = ep[(ep.bis_start < 40) & ep.caseid.isin(cases)]
    L.append('| BIS 40 미회복 에피소드 (환자) / 시작 BIS<40 에피소드 | ' + ' | '.join(
        f"{int(sub[sub.policy == x].never_recovered.sum())} ({sub[(sub.policy == x) & (sub.never_recovered == 1)].caseid.nunique()}) / {int((sub.policy == x).sum())}" for x in P) + ' | | | |')
    L.append('')
m = ep.groupby('policy')[['all_bis_in_band', 'all_bis_under40', 'all_spi_in_band', 'remi_min_60s', 'mean_prop_ugkgmin', 'map_under65_min', 'hr_under50_min']].mean().reindex(P)
L += ['## 참고: 에피소드 평균', '', '```\n' + m.round(3).to_string() + '\n```', '']
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))
