# SOMUCH ANESTHESIA | 쏘마취

**저자극 마취 유지기의 다중 지표 자동제어: 환자 시뮬레이터 기반 강화학습 평가**

2026학년도 2학기 융합연구학점제 연구 프로젝트입니다. 환자 시뮬레이터에서 BIS, MAP, HR, SPI를 관측하고 PPO와 입자필터를 이용한 두 약물의 폐루프 제어를 평가했습니다.

[**프로젝트 웹페이지 보기**](https://Godolcando.github.io/somuch_anesthesia/) · [연구 방법 및 실행 안내](research/README.md) · [시뮬레이터](research/simulation/README.md)

## 최종 시험 결과

| 지표 | C-s0 (대표 구성) | BIS10-s0 (비교 구성) |
|---|---:|---:|
| BIS 40–60 | 70.63% | 77.80% |
| MAP 65–100 | 71.42% | 67.72% |
| HR 50–100 | 94.74% | 94.23% |
| SPI 25–50 | 63.34% | 62.19% |

시험 환자 14례, 평가 시드 3개, 모델당 42개 에피소드. C-s0는 MAP 유지율을 개선했지만 BIS 유지율은 감소했습니다. 임상 유효성·안전성이 검증된 시스템이 아닙니다.

## Repository

```text
somuch_anesthesia/
├── index.html              # 기존 GitHub Pages (유지)
├── assets/                 # 기존 웹페이지 자료 (유지)
├── README.md
└── research/
    ├── simulation/         # ART + SPI source, PPGA checkpoints
    ├── models/             # final C-s0 and BIS10-s0 checkpoints
    ├── configs/            # final experiment settings
    ├── analysis/           # stored test result analysis
    ├── results/            # aggregate results
    ├── scripts/            # hash verification, local data restore
    └── docs/               # method and limitations
```

- [대표 PPO 체크포인트 C-s0](research/models/C-s0/final_model.zip) · [비교 체크포인트 BIS10-s0](research/models/BIS10-s0/final_model.zip)
- [최종 시험 집계](research/results/test/metrics.csv) · [연구 방법](research/docs/method.md)
- [시뮬레이터 원본 실행 및 데이터 준비](research/simulation/README.md)

## Reproducibility and data

VitalDB-derived patient-specific inputs and hospital records are not distributed in this public upload. The original simulation archive can be restored locally in an ignored directory. The supplied example environment has 8 observations, whereas the final policies require 18; exact final `agents.evaluate` and training code have not been supplied. Stored test statistics can be reproduced with the original test archive. See the research README for commands and limitations.

**Research only — not for clinical use.** Before publication, confirm the redistribution rights for code, third-party materials and model checkpoints. No license has been assigned without authorization.
