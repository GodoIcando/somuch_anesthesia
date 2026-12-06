# Somaechwi | Multi-Target Anesthesia Control

저자극 마취 유지기의 다중 지표 자동제어: 환자 시뮬레이터 기반 강화학습 평가 (2026).

> **Research only.** This repository is a final-test artifact release, not a clinically validated controller. It is not for patient care or connection to infusion devices. The supplied ART + SPI simulator source is included, but its earlier 8-dimensional PPO environment is incompatible with the final 18-dimensional models. Exact final closed-loop evaluation cannot yet be rerun.

## Final models

| Role | Model | Observation / reward | Checkpoint |
|---|---|---|---|
| 대표 최종 구성 | C-s0 | Target-centered observation + SPI45 and early remifentanil penalty | [model](models/C-s0/final_model.zip) |
| 핵심 비교군 | BIS10-s0 | BIS-centered observation + base reward | [model](models/BIS10-s0/final_model.zip) |

Both models were trained with PPO+PF, seed 0, 700,416 actual steps. The final test is 14 cases × 3 evaluation seeds = 42 episodes per policy, 257 control steps each. Two additional baselines are `hold_handoff` and `drugs_off`. Both final checkpoints are original, unmodified SB3 files.

## Results

| Signal | Target | C-s0 in range | BIS10-s0 in range | C-s0 error | BIS10-s0 error |
|---|---|---:|---:|---:|---:|
| BIS | 40–60 | 70.63% | 77.80% | 7.47 | 6.46 |
| MAP | 65–100 mmHg | 71.42% | 67.72% | 3.19 | 5.17 |
| HR | 50–100 bpm | 94.74% | 94.23% | 0.51 | 0.48 |
| SPI | 25–50 | 63.34% | 62.19% | 1.86 | 2.06 |

Episode means from report Table 8. BIS error is MAE to 50; other errors are mean distance outside range including zero for in-range samples. C-s0 improves MAP coverage but worsens BIS coverage. Neither policy is demonstrated clinically safe. See [test metrics](results/test/metrics.csv), [patient-paired statistics](results/test/paired_summary_original.md), and [method](docs/method.md). Patient-paired medians and episode means are distinct.

## Repository layout

```text
models/        original final checkpoints + SHA-256 manifest
configs/       final policy and test settings
analysis/      aggregate test and historical development analysis
results/       test aggregates and development aggregate logs
simulation/    ART + SPI source, PPGA weights and local runtime instructions
scripts/       checkpoint integrity verifier
docs/          methodology and release limitations
```

## Reproduce stored results

Python 3.11 recommended (original: 3.11.18). Run from repository root.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-analysis.txt
python scripts/verify_models.py
python analysis/summarize_test.py --archive /path/to/e2s45_test_final_20261206.zip --out outputs/test_metrics.csv
python analysis/analyze_test_final.py --input /path/to/e2s45_test_final_20261206.zip --out outputs/paired_summary.md
```

Use the original supplied archive as a local input. It is intentionally not copied to the public repository. The scripts reproduce statistics from **stored** trajectories, not new simulator rollouts. For model-related dependencies use `python -m pip install -r requirements.txt`; original PyTorch was 2.7.1+cu118. SciPy version was not recorded, so the analysis file uses a compatible range.

## Re-run the simulator (not yet self-contained)

See [simulator instructions](simulation/README.md) to restore and run the supplied simulator locally. The original final 18-feature environment, final cohort filtering and `agents.evaluate` must still be recovered from the training project. From the original project root, the original README records this command pattern (replace absolute paths with the extracted checkpoint paths):

```bash
python -m agents.evaluate --split test --seeds 0 1 2 --model C-s0=/absolute/path/to/models/C-s0/final_model.zip --model BIS10-s0=/absolute/path/to/models/BIS10-s0/final_model.zip --save-traj
```

This command is not runnable in this release until the original module and its dependencies are restored. Do not substitute another patient model and label the results as the original experiment. See [simulation/README.md](simulation/README.md).

## Data and release

Public research data source: [VitalDB](https://vitaldb.net/), Lee et al., Scientific Data 9, 279 (2022), DOI: [10.1038/s41597-022-01411-5](https://doi.org/10.1038/s41597-022-01411-5). Hospital SPI records and case-level outputs are not included. Original DOCX is not included. Review redistribution rights, checkpoint training state, and project ownership before public release. No license is assigned here. See [release notes](docs/release-notes.md).
