# SOMUCH ANESTHESIA | 쏘마취

### 저자극 마취 유지기의 다중 지표 자동제어
환자 시뮬레이터 기반 강화학습 평가

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PPO](https://img.shields.io/badge/Algorithm-PPO-2563EB)
![VitalDB](https://img.shields.io/badge/Dataset-VitalDB-00897B)
![Research](https://img.shields.io/badge/Purpose-Research%20Only-lightgrey)

**[Project Website](https://godoicando.github.io/somuch_anesthesia/)** · **[Research Code](./somuch_anesthesia_github_addon/research/)** · **[Pretrained Models](./somuch_anesthesia_github_addon/research/models/)** · **[Test Results](./somuch_anesthesia_github_addon/research/results/test/)**

## Overview

쏘마취는 환자별 약물 반응을 반영한 시뮬레이션 환경에서 강화학습 기반 마취약물 자동제어의 가능성을 평가하는 연구 프로젝트입니다.

기존의 단일 마취 심도 중심 제어에서 확장하여 BIS, SPI, MAP, HR을 통합적으로 관측하고, 프로포폴과 레미펜타닐의 투여율을 조절하는 다중 지표 폐루프 제어 환경을 구현했습니다.

- 2026학년도 2학기 융합연구학점제
- 환자별 PK/PD 및 Particle Filter 기반 생리 반응 추정
- Transformer 기반 PPGA 예측 및 SPI 산출
- PPO 기반 연속 행동 공간 약물 제어
- 환자 단위 학습·개발·시험 코호트 분리

## System Architecture

### 01. Patient Simulator

VitalDB 수술 기록을 기반으로 환자별 약물 반응과 생리신호를 모사합니다.

- Eleveld 계열 PK/PD 모델
- Particle Filter 기반 환자 특성 추정
- AReS 기반 MAP·HR 반응 모델
- 기록 기반 BIS·MAP·HR 공동 잔차 재생

### 02. SPI Estimation

![PPGA Model Architecture](./assets/report-ppga.png)

인과적 Transformer와 잠재 상태 전이 모델을 활용하여 PPGA를 예측합니다. 예측된 PPGA와 HR에서 산출한 HBI를 결합하여 SPI를 추정합니다.

### 03. Reinforcement Learning

PPO 정책은 18차원 상태를 관측하고 두 약물의 연속 투여율을 결정합니다.

| Parameter | Configuration |
|---|---|
| Algorithm | PPO + Particle Filter |
| Observation | 18 dimensions |
| Action | 2 dimensions |
| Controlled drugs | Propofol, Remifentanil |
| Control interval | 10 seconds |
| Physiological update | 1 second |
| SPI update | 5 seconds |
| Training steps | 700,416 |
| Train / Dev / Test | 57 / 16 / 14 |

## Experimental Results

### Phase 1. Particle Filter-based Control

| Metric | PPO-noPF | PPO+PF |
|---|---:|---:|
| BIS MAE | 6.84 | **3.61** |
| BIS RMSE | 7.63 | **5.03** |
| BIS Target Coverage | 93.20% | **99.20%** |

10명의 시험 가상 환자에서 입자필터 기반 환자 정보 제공에 따른 BIS 제어 오차 감소를 확인했습니다.

### Phase 2. Multi-target Control

| Signal | Target Range | C-s0 | BIS10-s0 |
|---|---|---:|---:|
| BIS | 40–60 | 70.63% | **77.80%** |
| SPI | 25–50 | **63.34%** | 62.19% |
| MAP | 65–100 mmHg | **71.42%** | 67.72% |
| HR | 50–100 bpm | **94.74%** | 94.23% |
| All targets | Simultaneous coverage | **36.68%** | 35.51% |

최종 시험은 14명의 환자와 3개의 평가 시드를 사용하여 모델당 42개 에피소드에서 수행했습니다.

C-s0는 MAP 범위 유지율을 개선했으나 BIS 범위 유지율은 감소했습니다. 이러한 결과는 다중 생리 지표 제어에서 발생하는 목표 간 상충 관계를 보여줍니다.

## Pretrained Models

| Model | Description | Checkpoint |
|---|---|---|
| C-s0 | 목표 중심 관측 변환 및 추가 보상을 적용한 대표 구성 | [Download](./somuch_anesthesia_github_addon/research/models/C-s0/final_model.zip) |
| BIS10-s0 | 기본 보상 기반 다중 지표 비교 구성 | [Download](./somuch_anesthesia_github_addon/research/models/BIS10-s0/final_model.zip) |

두 모델은 최종 시험에 사용된 원본 PPO 체크포인트입니다.

## Repository Structure

| Directory | Description |
|---|---|
| [assets/](./assets/) | 연구 웹페이지의 시각화 자료 |
| [index.html](./index.html) | 프로젝트 웹페이지 |
| [simulation/](./somuch_anesthesia_github_addon/research/simulation/) | 환자 시뮬레이터 및 SPI 추정 모델 |
| [models/](./somuch_anesthesia_github_addon/research/models/) | 최종 PPO 체크포인트 |
| [configs/](./somuch_anesthesia_github_addon/research/configs/) | 학습 및 시험 설정 |
| [analysis/](./somuch_anesthesia_github_addon/research/analysis/) | 평가 및 통계 분석 코드 |
| [results/](./somuch_anesthesia_github_addon/research/results/) | 실험 결과 |
| [scripts/](./somuch_anesthesia_github_addon/research/scripts/) | 모델 검증 및 데이터 복원 |
| [docs/](./somuch_anesthesia_github_addon/research/docs/) | 연구 방법 및 기술 문서 |

## Getting Started

상세한 환경 설정과 실행 방법은 다음 문서를 참고해 주세요.

- [Research Documentation](./somuch_anesthesia_github_addon/research/README.md)
- [Simulator Setup](./somuch_anesthesia_github_addon/research/simulation/README.md)
- [Research Methodology](./somuch_anesthesia_github_addon/research/docs/method.md)
- [Final Test Metrics](./somuch_anesthesia_github_addon/research/results/test/metrics.csv)

## Dataset

**VitalDB**

공개 수술 생체신호 데이터셋을 활용하여 환자 시뮬레이터와 강화학습 평가 환경을 구성했습니다.

- Website: https://vitaldb.net/
- Reference: Lee et al., *Scientific Data*, 9, 279 (2022).
- DOI: https://doi.org/10.1038/s41597-022-01411-5

강북삼성병원 연구용 수술 기록은 SPI 추정 성능 평가에 활용했으며, 비공개 환자 기록은 본 저장소에 포함하지 않습니다.

## Research Team

**성균관대학교 2026학년도 2학기 융합연구학점제 · 쏘마취**

| Name | Department |
|---|---|
| 박호연 (팀장) | 국어국문학과 |
| 신민지 | 인공지능융합전공 |
| 윤건영 | 의예과 |
| 김지민 | 의예과 |

**Faculty Advisor** — 심재금 교수님 김재광 교수님

## Limitations

본 연구의 결과는 환자 시뮬레이션 환경에서의 평가에 한정됩니다.

SPI 추정의 정확도, 시뮬레이터와 실제 환자 간의 차이, 제한된 시험 환자 수 및 학습 시드에 대한 추가 검증이 필요합니다.

현재 공개된 시뮬레이터 예제와 최종 PPO 모델의 관측 공간에는 차이가 있으며, 최종 폐루프 실험을 완전히 재현하기 위한 환경 구현 및 일부 데이터는 본 저장소에 포함되어 있지 않습니다.

---

**For Research Purposes Only**

This project is intended for academic research and simulation. It is not a clinically validated medical device and must not be used for patient care or actual drug administration.
