# ART + SPI Continuous Fixed와 BIS 공동 잔차 인계본

SPI는 `ART_SPI.zip`의 **Continuous Fixed** 정규화를 사용합니다. SPI 시뮬레이터와 PPO 환경의 기본 BIS 출력에는 MAP·HR과 같은 제공자의 같은 10초 구간에서 가져온 BIS 잔차를 더합니다. 모델·환자 데이터·잔차 뱅크가 포함되어 있습니다. 최초 설치에는 Python 3.11/3.12와 인터넷이 필요합니다. CPU로 실행합니다.

## 바로 실행

압축을 새 폴더에 풀고 `ART_Simulator` 폴더에서 실행하십시오.

**Windows:** Python 3.12 설치 후 `START_WINDOWS.bat`를 더블클릭하거나 PowerShell에서 실행합니다.

```powershell
py -3.12 setup_spi.py
```

**Linux / macOS:**

```bash
bash setup_spi.sh
```

Python 경로를 지정하려면 `bash setup_spi.sh /실제/경로/python3.12`를 사용하십시오.

설치 → 파일 검사 → 17개 테스트 → train/dev 96명 연결 검사 → 2명 전체 에피소드 → 실제 모델 PPO 짧은 학습 검사 → 사례 3732 CSV 생성이 자동으로 실행됩니다. 성공 시 `ALL_SOFTWARE_CHECKS_PASS`, `TEAM_SETUP_PASS`가 표시됩니다.

결과는 `server_checks/실행시각/`에 저장됩니다.

- `case3732_spi.csv`: 10초 간격 BIS/MAP/HR/SPI 및 보정 상태.
- `case3732_spi_5s.csv`: 5초 간격 PPGA/HBI/SPI, 정규화값, 고정 기준값.
- `summary.json`, 각 검사 JSON/log: 실행 결과.

## 변경 내용

`PLETH_SPI_Latent_Rollout_Fast_v2(7).ipynb`의 셀 21(0부터 계산)을 기준으로 구현했습니다.

1. 최초 유효 PPGA/HBI 시점부터 **300초(양 끝 포함)** 동안 유효 예측 PPGA를 모읍니다. 최소 20개가 필요합니다.
2. 그 PPGA의 중앙값을 환자/에피소드별 기준값으로 고정합니다. 양수여야 합니다.
3. 보정 종료 시점까지 기존 정규화를 사용하고, 그 다음 출력부터 `PPGA_norm = 100 * PPGA / (PPGA + reference)`를 적용합니다.
4. HBI 정규화는 기존 누적 히스토그램 + Gaussian CDF 방식입니다.
5. `SPI_raw = clip(100 - 0.7*PPGA_norm - 0.3*HBI_norm, 0, 100)`에 기존 5초 median + EMA(tau=5초)를 적용합니다. 전환 시 평활화 이력을 초기화하지 않습니다.

실제 SPI 정답이나 RL 제어 이후의 미래 데이터를 보정에 사용하지 않습니다. 기준값을 계산하기 전의 SPI는 기존 방식이며, CSV의 `normalization_active`로 구분합니다. `spi_valid`는 수치가 유효하다는 의미이므로 보정 완료 여부와 별개입니다.

| 항목 | 유지기 기준 시점 |
|---|---:|
| 시뮬레이터 초기화 | 600초 |
| 최초 PPGA/SPI 유효 출력 | 725초 |
| PPGA 보정 구간 | 725~1025초, 정상 입력 시 61개 |
| 최초 Continuous Fixed 출력 / RL 시작 | 1030초 |
| 종료 | 3600초 |
| RL 제어 가능 행동 수 | 257회, 각 10초 |

`SPISimulator.warmup()`과 `ARTSPEnv.reset()`은 인계 투여율로 430초를 진행합니다. 1030초에 보정이 완료되지 않으면 오류로 종료하며 보정 시간을 임의로 연장하거나 기준값을 대체하지 않습니다. 최초 1030초 출력에는 노트북과 동일하게 직전 기존 SPI의 평활화 이력이 남습니다.

## BIS·MAP·HR 공동 잔차

- BIS는 15초 후향 중앙값을 적용한 PK/PD 출력에 `W_BIS`를 더하고 0–100 범위로 제한합니다. 같은 BIS가 온라인 입자필터 갱신, 5초 SPI 입력 및 PPO 관측에 쓰입니다.
- MAP·HR 수식은 기존과 같습니다. 기존 MAP·HR 뱅크의 학습 제공자 118명 중 BIS 인계 상태가 있는 76명의 VitalDB 기록을 재생했습니다. 그중 동일한 10분 구간에서 세 잔차를 만들 수 있는 69명이 적격이었으며, 중첩 가능한 10분 시작점은 6,404개입니다. 공동 재생에서는 대상 환자 본인을 제외하고 B값이 가까운 최대 20명의 적격 제공자에서 후보를 고릅니다. 같은 제공자의 같은 행을 원래 시간 순서대로 사용합니다. 공동 제공자 풀이 원래 혈역학 전용 풀의 부분집합이므로 모의 MAP·HR 궤적은 달라질 수 있습니다.
- 공동 구간을 고를 때 고정 인계 투여율에서 1030초의 HBI 계산이 가능한지 모의 HR로 확인합니다. 처음 선택한 구간으로 계산할 수 없으면 검증된 다른 공동 구간을 인계 직전 MAP·HR의 오차 순서로 확인합니다. 실제 대상 환자의 인계 뒤 실측 자료는 이 확인에 사용되지 않습니다.
- 비교 실행에는 `simulate_spi.py --without-bis-residual` 또는 `SPISimulator(..., bis_w=False)`를 사용합니다. 이 경로는 `ART_SPI.zip`의 기본 BIS와 혈역학 제공자 선택을 재현합니다. 독립형 `simulate.py`도 같은 기존 ART 재현 경로입니다.
- `data/training_BIS_W.json`은 제공자별 정렬과 지원 범위를, `data/training_BIS_W_coverage.json`은 후보·적격·제외 내역을 기록합니다. `data/training_BIS_W_tracks.csv`에는 76명의 공개 VitalDB 원본 트랙 ID가 있습니다. 기본 실행은 동봉된 `data/training_BIS_W.npz`를 사용합니다.

뱅크 재생성이 필요한 경우에만 공개 트랙을 받아 계산합니다. 아래 명령은 `ART_Simulator` 폴더에서 실행합니다.

```bash
python fetch_bis_w_inputs.py --out ../bis_w_inputs
python build_bis_w_bank.py --inputs ../bis_w_inputs --workers 4
```

## 설치 후 다시 실행

Linux/macOS:

```bash
.venv_spi/bin/python simulate_spi.py --case 3732 --out outputs/case3732.csv
```

Windows PowerShell:

```powershell
.\.venv_spi\Scripts\python.exe simulate_spi.py --case 3732 --out outputs/case3732.csv
```

코드에서 쓰는 전체 예제는 `team_example.py`입니다. `warmup()` 후 호출하는 `step(prop_mg_s=..., remi_ug_s=...)`마다 10초 진행하며, `last_bins`에 5초 SPI 두 개가 담깁니다. 프로포폴 단위는 mg/s, 레미펜타닐은 µg/s입니다.

## PPO 학습

115명(train 77, dev 19, test 19) 데이터와 PPO 실행 코드가 포함되어 있습니다. `research_config.example.json`을 `research_config.json`으로 복사하고 `action_high` 두 값을 연구 설정에 맞게 작성하십시오. 기본 예시 보상은 기존 ZIP과 동일합니다. 약물 상한을 임의로 정하지 않았습니다.

```bash
.venv_spi/bin/python train_spi_ppo.py --config research_config.json --steps 100000 --out ppo_spi_run
```

Windows는 앞의 Python 경로를 `.venv_spi\Scripts\python.exe`로 바꾸십시오. 이 명령은 전경 실행이므로 터미널 종료 후 지속 실행을 설정하지 않습니다. 포함된 PPO 검사는 16 timestep의 연결 검사이며 학습된 제어 정책은 포함되어 있지 않습니다.

## 오류 대응

- Python 3.13 이상: Python 3.11/3.12로 실행하십시오. 기존 `.venv_spi`가 다른 Python으로 만들어졌으면 해당 가상환경 폴더만 지우고 재설치하십시오.
- `venv` / `ensurepip` 없음: venv가 포함된 Python 설치 또는 해당 Python의 venv 패키지가 필요합니다.
- pip 다운로드 실패: 최초 설치 시 PyPI와 PyTorch 다운로드 서버 접근이 필요합니다.
- `Continuous Fixed is not ready`: 1030초까지 보정값을 얻지 못했습니다. 예측값, 입력 결측, calibration_points 및 로그를 확인하십시오.
- checksum 불일치: 코드가 수정되었거나 파일이 손상되었습니다. 새 ZIP을 빈 폴더에 풀어 확인하십시오.
- 기존 디렉터리 충돌: 새 폴더에 압축을 푸십시오. 학습 출력 폴더도 기존 폴더와 다른 이름을 사용하십시오.

검증 환경과 범위는 `VERIFICATION_REPORT_KO.md`를 참고하십시오.
