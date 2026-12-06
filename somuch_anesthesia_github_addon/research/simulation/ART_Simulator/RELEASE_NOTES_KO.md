# 변경 사항

- BIS·MAP·HR 공동 잔차의 적격 학습 제공자를 5명에서 69명으로 확대했습니다. 118명의 기존 MAP·HR 제공자 중 BIS 재생 상태가 있는 76명을 평가했고 10분 공동 구간 기준으로 7명을 제외했습니다. 동봉 뱅크의 10분 시작점은 6,404개입니다.
- `ART_SPI.zip`의 Continuous Fixed 배포 모델에 BIS·MAP·HR 공동 잔차를 통합했습니다. 공동 제공자의 원래 시간 순서를 사용하며, SPI 시뮬레이션 및 PPO에 적용합니다.
- 이번 통합 검증의 비교군은 같은 혈역학 제공자와 구간을 사용합니다. 원본 Continuous Fixed 실행 결과는 `reference/continuous_fixed_pre_bis_w`에 있습니다.

## 입력 ZIP의 Continuous Fixed 변경 사항

- 기본 SPI 정규화를 Continuous Fixed로 변경. 원본 비교용 original 모드는 SPIState/OnlineSPI에서만 명시적으로 선택 가능합니다.
- 최초 유효 시점부터 300초간 예측 PPGA 중앙값을 고정. HBI 정규화와 median/EMA는 기존 계산 유지.
- 보정 완료 전에 RL 제어가 시작되지 않도록 430초 warmup 및 1030초 제어 시작 적용.
- CSV와 Gym info에 보정 상태·기준값·보정 점 수 추가. RL 관측 벡터 8차원은 유지.
- 기존 SPI 검증 보고서로 새 모드 학습 검사를 통과하지 못하도록 normalization/control_start_sec 검사 추가.
- 설치 스크립트의 개인 서버 Python 탐색 경로 제거, Windows 실행 파일 및 Python 공통 설치 진입점 추가.
- 배포 모델의 기본 경로를 스크립트 위치 기준으로 변경.
- 재포장 시 외부 원본 경로 없이 --reuse-bundle 가능, manifest와 ZIP 포함 파일 일치 처리.
- 구형 SPI 검증 자료는 `reference/legacy_spi`, 공동 BIS 잔차를 포함한 실행 검증은 `validation`에 포함.

모델 가중치와 환자 데이터 706개 파일은 첨부 ZIP과 동일합니다.
