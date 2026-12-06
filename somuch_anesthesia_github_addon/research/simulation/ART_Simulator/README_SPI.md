# ART + SPI Continuous Fixed

현재 배포본의 실행 방법, 정규화 공식, 공동 BIS 잔차와 제어 시작 시점은 [README.md](README.md)에 있습니다.

구형 패키지의 130초 warmup / 730초 제어 시작 안내는 이 배포본에 적용되지 않습니다. 현재 기본값은 **Continuous Fixed**, warmup **430초**, 제어 시작 **1030초**입니다.

작성자 서버의 원본 모델 대조는 선택 사항입니다. `RUN_SERVER_CHECKS.sh --compare-original`을 사용할 경우 `SPI_ORIGINAL_PYTHON`과 `SPI_ORIGINAL_RUN`에 작성자 환경의 실제 경로를 지정하십시오. 팀원은 이 옵션 없이 설치·실행할 수 있습니다.
