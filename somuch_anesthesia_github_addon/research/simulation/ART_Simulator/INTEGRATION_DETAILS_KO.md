# Continuous Fixed 통합 사양

현재 사양은 README.md 및 CONTINUOUS_FIXED_SOURCE.json을 참고하십시오.

원래 통합 설명과 구버전 실행 증거는 reference/legacy_spi 아래에 보존했습니다. 그 파일들의 730초 시작 및 기존 SPI 결과는 이번 배포본의 결과가 아닙니다.

모델 입력 24×28, 5초 bin, 120초 이력, +5초 PPGA 예측 정렬 및 HBI 계산은 `ART_SPI.zip`을 따릅니다. SPI 수식·HBI 정규화·median/EMA는 첨부 노트북 셀 21을 따릅니다. 기본 실행에서는 기존 PK/PD의 평활 BIS에 MAP·HR과 같은 제공자 및 행의 BIS 잔차를 더하고, 조정한 관측을 SPI에 전달합니다.
