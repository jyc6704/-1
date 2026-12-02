# 색상 편향 노출 후 CNN의 회복

MNIST와 EMNIST Digits에서 숫자와 색을 연관시켜 학습한 뒤, 중립 데이터로 바꾸었을 때 동일한 손글씨를 모든 평가색에서 맞힌 비율 Q가 어떻게 달라지는지 조사했다. 저자는 이원준과 정유찬이다. 최종보고서는 이진 3·8, 1·2, 4·9와 숫자 0~9 분류를 다룬다.

## 보고서 결과를 먼저 확인하기

저장소 루트에서 다음 명령을 실행한다. 첫 명령은 Python 표준 라이브러리만으로 예비실험의 원본별 예측 2,396쌍을 집계한다. 나머지 두 명령은 보고서에 동봉된 관측자료 ZIP 각각의 파일 크기와 SHA-256을 검산한다. 대용량 ZIP은 보고서와 함께 배포한다.

```bash
python verify_report.py
python verify_report.py --archive CNN_관측자료_B.zip
python verify_report.py --archive CNN_관측자료_T1.zip
```

첫 명령의 결과는 Q 0.17%, Flip Rate 99.83%, Shortcut Gap 99.83%p이다. `evidence/pilot_38.csv`에서 한 행은 한 손글씨다. `color_0`과 `color_1`은 각각 대표색이 숫자 3과 8에 대응하는 두 평가색에서 모델이 예측한 클래스다. 클래스 0은 숫자 3, 클래스 1은 숫자 8이다.

| 연구 단계 | 코드와 근거 |
|---|---|
| 초기 노출·회복 및 기존 10종 실험 | 루트의 `pilot.py`, `recovery_experiment.py`, `experiment.py`. 기존 사용법은 [초기 실험 안내](docs/historical-experiments.md)와 [10종 실험 설계](EXPERIMENT.md)에 있다. |
| 다른 숫자쌍의 예비·10월 실험 | `pair_extension_v1/evidence_inventory/pilot_path.py`와 `bx_path.py`가 초기 프로토콜과 같은 조건의 실행을 담당한다. 각 프로그램의 `--help`에서 데이터·캐시·출력 인자를 확인할 수 있다. |
| 학교 GPU 이진 본실험 | `pair_extension_v1/production/worker.py`가 새 숫자쌍의 조건별 학습과 기존 3·8 체크포인트 연장을 수행한다. `binary/pair_core.py`가 분할과 두 색 평가를, `binary/legacy/`가 기존 학습 구현을 제공한다. |
| 추가 10종 실험 | `pair_extension_v1/tenclass/run.py`에서 시작한다. `engine.py`에 학습·평가 루프, `design.py`에 분할과 색 배정이 있다. |
| 곡선 및 후기 변동 | `pair_extension_v1/curve_analysis/criteria.json`은 구간과 비교 기준, `models.py`는 후보 함수, `analyze.py`는 이진 곡선과 후기 폭의 분석 코드다. `evidence/`에 조건별 집계표가 있다. 보고서의 함수 비교는 저장한 후보 중 역수형과 지수형 두 개를 대상으로 한다. |
| 실험 전체 목록 | `pair_extension_v1/expected_runs.csv`에 데이터셋·숫자쌍·seed·편향·노출·회복 길이별 474경로가 있다. 이미 수행한 경로와 새로 학습한 경로가 함께 들어 있다. |

## 관측자료로 이진 회복곡선 재분석

Python 3.11 이상에서 아래 명령을 실행한다. 압축 해제 디렉터리의 `B/`에는 360경로의 검증·공식 테스트 측정 원본 JSON이 있다. 한 경로를 연장해 저장한 경우 분석기가 관측 step을 확인해 이어 붙인다. `tables/`에는 대조용 결과가 들어 있다.

```bash
python -m pip install numpy pandas scipy matplotlib
python -m zipfile -e CNN_관측자료_B.zip observations
python pair_extension_v1/curve_analysis/analyze.py --observations observations --output analysis_output
python pair_extension_v1/tenclass/report_curves.py CNN_관측자료_B.zip --csv tenclass_fits.csv
```

## 학습 환경과 10종 실행 예시

추가 10종의 실행 기록은 Python 3.10.12, PyTorch 2.14.1+cu130, torchvision 0.29.2+cu132, NumPy 2.2.6, PyTorch CUDA 13.0이다. 학교 서버의 RTX 3090 네 장에 독립된 조건을 배정했다. 모델 하나의 학습은 한 장에서 수행했다. 실행 당시 버전은 각 경로의 `protocol.json`에도 있다. 학습에는 PyTorch, torchvision, NumPy, filelock이 필요하다.

아래는 MNIST 대표 조건 한 경로다. `data/MNIST/raw/`에는 공식 학습·테스트 이미지와 레이블의 압축을 푼 IDX 파일 네 개가 필요하다. EMNIST Digits는 `data/EMNIST/raw/emnist-digits-*`를 사용한다. 명령 끝에 `--smoke`를 붙이면 작은 입력으로 실행 경로를 점검한다.

```bash
python pair_extension_v1/tenclass/run.py --dataset mnist --seed 42 --p .99 --exposure 4 --cache data --out runs/t1_mnist_42_099_e04 --device cuda
```

이진 학교 서버 실행기는 원래 프로젝트의 `results/full/` 아래에 보관된 프로토콜·분할·초기화가 필요하다. 기존 3·8 경로의 연장에는 부모 체크포인트와 난수 상태도 필요하다. 저장소의 기존 `experiment_results/full/`은 별도 10종 실험이다. 이진 관측값의 재분석은 위 보충자료만으로 시작할 수 있다.

## 저장소 버전과 인용

초기 10종 실행기는 `6105e71`, 기존 10종 결과는 `578ddbe`, 이진 v2는 `c4c1042`, Colab 실행은 `dd2fa66`에서 확인할 수 있다. 최종보고서 참고문헌의 커밋 URL은 이번에 정리한 연구 코드의 고정 버전을 가리킨다. 학교 전용 계정·절대 경로 검사와 자료 입력 경로는 배포 환경에 맞췄다. 추가 10종의 프로토콜에 기록된 소스 열 개는 저장된 파일 해시와 대조하였다.
