# CFA Anomaly Detection

CFA(Coordinated Feature Abstraction) 기반 이상 탐지 모델의 학습 및 추론을 Docker 환경에서 실행하는 방법입니다. **학습과 추론은 모두 도커 컨테이너 안에서 실행합니다.**

## 요구 사항

- Docker + NVIDIA Container Toolkit (`nvidia-docker` 또는 `--runtime=nvidia`)
- GPU (CUDA 11.8 호환)

## Docker 이미지 빌드

프로젝트 루트에서:

```bash
docker build -t cfa-anomaly:latest .
```

## 실행 개요

이미지를 빌드한 뒤에는, **호스트 터미널에서** 아래 두 스크립트만 실행하면 됩니다.

- 학습: `run_train.sh` (도커 컨테이너 1회성 생성 → 학습 → 로그를 result에 저장 후 컨테이너 삭제)
- 추론: `run_inference.sh` (도커 컨테이너 1회성 생성 → 추론 → 로그를 result에 저장 후 컨테이너 삭제)

---

## 1. 학습 (Training)

### 데이터셋 구조

`--data_path`에는 **직하위에 `train/`, `test/`가 있는** 디렉터리를 지정합니다.  
`ground_truth`(픽셀 단위 GT 마스크) 폴더는 **없어도 되며**, 없으면 픽셀 단위 평가는 건너뛰고 이미지 단위 평가만 수행합니다.

```
<data_path>/
├── train/
│   ├── good/          # 정상 이미지 (.bmp)
│   └── bad/           # (선택) 비정상 이미지
├── test/
│   ├── good/
│   └── bad/
└── ground_truth/      # test/bad용 마스크 (선택, 없으면 픽셀 단위 평가는 생략)
    └── <bad_type>/
        └── <filename>_mask.png
```

### 학습 실행

컨테이너에 접속한 뒤 **컨테이너 안에서**:

```bash
python trainer_cfa.py \
  --data_path /dataset \
  --save_path /torch/result \
  --cnn wrn50_2 \
  --size 256 \
  --train_batch_size 4 \
  --epochs 100
```

- **저장 경로**: 모델·ONNX·`config.json`은 모두 `--save_path` **하위**에 저장됩니다.
- `--save_path`에 `config.json`이 없으면 기본 내용으로 생성됩니다.

#### 쉘 스크립트로 학습 실행 (`run_train.sh`)

반복 실험 시에는 `run_train.sh`를 사용하는 것이 편합니다. 컨테이너 안에서:

```bash
cd /torch
bash run_train.sh
```

`run_train.sh` 상단의 아래 변수만 자신의 환경에 맞게 수정하면 됩니다.

- `DATA_PATH` : `/dataset` 아래 데이터셋 루트 (직하위에 `train/`, `test/`)
- `SAVE_PATH` : 결과 저장 디렉터리 (예: `/torch/result`)
- `PRETRAINED_MODEL_PATH` / `CFA_MODEL_PATH` : 불러올 백본/CFA 모델 경로 (비워두면 미사용)
- 그 외 `CNN`, `SIZE`, 배치 크기, 러닝레이트 등은 필요시 수정

### 학습 스크립트 주요 인자

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--data_path` | `/dataset/` | 데이터셋 루트 (직하위에 train/, test/) |
| `--save_path` | `/torch/result...` | 모델·ONNX·config 저장 디렉터리 |
| `--cnn` | `wrn50_2` | 백본: `res18`, `wrn50_2`, `effnet-b5`, `vgg19` |
| `--size` | `256` | 입력 해상도: `224` 또는 `256` |
| `--train_batch_size` | `4` | 학습 배치 크기 |
| `--epochs` | `100` | 학습 에폭 수 |
| `--pretrained_model_path` | (없음) | **불러올** 백본 모델 경로 (미지정 시 torchvision pretrained 사용) |
| `--cfa_model_path` | (없음) | **불러올** CFA 모델 경로 (파인튜닝 시 사용, 미지정 시 새로 초기화) |
| `--pretrained_path` | `None` | (레거시) 이전 체크포인트 경로 |
| `--save_model_type` | `total` | 저장 형식: `dict` / `total` |
| `--load_model_type` | `total` | 로드 형식 (이어서 학습 시) |

### 학습 결과물 (save_path 하위)

| 파일 | 설명 |
|------|------|
| `config.json` | ONNX 경로, min_s, max_s, threshold (없으면 생성, 학습 중 갱신) |
| `model.pth` | CFA 전체 모델 체크포인트 |
| `{cnn}.onnx` | 백본 ONNX (예: `wrn50_2.onnx`) |
| `cfa.onnx` | CFA 모델 ONNX |
| `roc_curve.png` | ROC 곡선 |

---

## 2. 추론 (Inference)

### 추론 실행

학습이 끝난 뒤 **같은 컨테이너 안에서**, 학습 결과(`--save_path`)에 있는 `config.json`과 ONNX를 사용해 추론을 실행합니다.

```bash
cd /torch
python inference.py \
  --config_path /torch/result/config.json \
  --images_path1 /dataset/ktp.release/test/good \
  --images_path2 /dataset/ktp.release/test/bad \
  --images_save_path /torch/output \
  --size 256 \
  --visual True
```

- `--config_path`에는 학습 시 생성된 `config.json` 경로를 넘깁니다 (예: `/torch/result/config.json`).
- 필요하면 ONNX 경로를 인자로 직접 줄 수도 있습니다:

```bash
cd /torch
python inference.py \
  --config_path /torch/result/config.json \
  --pretrained_model_path /torch/result/wrn50_2.onnx \
  --cfa_model_path /torch/result/cfa.onnx \
  --images_path1 /dataset/ktp.release/test/good \
  --images_path2 /dataset/ktp.release/test/bad \
  --images_save_path /torch/output
```

이 경우에도 `min_s`, `max_s`, `threshold`는 `--config_path`로 지정한 파일에서 읽습니다.

`auto_score.py`(레거시) 사용 예:

```bash
cd /torch/result
python /torch/auto_score.py \
  --images_path1 /dataset/test/good \
  --images_path2 /dataset/test/bad \
  --images_save_path /torch/output
```

#### 쉘 스크립트로 추론 실행 (`run_inference.sh`)

한 번에 추론을 실행하려면 `run_inference.sh`를 사용할 수 있습니다. 컨테이너 안에서:

```bash
cd /torch
bash run_inference.sh
```

`run_inference.sh` 상단의 변수만 자신의 환경에 맞게 수정하면 됩니다.

- `CONFIG_PATH` : 학습 결과 `config.json` 경로 (예: `/torch/result/config.json`)
- `IMAGES_PATH1` / `IMAGES_PATH2` : good / bad 이미지 디렉터리
- `IMAGES_SAVE_PATH` : 히트맵 및 결과 저장 경로 (예: `/torch/output`)
- `SIZE`, `VISUAL`, `TEST_BATCH_SIZE`, `PATCH`, `LABEL` : `inference.py`의 args와 동일
- `PRETRAINED_MODEL_PATH` / `CFA_MODEL_PATH` : ONNX 경로를 직접 지정하고 싶을 때만 설정 (비워두면 `CONFIG_PATH`의 값을 사용)

### 추론 스크립트 주요 인자 (inference.py)

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `--config_path` | `config.json` | 사용할 config.json 경로 (min_s, max_s, threshold, ONNX 경로) |
| `--images_path1` | `/dataset/ktp.release/test/good` | 정상 이미지 디렉터리 |
| `--images_path2` | `/dataset/ktp.release/test/bad` | 비정상 이미지 디렉터리 |
| `--images_save_path` | `/torch/output...` | 결과(히트맵 등) 저장 경로 |
| `--pretrained_model_path` | (없음) | 백본 ONNX 경로 (미지정 시 config.json 값 사용) |
| `--cfa_model_path` | (없음) | CFA ONNX 경로 (미지정 시 config.json 값 사용) |
| `--size` | `256` | 입력 해상도 |
| `--visual` | `True` | 시각화 결과 저장 여부 |
| `--test_batch_size` | `1` | 추론 배치 크기 |
| `--patch` | `1` | 한 이미지를 나눌 patch 개수 (Fabric_Split에서 사용) |
| `--label` | `bad` | 통계 출력용 레이블 문자열 |

---

## 3. config.json (save_path 하위)

학습 시 `--save_path` 아래에 `config.json`이 없으면 자동으로 생성되고, 학습 중 `min_s`, `max_s`, `threshold`가 갱신됩니다. 추론 시에는 이 파일을 읽어 ONNX 경로와 threshold를 사용합니다.

예시 (`save_path/config.json`):

```json
{
  "pretrained_model_path": "/torch/result/wrn50_2.onnx",
  "cfa_model_path": "/torch/result/cfa.onnx",
  "min_s": 0.147,
  "max_s": 0.611,
  "threshold": 0.09
}
```

- **학습**: 저장 경로는 항상 `save_path` 하위로 고정되며, 학습 중 위 값들이 갱신됩니다.
- **추론**: 결과 디렉터리에서 실행하거나, `--pretrained_model_path` / `--cfa_model_path`로 경로를 지정할 수 있습니다.

---

## 4. 디렉터리 요약

| 경로 | 설명 |
|------|------|
| `trainer_cfa.py` | CFA 학습 (config·모델은 save_path 하위에 저장) |
| `inference.py` | ONNX 기반 추론 (권장) |
| `pth_inference.py` | ONNX 기반 추론 (레거시) |
| `auto_score.py` | ONNX 기반 추론 (레거시 대안) |
| `make_datasets/load_datasets.py` | 데이터 로드 (data_path 직하위 train/, test/) |
| `utils/cfa.py` | CFA 모델 정의 |
| `cnn/` | 백본 (ResNet, WideResNet, EfficientNet, VGG) |

`run_docker.sh`에서 `/torch`, `/dataset` 볼륨을 설정해 두면, 컨테이너 안에서 학습과 추론을 모두 수행할 수 있습니다.
