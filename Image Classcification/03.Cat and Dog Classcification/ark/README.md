# Cat and Dog Classification

Kaggle [Dogs vs. Cats Redux](https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition) 데이터로 고양이와 개를 분류하는 PyTorch 프로젝트입니다. 사전학습 모델 없이 CNN을 직접 구성하고, v1부터 v5까지 개선하며 결과를 비교했습니다.

**최고 성능: v5, Validation Accuracy 96.24% / Loss 0.0983**

## 실험 결과

| 버전 | 주요 변경점 | 파라미터 수 | 학습 epoch | Train Acc | Val Loss | Val Acc |
|---|---|---:|---:|---:|---:|---:|
| v1 | 기본 CNN (Conv 3층) | 4.29M | 30 | 0.9956 | 1.5038 | 0.8006 |
| v2 | 데이터 증강, Early Stopping | 4.29M | 30 | 0.8702 | 0.2406 | 0.9048 |
| v3 | 채널 수 확대 (32-128-256) | 17.11M | 35 | 0.8907 | 0.2185 | 0.9100 |
| v4 | Conv 4층, Dropout 0.3 | 4.58M | 42 | 0.8991 | 0.1791 | 0.9316 |
| **v5** | Conv 5층, BatchNorm, Global Average Pooling, Dropout 0.4, AdamW | **1.57M** | 50 | 0.9542 | **0.0983** | **0.9624** |

- Train Acc는 마지막 epoch 기준입니다. Val 지표는 v1은 마지막 epoch, v2~v5는 Val Loss가 가장 낮았던 모델 기준입니다.
- v2~v5의 Train Acc는 증강된 이미지로 측정해 Val Acc보다 낮게 나올 수 있습니다.

### 버전별 관찰

- **v1 → v2**: v1은 Train Acc 99.6%, Val Acc 80.1%로 과적합이 뚜렷했습니다. 같은 모델에 증강과 Early Stopping을 적용하자 Val Acc가 약 10%p 올랐습니다.
- **v2 → v3**: 파라미터를 약 4배로 늘렸지만 Val Acc는 약 0.5%p 오르는 데 그쳤습니다.
- **v3 → v4**: 채널을 넓히는 대신 층을 하나 더 쌓고 Dropout을 추가해, 약 1/4의 파라미터로 더 높은 성능을 얻었습니다.
- **v4 → v5**: 파라미터가 가장 적으면서 성능은 가장 높았습니다. 여러 요소를 함께 바꿨기 때문에 각각의 기여도는 알 수 없습니다.

## 데이터

| 구분 | 이미지 수 | 비고 |
|---|---:|---|
| Train | 20,000 | 라벨이 있는 25,000장의 80% |
| Validation | 5,000 | 나머지 20% (`seed=42`) |
| Test | 12,500 | 라벨 없음, 제출용 |

라벨은 파일명에서 추출하며 `cat = 0`, `dog = 1`입니다.

## 학습 설정

- **입력**: 128 × 128 RGB
- **Batch size / Learning rate**: 32 / 0.001
- **Loss**: CrossEntropyLoss
- **Optimizer**: Adam (v1~v4), AdamW (v5)
- **Early Stopping** (v2~v5): Val Loss 기준, patience 5
- **데이터 증강** (v2~v5, 학습 데이터에만 적용): RandomResizedCrop, 좌우 반전, ±15도 회전, ColorJitter, 이동/기울이기, Random Erasing

## 프로젝트 구조

```text
ark/
├── data/
│   ├── data_loader.py      # Kaggle 데이터 다운로드
│   ├── EDA.ipynb           # 데이터 목록 및 라벨 확인
│   ├── train/              # 다운로드 후 생성
│   ├── test/               # 다운로드 후 생성
│   └── sample_submission.csv  # 다운로드 후 생성
└── script/
    └── train/
        └── train_v1.ipynb ~ train_v5.ipynb
```

## 실행 방법

### 1. 패키지 설치

```bash
pip install torch torchvision numpy pandas pillow tqdm matplotlib opencv-python kagglehub jupyter
```

GPU를 사용하려면 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 환경에 맞는 CUDA 버전을 설치하세요. GPU가 없으면 CPU로 실행됩니다.

### 2. 데이터 다운로드

[Kaggle API 인증](https://www.kaggle.com/docs/api)을 설정하고 대회 페이지에서 규칙에 동의한 뒤 실행합니다.

```bash
python data/data_loader.py
```

### 3. 학습 및 제출 파일 생성

`script/train/`의 노트북을 위에서부터 차례로 실행합니다. 데이터 경로가 `../../data`이므로 작업 디렉터리는 `script/train/`이어야 합니다.

제출 파일은 `data/`에 저장되며, `label`은 이미지가 개일 확률입니다.

| 노트북 | 제출 파일 | 모델 가중치 (`script/train/`) |
|---|---|---|
| v1 | `submission.csv` | 저장 안 함 |
| v2 | `submission_v2.csv` | `best_model.pth` |
| v3 | `train_v3_result.csv` | `best_model_v3.pth` |
| v4 | `train_v4_result.csv` | `best_model.pth` |
| v5 | `train_v5_result.csv` | `best_model.pth` |

> v2, v4, v5는 가중치 파일명이 같아 서로 덮어씁니다. 보관하려면 다음 노트북을 실행하기 전에 파일명을 바꾸세요.
