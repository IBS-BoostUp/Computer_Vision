# MNIST로 손글씨 숫자를 분류해 봅니다

28×28 흑백 이미지 한 장을 보고 0부터 9까지 중 어떤 숫자인지 맞히는 문제입니다.

Kaggle 입문 대회 Digit Recognizer의 데이터로 CNN을 만들고, 학습하고, 평가하는 과정을 정리했습니다.

![손글씨풍 숫자 예시](images/fig-samples.png)

*MNIST 형식(28×28 흑백)에 맞춰 새로 그린 예시이며, 실제 데이터셋 이미지는 아닙니다.*

## 목차

- [MNIST와 대회](#mnist는-컴퓨터-비전의-타이타닉-데이터입니다)
- [EDA](#모델보다-데이터를-먼저-봐야-합니다)
- [데이터 로더](#데이터-로더-csv-한-줄을-이미지로-되돌리기)
- [CNN 모델](#cnn-모델-특징을-두-번-뽑고-두-번-연결합니다)
- [학습 루프](#학습-루프-예측하고-틀린-만큼-고치기를-반복합니다)
- [모델 평가](#모델-평가-10개-점수-중-가장-큰-것이-답입니다)

## MNIST는 컴퓨터 비전의 ‘타이타닉 데이터’입니다

MNIST(Modified National Institute of Standards and Technology)는 손글씨 숫자 이미지로 구성된 대표적인 머신러닝 데이터셋입니다. 이미지 분류 알고리즘과 신경망의 성능을 평가하는 데 널리 쓰입니다. 부스팅이나 회귀 모델을 배울 때 타이타닉 데이터를 쓰듯, 컴퓨터 비전에서는 MNIST로 시작한다고 이해하면 됩니다.

### Digit Recognizer 대회

참가자는 픽셀 데이터로 분류 모델을 학습시키고, 테스트 데이터의 예측 결과를 제출합니다.

| 항목 | 내용 |
|----|----|
| 대회명 | [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer/overview) |
| 주최 | Kaggle |
| 분야 | Computer Vision |
| 문제 유형 | Multi-class Classification |
| 데이터셋 | MNIST 기반 손글씨 이미지 |
| 입력 데이터 | 28×28 Grayscale Image |
| 출력 데이터 | 0~9 숫자 클래스 |
| 평가 지표 | Accuracy |
| 진행 방식 | 상시 참여 가능한 입문 대회 |

## 모델보다 데이터를 먼저 봐야 합니다

AI에서 모델이 제일 중요하다고 생각하기 쉽지만, 데이터를 살펴보는 EDA가 가장 중요합니다. 데이터의 특성과 개수를 알아야 어떤 모델, 전처리, 증강을 쓸지 정할 수 있습니다.

- **데이터 양과 모델:** ViT는 데이터가 많을수록 성능이 좋아지는 모델입니다. 원글 작성자가 부트캠프 CV 대회에서 ViT와 ResNet을 비교했을 때는 ResNet의 성능이 더 뛰어났습니다.
- **데이터 난이도와 깊이:** ResNet50, ResNet101처럼 같은 모델도 레이어 수가 다릅니다. 레이어가 많을수록 더 미세하고 복잡한 특징을 잡아내므로, 사람이 대충 봐도 판단할 수 있는 데이터라면 레이어 수를 줄이는 것이 더 좋은 전략일 수 있습니다.

### EDA 점검 항목

| EDA 항목         | 분석 내용               | 활용 목적           |
|------------------|-------------------------|---------------------|
| 데이터 개수      | Train/Test 샘플 수      | 데이터 규모 파악    |
| 클래스 분포      | 클래스별 이미지 개수    | 불균형 대응         |
| 이미지 크기      | Width, Height 분포      | Resize 전략         |
| 종횡비           | Width / Height          | 이미지 왜곡 방지    |
| 채널             | Grayscale, RGB, RGBA    | 입력 채널 결정      |
| 픽셀 분포        | Mean, Std, Histogram    | 정규화 전략         |
| 밝기·대비        | 이미지별 밝기와 명암    | Augmentation 설계   |
| 이미지 시각화    | 클래스별 대표 샘플      | 패턴 및 이상치 발견 |
| 중복 이미지      | 동일·유사 이미지 탐지   | Data Leakage 방지   |
| 라벨 품질        | 오라벨, 누락, 이상치    | 데이터 정제         |
| Train/Test 차이  | 해상도, 밝기, 분포 비교 | Domain Shift 확인   |
| 검증 데이터 구성 | 그룹·시간·촬영 환경     | Validation 설계     |

MNIST에서는 비중이 크지 않아 원글에서도 실제 EDA 과정은 생략했습니다. EDA 자체가 의미 없다는 뜻은 아닙니다.

## 데이터 로더: CSV 한 줄을 이미지로 되돌리기

이 데이터는 특이하게 이미지를 픽셀별 숫자로 CSV에 저장합니다. 한 줄이 이미지 한 장이고, 첫 열은 정답(`label`), 나머지 784개 열은 픽셀값(`pixel0`~`pixel783`)입니다.

![CSV 한 줄: label = 3, 이어서 픽셀 784개 / 28개씩 끊어서 28줄로 / 쌓으면 28×28 이미지: 28 × 28 = 784 / 가운데 10×10을 확대: 칸마다 0~255 값](images/fig-csv.png)

``` python
raw = np.loadtxt(DATA_DIR / "train.csv", delimiter=",", skiprows=1, dtype=np.float32)
labels = torch.from_numpy(raw[:, 0]).long()
images = torch.from_numpy(raw[:, 1:]).view(-1, 1, 28, 28) / 255.0  # = ToTensor()
images = (images - 0.1307) / 0.3081                                 # = Normalize

full_dataset = TensorDataset(images, labels)
train_dataset, val_dataset = random_split(
    full_dataset, [0.9, 0.1], generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

test_raw = np.loadtxt(DATA_DIR / "test.csv", delimiter=",", skiprows=1, dtype=np.float32)
test_images = (torch.from_numpy(test_raw).view(-1, 1, 28, 28) / 255.0 - 0.1307) / 0.3081
test_loader = DataLoader(TensorDataset(test_images), batch_size=64, shuffle=False)
```

### 코드 읽기

- `raw`: train.csv에서 첫 행(컬럼 이름)을 뺀 모든 데이터입니다.
- `labels`: `raw`의 첫 열, 즉 정답입니다.
- `images`: 나머지 784개 픽셀 열입니다.
- `.view(-1, 1, 28, 28)`: (이미지 수, 채널 수, 높이, 너비) 순서입니다. 흑백이라 채널은 1이고, `-1`은 데이터 개수에 맞춰 자동으로 계산하라는 뜻입니다.
- `TensorDataset`: 이미지 텐서와 정답 라벨을 하나로 묶어 `DataLoader`에서 쓸 수 있게 합니다.
- 테스트 데이터도 같은 방식으로 처리하며, 정답 열이 없다는 점만 다릅니다.

### 왜 255로 나누고 정규화할까요?

입력이 0~255처럼 크면 학습 중 계산되는 값과 기울기가 커져 최적화가 불안정해질 수 있습니다. 그래서 0~1 사이로 줄입니다. 이어서 평균을 빼고 표준편차로 나누는데, 여기서는 직접 계산하지 않고 공개된 MNIST 값(평균 0.1307, 표준편차 0.3081)을 사용했습니다.

![0 ~ 255: 원본 픽셀값 / 0 ~ 1: 255로 나누기 / 약 -0.42 ~ 2.82: 평균을 빼고 표준편차로 나누기](images/fig-norm.png)

### 학습용과 검증용 나누기

![두 데이터 모두 64장씩 묶어(batch) 모델에 넣습니다. 학습 데이터만 순서를 섞습니다.](images/fig-split.png)

*두 데이터 모두 64장씩 묶어(batch) 모델에 넣습니다. 학습 데이터만 순서를 섞습니다.*

## CNN 모델: 특징을 두 번 뽑고 두 번 연결합니다

이미지가 Convolution Layer와 Max Pooling Layer를 차례로 두 번 지나고, 마지막에 Fully Connected Layer를 두 번 거칩니다.

![28×28×1 입력이 16×14×14, 32×7×7을 거쳐 1568, 128, 10으로 이어지는 CNN 구조](images/fig-arch.png)

*아래 코드의 실제 크기에 맞춰 그렸습니다. 원글의 그림은 5×5 커널에 패딩이 없는 다른 예시라 중간 크기가 코드와 다릅니다.*

``` python
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)  # 출력 클래스 10개 (숫자 0~9)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # (N, 16, 14, 14)
        x = self.pool(self.relu(self.conv2(x)))  # (N, 32, 7, 7)
        x = x.view(-1, 32 * 7 * 7)               # Flatten
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```

`__init__`에는 필요한 레이어를 정의하고, `forward`에는 지나가는 순서를 지정합니다.

### Convolution Layer (conv1, conv2)

- `in_channels`: 입력의 채널 수입니다. 흑백 사진이므로 conv1은 1입니다.
- `out_channels`: 다음 레이어로 넘길 특징 맵의 수, 즉 필터 개수입니다. 이미지를 얼마나 다양한 각도로 볼지 정합니다.
- `kernel_size`: 가중치를 공유하는 필터의 크기입니다.
- `padding`: 상하좌우에 0을 1픽셀씩 덧붙입니다.

### 왜 패딩을 사용할까요?

Convolution을 하면 일반적으로 이미지의 높이와 너비가 작아집니다. 패딩을 쓰면 이 감소를 막거나 조절할 수 있습니다.

![패딩이 없으면 5×5가 3×3으로 줄고, 패딩 1이면 5×5가 유지되는 그림](images/fig-pad.png)

### ReLU와 MaxPool

ReLU는 음수를 0으로 바꾸는 활성화 함수입니다. MaxPool의 `kernel_size`는 최댓값을 고를 영역의 크기이고, `stride`는 한 번에 이동할 칸 수입니다. 3이라면 풀링한 뒤 3칸을 이동합니다. 여기서는 둘 다 2라서 크기가 절반이 됩니다.

![입력 28×28 / Conv 28×28: 패딩 덕분에 크기 유지 파랑은 양수, 빨강은 음수 / ReLU 28×28: 음수가 사라짐 / MaxPool 14×14: 크기는 절반, 특징은 유지](images/fig-maps.png)

*예시 숫자에 세로 경계 필터 하나를 실제로 계산한 결과입니다. 학습된 필터의 결과는 아닙니다.*

### Fully Connected Layer

- conv2의 채널 32개와 풀링을 거친 크기 7×7을 곱하면 특징은 32 × 7 × 7 = 1,568개입니다.
- 이런 다차원 데이터를 1차원으로 펴는 것을 **Flatten**이라고 합니다.
- 128은 뉴런 수입니다. 원하는 수를 넣어도 되지만 관례적으로 2의 거듭제곱을 씁니다.
- 마지막은 128개 뉴런을 10개 클래스로 연결하므로 `(128, 10)`입니다.

## 학습 루프: 예측하고, 틀린 만큼 고치기를 반복합니다

![기울기 초기화: optimizer.zero_grad() / 예측: model(images) / loss 계산: criterion(outputs, labels) / 역전파: loss.backward() / 가중치 수정: optimizer.step()](images/fig-loop.png)

*64장 묶음마다 이 과정을 한 번씩 수행합니다. 전체 학습 데이터를 한 바퀴 돌면 1 epoch입니다.*

``` python
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}')
```

epoch마다 `model.train()`으로 학습 모드를 켜고 누적 loss를 0으로 되돌립니다. 묶음마다 loss를 더해 두었다가, 마지막에 평균을 출력합니다.

> **보충:** 원글의 코드는 핵심 부분만 실은 것이라, 실행하려면 아래 준비 코드가 맨 앞에 필요합니다. 경로와 epoch 수는 예시이니 환경에 맞게 바꾸세요.

``` python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset, random_split

DATA_DIR = Path("data")  # train.csv, test.csv가 있는 폴더
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_epochs = 5
```

## 모델 평가: 10개 점수 중 가장 큰 것이 답입니다

![손글씨풍 숫자 예시](images/fig-argmax.png)

*모델이 낸 10개 점수 중 가장 큰 3을 고릅니다. 점수는 설명용 예시입니다.*

![손글씨풍 숫자 예시](images/fig-acc.png)

*10장 중 9장을 맞혔다면 정확도는 9 ÷ 10 = <strong>90%</strong>입니다. 설명용 예시입니다.*

``` python
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
```

1.  `model.eval()`로 평가 모드로 바꾸고 정답 수와 전체 수를 0으로 둡니다.
2.  `torch.no_grad()`로 기울기 계산을 막습니다. 평가할 때는 가중치를 고치지 않기 때문입니다.
3.  검증 데이터를 예측하고, 각 행에서 점수가 가장 큰 클래스를 뽑습니다.
4.  전체 개수를 더하고, 예측과 라벨이 같으면 정답 수도 더합니다.

정확도를 출력하려면 마지막에 `print(f"Accuracy: {correct / total:.4f}")`를 추가하면 됩니다.
