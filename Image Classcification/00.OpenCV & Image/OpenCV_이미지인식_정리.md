# 컴퓨터에게 이미지는 숫자표입니다

아래는 웃고 있는 12×12 픽셀 이미지입니다. 0에 가까울수록 검은색, 255에 가까울수록 흰색입니다.

이 숫자를 읽고, 바꾸고, 분석하는 도구가 OpenCV입니다.

![웃는 얼굴 12×12 픽셀 아트. 각 칸에 밝기 값이 적혀 있음](images/fig-face.png)

## 목차

- [픽셀과 숫자](#이미지-데이터는-전부-픽셀별-숫자값입니다)
- [OpenCV](#opencv는-ai-모델이-아니라-이미지를-다루는-도구입니다)
- [이미지 로드](#이미지-로드-파일을-numpy-배열로-바꾸기)
- [동영상](#동영상-출력-이미지를-한-장씩-이어서-보여주기)
- [웹캠](#웹캠-출력-끝나지-않는-동영상)
- [데이터 증강](#데이터-증강-한-장으로-여러-장의-학습-데이터-만들기)
- [주의할 점](#주의-정답이-달라지는-변형은-피해야-합니다)

## 이미지 데이터는 전부 픽셀별 숫자값입니다

위의 얼굴에서 색을 빼면 컴퓨터가 보는 모습이 됩니다. 눈과 입 자리에만 작은 숫자가 모여 있습니다.

### 왜 최대값이 255일까요?

픽셀 하나를 1바이트에 저장하기 때문입니다. 1바이트는 8비트이고, 1비트가 늘 때마다 표현할 수 있는 경우의 수는 2배가 됩니다. 8비트면 2⁸ = 256가지이고, 0부터 세므로 최대값은 255입니다.

![같은 얼굴을 색 없이 숫자로만 나타낸 표](images/fig-numbers.png)

*같은 이미지를 컴퓨터가 보는 방식*

![8비트가 모두 1일 때: 128+64+32+16+8+4+2+1 = 255](images/fig-byte.png)

*8비트가 모두 1일 때: 128+64+32+16+8+4+2+1 = **255***

### 컬러는 픽셀마다 숫자가 3개입니다

흑백은 1픽셀당 1바이트입니다. 컬러는 빨강(R), 초록(G), 파랑(B) 값이 모두 필요해서 1픽셀당 3바이트가 들어갑니다.

![컬러 이미지: 1픽셀 = 3바이트 / B 채널: 파랑 값만 / G 채널: 초록 값만 / R 채널: 빨강 값만](images/fig-channels.png)

### 사진이 판단이 되기까지

![1. 로드: 이미지 파일을 읽습니다 / 2. 픽셀값 받기: 픽셀 단위로 뜯습니다 / 3. 데이터 전처리: 예: 흑백 변환 / 4. 특징 추출: 예: 윤곽선 / 5. 판단: 예: “자동차”](images/fig-pipeline.png)

## OpenCV는 AI 모델이 아니라 이미지를 다루는 도구입니다

OpenCV(Open Source Computer Vision Library)는 이미지와 동영상을 읽고, 변환하고, 분석하기 위한 오픈소스 컴퓨터 비전 라이브러리입니다. C++ 기반으로 개발되었고 Python 등 여러 언어에서 쓸 수 있습니다.

인공지능 모델 그 자체는 아니지만, YOLO나 CNN 같은 모델과 함께 전처리·시각화·영상 입력에 폭넓게 사용합니다.

## 이미지 로드: 파일을 NumPy 배열로 바꾸기

저장된 이미지 파일을 Python에서 쓸 수 있도록 읽는 과정으로, `cv2.imread()`를 사용합니다. 결과는 픽셀값이 담긴 NumPy 배열(`ndarray`)이며, 컬러 이미지는 일반적으로 `(높이, 너비, 채널)` 형태의 3차원 배열입니다.

![1080×1920 크기의 B, G, R 판 세 장이 겹쳐 하나의 컬러 이미지가 되는 그림](images/fig-shape.png)

*`image.shape`가 `(1080, 1920, 3)`이라는 말의 뜻*

### 주요 함수

| 함수                      | 설명             |
|---------------------------|------------------|
| `cv2.imread()`            | 이미지 파일 읽기 |
| `cv2.imshow()`            | 이미지 화면 출력 |
| `cv2.waitKey()`           | 키보드 입력 대기 |
| `cv2.destroyAllWindows()` | OpenCV 창 닫기   |
| `cv2.imwrite()`           | 이미지 파일 저장 |

### 예제 코드

``` python
import cv2

# 이미지 불러오기
image = cv2.imread("1.jpg")

if image is None:
    raise FileNotFoundError("이미지를 찾을 수 없습니다.")

# 이미지 정보 출력
print("이미지 크기:", image.shape)
print("이미지 데이터 타입:", image.dtype)

# 이미지 출력
cv2.imshow("Image", image)

# 키보드 입력이 있을 때까지 대기
cv2.waitKey(0)

# 모든 창 닫기
cv2.destroyAllWindows()
```

1920×1080 크기의 컬러 이미지를 불러왔다면 이렇게 출력됩니다.

```
이미지 크기: (1080, 1920, 3)
이미지 데이터 타입: uint8
```

마지막 `3`은 BGR(Blue, Green, Red) 채널입니다. OpenCV는 일반적으로 RGB가 아닌 **BGR 순서**로 컬러 이미지를 처리합니다. 순서를 바꿔 읽으면 색이 이렇게 달라집니다.

![채널 순서를 맞게 해석 / BGR을 RGB로 잘못 해석: 빨강과 파랑이 뒤바뀝니다](images/fig-bgr.png)

## 동영상 출력: 이미지를 한 장씩 이어서 보여주기

동영상은 여러 장의 이미지(프레임)가 시간 순서대로 이어진 것입니다. OpenCV는 `cv2.VideoCapture()`로 파일을 열고 프레임 단위로 읽어 처리합니다. 30FPS 동영상은 1초에 30장을 표시합니다.

![프레임 0: 0.00초 / 프레임 10: 0.33초 / 프레임 20: 0.67초 / 프레임 30: 1.00초 / 프레임 40: 1.33초](images/fig-frames.png)

*30FPS라면 프레임 간격은 1000 ÷ 30 ≈ 33ms입니다. 그림은 움직임이 잘 보이도록 10프레임마다 한 장씩 뽑았습니다.*

### 주요 함수

| 함수                 | 설명                       |
|----------------------|----------------------------|
| `cv2.VideoCapture()` | 동영상 파일 열기           |
| `cap.read()`         | 프레임 읽기                |
| `cap.isOpened()`     | 동영상 열기 성공 여부 확인 |
| `cap.get()`          | FPS, 해상도 등의 정보 확인 |
| `cap.release()`      | 동영상 자원 해제           |

### 예제 코드

``` python
import cv2

# 동영상 불러오기
cap = cv2.VideoCapture("video.mp4")

if not cap.isOpened():
    raise RuntimeError("동영상을 열 수 없습니다.")

# FPS 확인
fps = cap.get(cv2.CAP_PROP_FPS)
print("FPS:", fps)

while True:
    # 프레임 읽기
    ret, frame = cap.read()

    # 동영상이 끝나면 반복 종료
    if not ret:
        break

    # 프레임 출력
    cv2.imshow("Video", frame)

    # q 키를 누르면 종료
    if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

`cap.read()`는 두 개의 값을 반환합니다.

- `ret`: 프레임을 정상적으로 읽었는지 나타내는 Boolean 값
- `frame`: 실제 이미지 데이터(NumPy 배열)

`cv2.waitKey()`는 밀리초 단위로 키 입력을 기다립니다. 30FPS 영상이라면 `cv2.waitKey(33)`을 쓸 수 있습니다. 단, 실제 재생 속도는 영상 처리 시간과 시스템 성능에 따라 달라질 수 있습니다.

> **보충:** 파일에 따라 FPS를 읽지 못해 `fps`가 0이 되면 `1000 / fps`에서 오류가 납니다. `fps = cap.get(cv2.CAP_PROP_FPS) or 30`처럼 기본값을 두면 안전합니다.

## 웹캠 출력: 끝나지 않는 동영상

연결된 웹캠의 영상을 실시간으로 받아 처리할 수 있습니다. 동영상 파일과 달리 카메라에서 새 프레임이 계속 전달됩니다. 얼굴 인식, 객체 탐지, 실시간 모션 감지 같은 프로젝트의 기초가 됩니다.

![카메라 원본: cap.read() / 좌우 반전: cv2.flip(frame, 1) — 거울처럼 보입니다 / 흑백 변환: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)](images/fig-webcam.png)

### 예제 코드

``` python
import cv2

# 기본 웹캠 실행
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("웹캠을 실행할 수 없습니다.")

while True:
    # 카메라 프레임 읽기
    ret, frame = cap.read()

    if not ret:
        break

    # 좌우 반전
    frame = cv2.flip(frame, 1)

    # 웹캠 화면 출력
    cv2.imshow("Webcam", frame)

    # q 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

`cv2.VideoCapture(0)`의 `0`은 카메라 장치 번호입니다. 일반적으로 `0`은 기본 카메라이고, 여러 대가 연결되어 있다면 `1`, `2` 등을 사용합니다.

### 실습: 웹캠을 흑백 영상으로 변환하기

``` python
import cv2

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    # BGR 이미지를 흑백으로 변환
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # 원본 이미지
    cv2.imshow("Original", frame)

    # 흑백 이미지
    cv2.imshow("Grayscale", gray)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

## 데이터 증강: 한 장으로 여러 장의 학습 데이터 만들기

기존 이미지를 변형해 새로운 학습 데이터를 만드는 기술입니다. 딥러닝 모델은 다양한 환경의 이미지를 학습할수록 새로운 데이터에 일반화할 가능성이 높아지지만, 충분한 데이터를 직접 모으기는 어렵기 때문에 사용합니다.

![원본 / 좌우 반전: 이미지를 좌우로 뒤집기 cv2.flip() / 회전: 특정 각도만큼 회전 (30도) cv2.warpAffine() / 크기 변경: 확대 또는 축소 (224×224) cv2.resize() / 밝기 조절: 밝기 증가 또는 감소 (+50) cv2.convertScaleAbs() / 블러: 흐림 효과 적용 cv2.GaussianBlur() / 노이즈 추가: 임의의 잡음 추가 (표준편차 20) NumPy 활용](images/fig-augment.png)

*한 장의 예시 그림에 각 변형을 적용한 결과입니다. 블러는 차이가 보이도록 아래 코드의 (5, 5)보다 강하게 적용했습니다.*

### 예제 코드: 다양한 데이터 증강 적용

``` python
import cv2
import numpy as np

# 이미지 불러오기
image = cv2.imread("image.jpg")

if image is None:
    raise FileNotFoundError("이미지를 찾을 수 없습니다.")

height, width = image.shape[:2]

# 1. 좌우 반전
flipped = cv2.flip(image, 1)

# 2. 30도 회전
center = (width // 2, height // 2)

matrix = cv2.getRotationMatrix2D(
    center,
    30,
    1.0
)

rotated = cv2.warpAffine(
    image,
    matrix,
    (width, height)
)

# 3. 크기 변경
resized = cv2.resize(
    image,
    (224, 224)
)

# 4. 밝기 증가
bright = cv2.convertScaleAbs(
    image,
    alpha=1.0,
    beta=50
)

# 5. 블러
blurred = cv2.GaussianBlur(
    image,
    (5, 5),
    0
)

# 6. 가우시안 노이즈 추가
noise = np.random.normal(
    0, 20, image.shape
)

noisy = np.clip(
    image.astype(np.float32) + noise,
    0,
    255
).astype(np.uint8)

# 결과 출력
cv2.imshow("Original", image)
cv2.imshow("Flipped", flipped)
cv2.imshow("Rotated", rotated)
cv2.imshow("Resized", resized)
cv2.imshow("Bright", bright)
cv2.imshow("Blurred", blurred)
cv2.imshow("Noisy", noisy)

cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 실습: 증강된 이미지 자동 저장하기

데이터 증강은 일반적으로 딥러닝 모델을 학습시키기 전에 사용합니다. 다음 코드는 한 이미지에 여러 변형을 적용하고 결과를 파일로 저장합니다.

``` python
import cv2
import os

# 저장 폴더 생성
os.makedirs("augmented", exist_ok=True)

image = cv2.imread("image.jpg")

if image is None:
    raise FileNotFoundError("이미지를 찾을 수 없습니다.")

height, width = image.shape[:2]

# 회전 행렬
matrix = cv2.getRotationMatrix2D(
    (width // 2, height // 2),
    15,
    1.0
)

# 이미지 증강
augmented_images = {
    "original": image,
    "flip": cv2.flip(image, 1),
    "rotate": cv2.warpAffine(
        image, matrix, (width, height)
    ),
    "bright": cv2.convertScaleAbs(
        image, alpha=1.0, beta=40
    ),
    "blur": cv2.GaussianBlur(
        image, (5, 5), 0
    )
}

# 이미지 저장
for name, img in augmented_images.items():
    path = f"augmented/{name}.jpg"
    cv2.imwrite(path, img)

print("이미지 증강 완료!")
```

## 주의: 정답이 달라지는 변형은 피해야 합니다

데이터 증강을 무조건 많이 적용한다고 모델 성능이 좋아지는 것은 아닙니다.

![정답: 6 / 180도 회전하면 9처럼 보임](images/fig-six.png)

*숫자 인식에서는 회전만으로 원래 정답이 달라질 수 있습니다.*

![원본과 바운딩 박스 / 반전 후: 빨간 점선: 옛 좌표 그대로 파란 실선: 함께 변환한 좌표](images/fig-bbox.png)

*객체 탐지 학습에서는 이미지를 회전하거나 반전할 때 박스 좌표도 함께 변환해야 합니다.*
