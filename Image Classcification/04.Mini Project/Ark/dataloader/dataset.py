import json
from pathlib import Path

import numpy as np


def load_quickdraw(root="quickdraw_345x15000"):
    root = Path(root).expanduser()
    path = root / "classes.json"
    if not path.is_file():
        path = Path(__file__).with_name("classes.json")

    classes = json.loads(path.read_text(encoding="utf-8-sig"))
    X = np.load(root / "X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(root / "y.npy", mmap_mode="r", allow_pickle=False)

    if X.ndim == 2 and X.shape[1] == 784:
        X = X.reshape(-1, 28, 28)
    if X.ndim != 3 or X.shape[1:] != (28, 28) or X.dtype != np.uint8:
        raise ValueError("X.npy는 28×28 크기의 uint8 이미지 배열이어야 합니다.")
    if not len(X) or y.shape != (len(X),) or y.dtype.kind not in "iu":
        raise ValueError("이미지마다 정수 레이블이 하나씩 필요합니다.")
    if y.min() < 0 or y.max() >= len(classes):
        raise ValueError("레이블 번호가 classes.json 범위를 벗어났습니다.")

    return X, y, classes


class QuickDrawDataset:
    def __init__(self, root="quickdraw_345x15000"):
        self.X, self.y, self.classes = load_quickdraw(root)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        image = self.X[index, None].astype(np.float32) / 255.0
        return image, self.y[index].astype(np.int64)


def get_dataloader(root="quickdraw_345x15000", batch_size=64, shuffle=True):
    from torch.utils.data import DataLoader

    return DataLoader(QuickDrawDataset(root), batch_size=batch_size, shuffle=shuffle)