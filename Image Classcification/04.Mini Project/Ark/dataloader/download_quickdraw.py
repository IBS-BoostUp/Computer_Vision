"""Quick, Draw! numpy_bitmap에서 클래스마다 앞 N장을 받아 X.npy / y.npy로 저장.

출처: Google, Inc. · The Quick, Draw! Dataset (CC BY 4.0)
https://github.com/googlecreativelab/quickdraw-dataset
"""
import argparse
import ast
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"


def fetch(url, start, end, tries=5):
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if len(data) != end - start + 1:
                raise IOError(f"{len(data)} bytes, expected {end - start + 1}")
            return data
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def header(url):
    head = fetch(url, 0, 1023)
    if head[:6] != b"\x93NUMPY":
        raise ValueError(f"npy 파일이 아닙니다: {url}")
    major = head[6]
    size_bytes = 2 if major == 1 else 4
    hlen = int.from_bytes(head[8:8 + size_bytes], "little")
    offset = 8 + size_bytes + hlen
    meta = ast.literal_eval(head[8 + size_bytes:offset].decode("latin1"))
    if meta["descr"] != "|u1" or meta["fortran_order"] or meta["shape"][1] != 784:
        raise ValueError(f"예상과 다른 형식: {meta}")
    return offset, meta["shape"][0]


def download(label, name, per_class, X):
    url = BASE + urllib.parse.quote(name) + ".npy"
    offset, total = header(url)
    if total < per_class:
        raise ValueError(f"{name}: {total}장뿐입니다.")
    data = fetch(url, offset, offset + per_class * 784 - 1)
    X[label * per_class:(label + 1) * per_class] = np.frombuffer(data, np.uint8).reshape(-1, 28, 28)
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=15000)
    parser.add_argument("--out", default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    classes = json.loads(Path(__file__).with_name("classes.json").read_text(encoding="utf-8-sig"))
    out = Path(args.out or f"quickdraw_{len(classes)}x{args.per_class}")
    out.mkdir(parents=True, exist_ok=True)
    n = len(classes) * args.per_class

    part = out / "X.npy.part"
    X = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(n, 28, 28))
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(download, i, c, args.per_class, X) for i, c in enumerate(classes)]
        for job in as_completed(jobs):
            job.result()
            done += 1
            if done % 25 == 0 or done == len(classes):
                print(f"{done}/{len(classes)}", flush=True)
    X.flush()
    del X
    part.replace(out / "X.npy")
    np.save(out / "y.npy", np.repeat(np.arange(len(classes), dtype=np.int64), args.per_class))
    (out / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    main()
