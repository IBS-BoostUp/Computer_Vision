from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from dataloader.dataset import load_quickdraw

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def read_names(path):
    if not path.is_file():
        return None
    names = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(names, list) or not all(isinstance(s, str) and s for s in names):
        raise ValueError("classes.json에는 클래스 이름을 배열로 저장하세요.")
    if len(names) != len(set(names)):
        raise ValueError("클래스 이름이 중복됩니다.")
    return names


def image_paths(folder):
    for path in folder.rglob("*"):
        if path.suffix.lower() in EXTENSIONS and path.is_file():
            yield path


def folders(source):
    groups = sorted(p for p in source.iterdir() if p.is_dir() and not p.name.startswith("."))
    counts = {p.name: sum(1 for _ in image_paths(p)) for p in groups}
    counts = {name: n for name, n in counts.items() if n}
    direct = any(p.is_file() and p.suffix.lower() in EXTENSIONS for p in source.iterdir())
    if direct and counts:
        raise ValueError("루트와 하위 폴더에 이미지가 섞여 있습니다. 클래스별 폴더만 지정하세요.")
    if direct:
        return [source], [source.name or "images"], [sum(1 for _ in image_paths(source))]
    if not counts:
        raise ValueError("X.npy와 y.npy 또는 클래스별 이미지 폴더가 필요합니다.")
    names = read_names(source / "classes.json") or list(counts)
    if not counts.keys() <= set(names):
        raise ValueError("classes.json에 없는 이미지 폴더가 있습니다.")
    return [source / name for name in names], names, [counts.get(name, 0) for name in names]


def quotas(counts, limit):
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if limit == 0 or limit >= total:
        return counts
    take = (counts > 0).astype(np.int64)
    if limit < take.sum():
        raise ValueError("표본 수는 비어 있지 않은 클래스 수 이상으로 지정하세요.")
    weights = (counts - take) * ((limit - take.sum()) / (total - take.sum()))
    take += weights.astype(np.int64)
    remaining = int(limit - take.sum())
    priority = np.argsort(-(weights % 1), kind="stable")
    take[priority[:remaining]] += 1
    return take


def preview(image):
    small = image.copy()
    small.thumbnail((100, 100), Image.Resampling.LANCZOS)
    data = io.BytesIO()
    small.save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def inspect_class(label, name, count, items, shared):
    hist = np.zeros(256, dtype=np.int64)
    average = np.zeros((28, 28), dtype=np.float64)
    examples = []
    valid = uniform = duplicates = failed = 0
    for source, read in items:
        try:
            image = read()
            image = image.convert("L" if image.mode in ("1", "L", "I", "F", "I;16") else "RGB")
            if not image.width or not image.height:
                raise ValueError("크기가 0인 이미지")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            failed += 1
            if len(shared["issues"]) < 15:
                shared["issues"].append([name, source, "열기 실패", type(exc).__name__])
            continue

        valid += 1
        gray = image if image.mode == "L" else image.convert("L")
        average += np.asarray(gray.resize((28, 28), Image.Resampling.BILINEAR), dtype=np.float64)
        h = np.asarray(gray.histogram(), dtype=np.int64)
        hist += h
        if image.mode == "RGB":
            shared["channels"][1:] += np.asarray(image.histogram()).reshape(3, 256)
        else:
            shared["channels"][0] += h

        size = f"{image.width} × {image.height}"
        shared["sizes"][size] = shared["sizes"].get(size, 0) + 1
        shared["modes"][image.mode] += 1
        mean = float(h @ shared["levels"] / (image.width * image.height))

        if np.count_nonzero(h) == 1 and len(image.getcolors(maxcolors=1) or []) == 1:
            uniform += 1
            if len(shared["issues"]) < 15:
                shared["issues"].append([name, source, "단색", f"밝기 {mean:.0f}"])

        digest = hashlib.blake2b(digest_size=16)
        digest.update(f"{image.mode}:{image.size}".encode())
        digest.update(image.tobytes())
        key = digest.digest()
        first = shared["seen"].get(key)
        if first is None:
            shared["seen"][key] = label
        else:
            duplicates += 1
            if first != label:
                shared["conflicts"].add(key)
            if len(shared["issues"]) < 15:
                issue = "다른 레이블" if first != label else "중복"
                shared["issues"].append([name, source, issue, shared["names"][first]])

        if len(examples) < 8:
            examples.append([source, preview(image)])
        for attr, sign in (("dark", 1), ("light", -1)):
            current = shared.get(attr)
            if current is None or sign * mean < sign * current[0]:
                shared[attr] = [mean, name, source, preview(image)]

    shared["hist"] += hist
    if valid:
        average = average / valid
        low, high = np.percentile(average, (40, 99.5))
        average = np.clip((average - low) / max(high - low, 1e-6), 0, 1) ** 0.8 * 255
        mean_image = preview(Image.fromarray(average.round().astype(np.uint8)).resize((56, 56), Image.Resampling.BILINEAR))
    else:
        mean_image = None
    return dict(id=label, name=name, count=int(count), valid=valid, failed=failed,
                uniform=uniform, duplicates=duplicates, examples=examples, average=mean_image, **metrics(hist))


def metrics(hist):
    n = int(hist.sum())
    if not n:
        return dict(mean=None, std=None, positive=None)
    levels = np.arange(256, dtype=np.float64)
    mean = float(hist @ levels / n)
    std = np.sqrt(hist @ ((levels - mean) ** 2) / n)
    return dict(mean=mean, std=float(std), positive=float(100 * (1 - hist[0] / n)))


def from_file(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image)


def analyze(source="quickdraw_345x15000", limit=20000, seed=42):
    source = Path(source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if limit < 0:
        raise ValueError("limit는 0 이상이어야 합니다.")
    rng = np.random.default_rng(seed)
    state = dict(hist=np.zeros(256, dtype=np.int64), levels=np.arange(256),
                 channels=np.zeros((4, 256), dtype=np.int64), modes={"L": 0, "RGB": 0},
                 sizes={}, issues=[], seen={}, conflicts=set())
    rows = []

    def summarize(names, counts, choose):
        state["names"] = names
        for label, (name, count, take) in enumerate(zip(names, counts, quotas(counts, limit))):
            items = choose(label, int(take))
            rows.append(inspect_class(label, name, count, items, state))

    if (source / "X.npy").is_file():
        kind = "NPY"
        X, y, names = load_quickdraw(source)
        counts = np.bincount(y.astype(np.int64, copy=False), minlength=len(names))
        ordered = bool(np.all(y[:-1] <= y[1:]))
        offsets = np.r_[0, counts.cumsum()]
        order = None if ordered else np.argsort(y, kind="stable")

        def choose(label, take):
            start, end = offsets[label:label + 2]
            indices = np.arange(start, end) if order is None else order[start:end]
            for i in rng.choice(indices, size=take, replace=False):
                yield f"X[{i}]", lambda i=i: Image.fromarray(X[i])

        summarize(names, counts, choose)
    else:
        if source.is_file():
            raise ValueError("X.npy와 y.npy가 든 폴더 또는 클래스별 이미지 폴더를 지정하세요.")
        kind = "폴더"
        groups, names, counts = folders(source)

        def choose(label, take):
            paths = sorted(image_paths(groups[label]))
            if len(paths) != counts[label]:
                raise ValueError("스캔 도중 파일 목록이 바뀌었습니다. 다시 실행하세요.")
            for i in rng.choice(len(paths), size=take, replace=False):
                path = paths[i]
                yield path.relative_to(source).as_posix(), lambda p=path: from_file(p)

        summarize(names, counts, choose)

    sums = {key:sum(r[key] for r in rows) for key in ("count","valid","failed","uniform","duplicates")}
    if not sums["valid"]:
        raise ValueError("읽을 수 있는 이미지가 없습니다. 파일 형식을 확인하세요.")
    channels = [{"name":k, **metrics(h)} for k,h in zip(("L","R","G","B"),state["channels"]) if h.sum()]
    sizes = sorted(state["sizes"].items(), key=lambda pair: -pair[1])
    return dict(source=source.name, kind=kind, seed=seed, limit=limit,
                rows=rows, sizes=sizes[:10], resolution_count=len(sizes),
                conflicts=len(state["conflicts"]), channels=channels,
                hist=state["hist"].tolist(), modes=state["modes"], issues=state["issues"],
                dark=state["dark"], light=state["light"], **sums, **metrics(state["hist"]))


def static_summary(result, quickdraw):
    r = result
    rows = []
    for item in r["rows"]:
        mean = "—" if item["mean"] is None else f"{item['mean']:.2f}"
        rows.append(
            f"<tr><td>{html.escape(item['name'])}</td><td>{item['count']:,}</td>"
            f"<td>{item['valid']:,}</td><td>{mean}</td>"
            f"<td>{item['uniform']:,}</td><td>{item['duplicates']:,}</td>"
            f"<td>{item['failed']:,}</td></tr>"
        )

    credit = ""
    if quickdraw:
        credit = (
            '<p><a href="https://github.com/googlecreativelab/quickdraw-dataset">'
            'Google, Inc. · The Quick, Draw! Dataset</a> · '
            '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></p>'
        )
    return f"""
    <style>nav,header button,#summary,main>section,footer{{display:none!important}}</style>
    <article class="paper box">
    <h2>{html.escape(r['source'])}</h2>
    <p>이미지 {r['count']:,}장 · 클래스 {len(rows):,}개 · 픽셀 분석 {r['valid']:,}장</p>
    <p>평균 밝기 {r['mean']:.2f} · 표준편차 {r['std']:.2f} · 0 초과 픽셀 {r['positive']:.2f}%</p>
    <p>단색 {r['uniform']:,}장 · 중복 {r['duplicates']:,}장 · 레이블 충돌 {r['conflicts']:,}그룹</p>
    <p class="note">차트와 예시를 보려면 파일을 브라우저로 열고 JavaScript를 활성화하세요.</p>
    <div class="scroll"><table><thead><tr><th>클래스</th><th>전체</th><th>분석</th>
    <th>평균 밝기</th><th>단색</th><th>중복</th><th>읽기 실패</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>{credit}
    </article>"""


def save_html(result, output="eda_report.html", title="이미지 데이터 탐색", quickdraw=False):
    template = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != ".html" or output.name == "report_template.html":
        raise ValueError("결과를 저장할 별도의 .html 경로를 지정하세요.")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = dict(result, quickdraw=quickdraw)
    values = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    values = values.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    page = template.replace("@@TITLE@@", html.escape(title).replace("@", "&#64;"))
    page = page.replace("@@STATIC@@", static_summary(result, quickdraw).replace("@", "&#64;"))
    page = page.replace("@@DATA@@", values)
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="이미지 분류 데이터 EDA와 HTML 보고서 생성")
    parser.add_argument("source", nargs="?", default="quickdraw_345x15000")
    parser.add_argument("-o", "--output", default="eda_report.html")
    parser.add_argument("--limit", type=int, default=20000, help="픽셀 분석 최대 장수. 0이면 전체")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--title", default="이미지 데이터 탐색")
    parser.add_argument("--quickdraw", action="store_true", help="Quick, Draw! 출처와 흰 배경 미리보기")
    args = parser.parse_args()

    result = analyze(args.source, limit=args.limit, seed=args.seed)
    path = save_html(result, args.output, args.title, args.quickdraw)
    print(f"전체 {result['count']:,}장 · 분석 {result['valid']:,}장 · 읽기 실패 {result['failed']:,}장")
    print(path)