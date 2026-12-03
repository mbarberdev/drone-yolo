"""Merge Seraphim + Master-Reservoir into one 4-class YOLO dataset with leak-resistant splits.

Unified classes: 0 drone, 1 bird, 2 airplane, 3 helicopter
Master-Reservoir source ids: 0 Drone, 1 Bird, 2 Helicopter, 3 Airplane  -> remapped
Seraphim: single class -> everything becomes 0 (drone)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import CLASSES, DS, IMG_EXT, RAW, get_logger, link_or_copy, mark, read_labels

log = get_logger()
MASTER_REMAP = {0: 0, 1: 1, 2: 3, 3: 2}


def _index(root: Path):
    """Pair every image under root with its label file (images/ -> labels/ swap first, then by unique stem)."""
    images, labels_by_stem = [], defaultdict(list)
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        s = p.suffix.lower()
        if s in IMG_EXT:
            images.append(p)
        elif s == ".txt" and p.name.lower() not in ("classes.txt", "readme.txt") and "version_logs" not in p.parts:
            labels_by_stem[p.stem].append(p)
    pairs = []
    for img in images:
        lab = None
        parts = list(img.parts)
        idx = [i for i, q in enumerate(parts) if q.lower() == "images"]
        cands = [Path(*parts[:i], "labels", *parts[i + 1 :]) for i in reversed(idx)]
        if len(idx) > 1:
            cands.append(Path(*["labels" if q.lower() == "images" else q for q in parts]))
        for c in cands:
            c = c.with_suffix(".txt")
            if c.exists():
                lab = c
                break
        same = labels_by_stem.get(img.stem, [])
        if lab is None and len(same) == 1:
            lab = same[0]
        if lab is None and len(same) > 1:
            # Seraphim keeps images and labels in parallel batch_NNN folders: match on the batch name too.
            batches = {q for q in img.parts if q.startswith("batch_")}
            hits = [l for l in same if batches & set(l.parts)]
            lab = hits[0] if len(hits) == 1 else None
        pairs.append((img, lab))
    return pairs


_rf = re.compile(r"(_(jpg|jpeg|png))?\.rf\.[0-9a-f]+$", re.I)
_num = re.compile(r"^(.*?)[_\-\s\.]*(\d+)$")


def group_key(stem: str) -> str:
    """Frames of the same video should land in the same split. Group by name prefix + 300-frame block."""
    s = _rf.sub("", stem)
    m = _num.match(s)
    if m:
        return f"{m.group(1)}#{int(m.group(2)) // 300}"
    return s


def _h(p: Path) -> str:
    return hashlib.md5(str(p).encode()).hexdigest()[:6]


def _bucket(key: str, seed: int) -> float:
    h = hashlib.md5(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _clean(rows, remap):
    out = []
    for c, x, y, w, h in rows:
        c = remap(c)
        if c is None:
            continue
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        w, h = min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)
        if w * h <= 1e-7:
            continue
        out.append((c, x, y, w, h))
    return out


def _write(split: str, name: str, img: Path, rows) -> Path:
    dst_img = DS / split / "images" / f"{name}{img.suffix.lower()}"
    link_or_copy(img, dst_img)
    dst_lab = DS / split / "labels" / f"{name}.txt"
    dst_lab.parent.mkdir(parents=True, exist_ok=True)
    dst_lab.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows), encoding="utf-8")
    return dst_img


def motion_blur(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Linear motion smear like a 1-5 m/s drone during exposure (length scales with image width)."""
    scale = img.shape[1] / 640
    length = max(3, int(rng.uniform(5, 21) * scale)) | 1
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), rng.uniform(0, 180), 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k)


def _assign(imgs, seed, test_frac, val_frac):
    """Group-aware split (video frames stay together). If grouping leaves a split badly under-filled
    (e.g. a source whose files share one name prefix), fall back to a per-image split for that source."""
    def by(key_fn):
        out = []
        for im in imgs:
            b = _bucket(key_fn(im), seed)
            out.append("test" if b < test_frac else "val" if b < test_frac + val_frac else "train")
        return out

    sp = by(lambda im: group_key(im.stem))
    n = max(len(imgs), 1)
    ok = all(sp.count(k) / n >= f * 0.5 for k, f in (("val", val_frac), ("test", test_frac)) if f > 0)
    if not ok and len(imgs) >= 20:
        log.warning(f"  group split unbalanced ({Counter(sp)}); using per-image split for this source")
        sp = by(lambda im: str(im))
    return sp


def build(cfg) -> Path:
    d = cfg["data"]
    seed, rng = d["seed"], random.Random(d["seed"])
    for sub in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (DS / sub / kind).mkdir(parents=True, exist_ok=True)

    stats = defaultdict(Counter)
    train_drone_imgs = []

    def add(split, name, img, rows):
        dst = _write(split, name, img, rows)
        stats[split]["images"] += 1
        if not rows:
            stats[split]["background"] += 1
        for r in rows:
            stats[split][CLASSES[r[0]]] += 1
        if split == "train" and any(r[0] == 0 for r in rows):
            train_drone_imgs.append(dst)

    # ---- Seraphim (drone only) ----
    ser = RAW / "seraphim"
    for split_dir in ("train", "test"):
        root = ser / split_dir
        if not root.exists():
            log.warning(f"Missing {root} (skipped)")
            continue
        pairs = _index(root)
        miss = sum(1 for _, l in pairs if l is None)
        log.info(f"Seraphim {split_dir}: {len(pairs):,} images, {miss:,} without labels (dropped)")
        items = []
        for img, lab in pairs:
            if lab is None:
                continue
            rows = _clean(read_labels(lab), lambda c: 0)
            if rows:
                items.append((img, rows))
        if split_dir == "test":
            splits = ["test"] * len(items)
        else:
            splits = _assign([i for i, _ in items], seed, 0.0, d["val_frac"])
        for (img, rows), split in zip(items, splits):
            add(split, f"ser_{_h(img)}_{img.stem}", img, rows)

    # ---- Master-Reservoir (drone / bird / helicopter / airplane) ----
    mroot = RAW / "master"
    for part in sorted(p for p in mroot.iterdir() if p.is_dir()) if mroot.exists() else []:
        pairs = _index(part)
        miss = sum(1 for _, l in pairs if l is None)
        log.info(f"Master {part.name}: {len(pairs):,} images, {miss:,} without label files (kept as background)")
        splits = _assign([img for img, _ in pairs], seed + 1, d["test_frac"], d["val_frac"])
        for (img, lab), split in zip(pairs, splits):
            rows = _clean(read_labels(lab) if lab else [], lambda c: MASTER_REMAP.get(c))
            add(split, f"mr_{_h(img)}_{img.stem}", img, rows)

    if stats["train"]["images"] == 0:
        raise SystemExit("No training images were found. Check the download step and logs/pipeline.log.")

    # ---- Motion-blur copies of some drone images (simulates 1-5 m/s flight smear) ----
    n_blur = int(len(train_drone_imgs) * d["motion_blur_frac"])
    for i, src in enumerate(rng.sample(train_drone_imgs, n_blur)):
        im = cv2.imread(str(src))
        if im is None:
            continue
        dst = DS / "train" / "images" / f"blur_{src.stem}.jpg"
        cv2.imwrite(str(dst), motion_blur(im, rng), [cv2.IMWRITE_JPEG_QUALITY, 92])
        lab = DS / "train" / "labels" / f"{src.stem}.txt"
        (DS / "train" / "labels" / f"blur_{src.stem}.txt").write_text(lab.read_text(encoding="utf-8"), encoding="utf-8")
        stats["train"]["motion_blur_copies"] += 1
        if (i + 1) % 2000 == 0:
            log.info(f"  motion blur {i + 1:,}/{n_blur:,}")

    data_yaml = DS / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(DS), "train": "train/images", "val": "val/images", "test": "test/images",
                        "names": dict(enumerate(CLASSES))}, sort_keys=False),
        encoding="utf-8",
    )
    summary = {k: dict(v) for k, v in stats.items()}
    (DS / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Dataset summary:\n" + json.dumps(summary, indent=2))
    mark("build")
    return data_yaml
