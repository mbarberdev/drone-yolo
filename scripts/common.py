"""Shared paths, config, logging, state and helpers for the drone YOLO pipeline."""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
# Big data lives OUTSIDE the project folder (and outside OneDrive-synced Documents) by default.
DATA = Path(os.environ.get("DRONE_DATA", str(Path.home() / "drone-yolo-data"))).resolve()
RAW = DATA / "raw"
DL = DATA / "downloads"
DS = DATA / "dataset"
RUNS = DATA / "runs"
WEIGHTS = DATA / "weights"
RESULTS = PROJECT / "results"
LOGS = PROJECT / "logs"

CLASSES = ["drone", "bird", "airplane", "helicopter"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for _d in (DATA, RAW, DL, DS, RUNS, WEIGHTS, RESULTS, LOGS):
    _d.mkdir(parents=True, exist_ok=True)


def get_logger() -> logging.Logger:
    log = logging.getLogger("drone")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(LOGS / "pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(fh)
        log.addHandler(sh)
    return log


def load_cfg(profile: str) -> dict:
    cfg = yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))
    if profile not in cfg["profiles"]:
        raise SystemExit(f"Unknown profile '{profile}'. Choose from {list(cfg['profiles'])}")
    cfg["p"] = cfg["profiles"][profile]
    cfg["profile"] = profile
    return cfg


# ---------- resumable state ----------
STATE_FILE = DATA / "state.json"


def state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def mark(key: str, value=True) -> None:
    s = state()
    s[key] = value
    STATE_FILE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def done(key: str) -> bool:
    return bool(state().get(key))


# ---------- hardware ----------
def pick_device():
    import torch

    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def free_gb(path: Path = DATA) -> float:
    return shutil.disk_usage(path).free / 1e9


def keep_awake(on: bool = True) -> None:
    """Stop Windows from sleeping while this process runs (auto-reverts when it exits)."""
    if os.name != "nt":
        return
    try:
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link (no extra disk) and fall back to copying."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def label_path_for(img: Path) -> Path:
    """Ultralytics convention: .../images/x.jpg -> .../labels/x.txt"""
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_labels(p: Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        try:
            out.append((int(float(v[0])), *map(float, v[1:5])))
        except ValueError:
            continue
    return out
