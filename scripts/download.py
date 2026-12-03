"""Download and unpack datasets + baseline weights from Hugging Face (resumable, disk-aware)."""
from __future__ import annotations

import zipfile
from pathlib import Path

from common import DL, RAW, WEIGHTS, done, free_gb, get_logger, mark

log = get_logger()


def _extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        log.info(f"Extracting {zip_path.name}: {len(members):,} entries -> {dest}")
        for i, m in enumerate(members, 1):
            z.extract(m, dest)
            if i % 20000 == 0:
                log.info(f"  ...{i:,}/{len(members):,}")


def _fetch(repo: str, filename: str, repo_type: str, size_hint_gb: float, min_free: float) -> Path:
    from huggingface_hub import hf_hub_download

    need = size_hint_gb * 2.1 + min_free  # zip + extracted copy + safety margin
    if free_gb() < need:
        raise SystemExit(
            f"Not enough disk for {filename}: {free_gb():.0f} GB free, need ~{need:.0f} GB. "
            "Free space or set DRONE_DATA to a bigger drive, then re-run (finished parts are kept)."
        )
    log.info(f"Downloading {repo}/{filename} (~{size_hint_gb:.1f} GB)")
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type=repo_type, local_dir=DL / repo.replace("/", "__")))


def _sizes(repo: str, repo_type: str) -> dict[str, float]:
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo, repo_type=repo_type, files_metadata=True)
    return {s.rfilename: (s.size or 0) / 1e9 for s in info.siblings}


def download_baseline(cfg) -> Path:
    from huggingface_hub import hf_hub_download

    d = cfg["data"]
    p = Path(hf_hub_download(repo_id=d["baseline_repo"], filename=d["baseline_file"], local_dir=WEIGHTS))
    log.info(f"Baseline weights: {p}")
    return p


def download_all(cfg) -> None:
    d = cfg["data"]
    min_free = d["min_free_gb"]

    # Seraphim: zipped batches under train/ and test/ (images and labels zipped separately)
    sizes = _sizes(d["seraphim_repo"], "dataset")
    zips = sorted(f for f in sizes if f.endswith(".zip") and f.split("/")[0] in ("train", "test"))
    log.info(f"Seraphim archives: {len(zips)}")
    for f in zips:
        key = f"dl:seraphim:{f}"
        if done(key):
            continue
        p = _fetch(d["seraphim_repo"], f, "dataset", sizes[f], min_free)
        # e.g. train/images/batch_001.zip -> raw/seraphim/train/images/batch_001/
        dest = RAW / "seraphim" / Path(f).parent / Path(f).stem
        _extract(p, dest)
        p.unlink(missing_ok=True)
        mark(key)

    # Master-Reservoir: two big zips (drone / bird / helicopter / airplane)
    sizes = _sizes(d["master_repo"], "dataset")
    for f in d["master_files"]:
        key = f"dl:master:{f}"
        if done(key):
            continue
        p = _fetch(d["master_repo"], f, "dataset", sizes.get(f, 30), min_free)
        _extract(p, RAW / "master" / Path(f).stem)
        p.unlink(missing_ok=True)
        mark(key)

    download_baseline(cfg)
    mark("download")
    log.info(f"Downloads complete. Free disk: {free_gb():.0f} GB")
