"""Drone YOLO pipeline: download -> build -> baseline -> s1 -> s2 -> mine -> s3 -> eval -> export.

Every step is resumable: re-running skips finished steps and resumes interrupted training.
Usage:  python scripts/pipeline.py [--profile full|quick|smoke] [--only STEP ...]
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
import traceback

from common import DATA, DS, RESULTS, RUNS, WEIGHTS, done, free_gb, get_logger, keep_awake, load_cfg, mark, pick_device

STEPS = ["download", "build", "s1", "s2", "mine", "s3", "eval"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    ap.add_argument("--only", nargs="*", choices=STEPS, help="run just these steps")
    ap.add_argument("--skip-download", action="store_true", help="data already in place")
    a = ap.parse_args()

    log = get_logger()
    cfg = load_cfg(a.profile)
    keep_awake(True)
    import torch, ultralytics

    log.info("=" * 70)
    log.info(f"Drone YOLO pipeline | profile={a.profile} | {platform.platform()} | python {sys.version.split()[0]}")
    log.info(f"torch {torch.__version__} | ultralytics {ultralytics.__version__} | device={pick_device()}"
             + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    log.info(f"data dir: {DATA} | free {free_gb():.0f} GB")
    if pick_device() == "cpu" and a.profile != "smoke":
        log.warning("No GPU detected! Training on CPU will take days. Check scripts/check_env.py output.")

    want = set(a.only or STEPS)
    if a.skip_download:
        want.discard("download")
    from download import download_all, download_baseline
    from build import build
    import train as T

    t0 = time.time()
    try:
        if "download" in want and not done("download"):
            download_all(cfg)
        if "build" in want and not done("build"):
            build(cfg)
        data = DS / "data.yaml"

        s1 = s2 = None
        if "s1" in want:
            s1 = T.stage1(cfg, data)
        if "s2" in want:
            s1 = s1 or RUNS / "s1_base640" / "weights" / "best.pt"
            s2 = T.stage2(cfg, data, s1)
        if "mine" in want and not done("mine"):
            s2 = s2 or RUNS / "s2_hires" / "weights" / "best.pt"
            T.mine_hard(cfg, s2)
        if "s3" in want:
            s2 = s2 or RUNS / "s2_hires" / "weights" / "best.pt"
            T.stage3(cfg, DS / "data_s3.yaml", s2)  # written by mine_hard
        if "eval" in want and (not done("final") or a.only):
            p = cfg["p"]
            base = WEIGHTS / cfg["data"]["baseline_file"]
            if not base.exists():
                base = download_baseline(cfg)
            cands = {
                "s1_base640": (RUNS / "s1_base640" / "weights" / "best.pt", p["s1"]["imgsz"]),
                "s2_hires": (RUNS / "s2_hires" / "weights" / "best.pt", p["s2"]["imgsz"]),
                "s3_hardneg": (RUNS / "s3_hardneg" / "weights" / "best.pt", p["s3"]["imgsz"]),
            }
            models = {"baseline_illimax": (base, 1280 if a.profile != "smoke" else p["s2"]["imgsz"]), **cands}
            rep = T.evaluate(cfg, models, data)
            T.finalize(cfg, rep, cands)
    except KeyboardInterrupt:
        log.warning("Stopped by user. Re-run run_all.bat to resume where it left off.")
        return 130
    except SystemExit as e:
        log.error(str(e))
        return 1
    except Exception:
        log.error("Pipeline failed:\n" + traceback.format_exc())
        log.error("Fix the issue (or send logs/pipeline.log to Claude) and re-run; finished steps are skipped.")
        return 1
    finally:
        keep_awake(False)

    log.info(f"ALL DONE in {(time.time() - t0) / 3600:.1f} h. Results: {RESULTS}")
    mark("complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
