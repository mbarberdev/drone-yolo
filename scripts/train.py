"""Staged training, hard-example mining, evaluation and export."""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

from common import CLASSES, DS, RESULTS, RUNS, get_logger, label_path_for, link_or_copy, mark, pick_device, read_labels, state

log = get_logger()


# ------------------------------------------------------------------ random subsets
def _pick(split: str, n, seed: int) -> list[Path]:
    """Random (not first-N) sample of a split; the same seed always gives the same files."""
    files = sorted((DS / split / "images").iterdir())
    if n and n < len(files):
        files = random.Random(f"{seed}:{split}:{n}").sample(files, n)
    return files


def _write_list(name: str, files) -> str:
    f = DS / f"{name}.txt"
    f.write_text("\n".join(str(Path(x).resolve()) for x in files) + "\n", encoding="utf-8")
    return str(f)


def subset_data(tag: str, cfg: dict, train_n=None, val_n=None, test_n=None, train_list: str | None = None) -> Path:
    seed = cfg["data"]["seed"]
    y = {"path": str(DS),
         "train": train_list or (_write_list(f"{tag}_train", _pick("train", train_n, seed)) if train_n else "train/images"),
         "val": _write_list(f"{tag}_val", _pick("val", val_n, seed)) if val_n else "val/images",
         "test": _write_list(f"{tag}_test", _pick("test", test_n, seed)) if test_n else "test/images",
         "names": dict(enumerate(CLASSES))}
    out = DS / f"data_{tag}.yaml"
    out.write_text(yaml.safe_dump(y, sort_keys=False), encoding="utf-8")
    return out


# ------------------------------------------------------------------ training
def _train(name: str, init: str, data: Path, stage: dict, cfg: dict) -> Path:
    from ultralytics import YOLO

    run = RUNS / name
    best, last = run / "weights" / "best.pt", run / "weights" / "last.pt"
    if state().get(f"train:{name}") and best.exists():
        log.info(f"[{name}] already trained -> {best}")
        return best

    args = {**cfg["train_common"], **cfg["augment"], **{k: v for k, v in stage.items() if k != "model"}}
    args.update(data=str(data), project=str(RUNS), name=name, exist_ok=True, device=pick_device())
    if args["device"] == "cpu" and args.get("batch", 1) < 1:
        args["batch"] = 8  # fractional (memory-based) batch only works on GPU
    for k in ("random_subset", "hard_repeat", "val_subset", "test_subset", "fraction"):
        args.pop(k, None)

    if last.exists() and _resumable(last):
        log.info(f"[{name}] resuming interrupted training from {last}")
        YOLO(str(last)).train(resume=True)
    elif last.exists() and best.exists():
        log.info(f"[{name}] previous run already finished -> {best}")
    else:
        log.info(f"[{name}] training from {init} with {json.dumps({k: args[k] for k in ('imgsz', 'epochs', 'batch', 'lr0')})}")
        YOLO(init).train(**args)

    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("results.csv", "results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "args.yaml"):
        if (run / f).exists():
            shutil.copy2(run / f, out / f)
    shutil.copy2(best, out / "best.pt")
    mark(f"train:{name}")
    return best


def _resumable(ckpt: Path) -> bool:
    """Interrupted runs keep optimizer state and a non-negative epoch; finished runs are stripped."""
    import torch

    try:
        c = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        return c.get("optimizer") is not None and c.get("epoch", -1) >= 0
    except Exception:
        return False


def _stage_data(tag, cfg, stage, data):
    if stage.get("random_subset") or stage.get("val_subset"):
        return subset_data(tag, cfg, train_n=stage.get("random_subset"), val_n=stage.get("val_subset"))
    return data


def stage1(cfg, data):
    s = cfg["p"]["s1"]
    return _train("s1_base640", s["model"], _stage_data("s1", cfg, s, data), s, cfg)


def stage2(cfg, data, init):
    s = cfg["p"]["s2"]
    return _train("s2_hires", str(init), _stage_data("s2", cfg, s, data), s, cfg)


def stage3(cfg, data_s3, init):
    return _train("s3_hardneg", str(init), data_s3, cfg["p"]["s3"], cfg)


# ------------------------------------------------------------------ matching helpers
def _xywhn_to_xyxy(rows, w, h):
    return np.array([[(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h] for _, x, y, bw, bh in rows]).reshape(-1, 4)


def _iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    aa = np.prod(a[:, 2:] - a[:, :2], axis=1)
    bb = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def _size_bucket(area_frac: float) -> str:
    # COCO-style buckets scaled to image area (same as the Seraphim card): <16px, <32px, <96px at 640x640
    if area_frac < 0.000625:
        return "tiny"
    if area_frac < 0.0025:
        return "small"
    if area_frac < 0.0225:
        return "medium"
    return "large"


def free_gpu():
    """Release cached GPU memory left over from a previous training stage in this process."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _predict_iter(model, paths, imgsz, conf, batch):
    dev = pick_device()
    free_gpu()
    step = max(1, int(batch))  # Ultralytics runs a whole list as ONE batch, so hand it `batch` images at a time
    for i in range(0, len(paths), step):
        chunk = [str(p) for p in paths[i : i + step]]
        for p, r in zip(chunk, model.predict(chunk, imgsz=imgsz, conf=conf, batch=batch, device=dev,
                                                    quantize=16 if dev != "cpu" else None, verbose=False, stream=True)):
            yield Path(p), r


def _analyse(path: Path, r, iou_thr: float):
    """Return per-image drone matching info."""
    h, w = r.orig_shape
    gt = read_labels(label_path_for(path))
    gt_drone = _xywhn_to_xyxy([g for g in gt if g[0] == 0], w, h)
    gt_other = _xywhn_to_xyxy([g for g in gt if g[0] != 0], w, h)
    boxes = r.boxes
    cls = boxes.cls.cpu().numpy().astype(int) if len(boxes) else np.zeros(0, int)
    xyxy = boxes.xyxy.cpu().numpy() if len(boxes) else np.zeros((0, 4))
    pd = xyxy[cls == 0]
    m = _iou(gt_drone, pd)
    gt_hit = (m >= iou_thr).any(1) if m.size else np.zeros(len(gt_drone), bool)
    pred_hit = (m >= iou_thr).any(0) if m.size else np.zeros(len(pd), bool)
    fp = pd[~pred_hit]
    fp_on_lookalike = int((_iou(fp, gt_other) >= iou_thr).any(1).sum()) if len(fp) and len(gt_other) else 0
    areas = [((b[2] - b[0]) * (b[3] - b[1])) / (w * h) for b in gt_drone]
    return dict(gt_drone=len(gt_drone), gt_hit=gt_hit, areas=areas, fp=len(fp), fp_lookalike=fp_on_lookalike,
                has_other=len(gt_other) > 0, n_pred=len(pd))


# ------------------------------------------------------------------ hard-example mining
def mine_hard(cfg, weights: Path) -> Path:
    from ultralytics import YOLO

    p, s3 = cfg["p"]["mine"], cfg["p"]["s3"]
    rng = random.Random(cfg["data"]["seed"])
    train_imgs = sorted((DS / "train" / "images").iterdir())
    pool = rng.sample(train_imgs, min(p["max_images"], len(train_imgs)))
    model = YOLO(str(weights))
    hard = []
    log.info(f"[mine] scanning {len(pool):,} training images for misses and false alarms")
    for n, (path, r) in enumerate(_predict_iter(model, pool, p["imgsz"], p["conf"], p["batch"]), 1):
        a = _analyse(path, r, cfg["eval"]["iou_match"])
        if a["fp"] > 0 or (a["gt_drone"] and not a["gt_hit"].all()):
            hard.append(path)
        if n % 5000 == 0:
            log.info(f"  [mine] {n:,} scanned, {len(hard):,} hard so far")
    log.info(f"[mine] {len(hard):,} hard images ({len(hard) / max(len(pool), 1):.1%})")

    hard_dir = DS / "hard"
    shutil.rmtree(hard_dir, ignore_errors=True)
    rep_paths = []
    for k in range(s3["hard_repeat"]):
        for path in hard:
            dst = hard_dir / "images" / f"r{k}_{path.name}"
            link_or_copy(path, dst)
            lab_dst = hard_dir / "labels" / f"r{k}_{path.stem}.txt"
            lab_dst.parent.mkdir(parents=True, exist_ok=True)
            src_lab = label_path_for(path)
            lab_dst.write_text(src_lab.read_text(encoding="utf-8") if src_lab.exists() else "", encoding="utf-8")
            rep_paths.append(dst)

    base = rng.sample(train_imgs, min(s3["random_subset"], len(train_imgs)))
    lst = DS / "s3_train.txt"
    lst.write_text("\n".join(str(x.resolve()) for x in base + rep_paths) + "\n", encoding="utf-8")
    y = subset_data("s3", cfg, val_n=s3.get("val_subset"), train_list=str(lst))
    (RESULTS / "hard_examples.json").write_text(json.dumps({"scanned": len(pool), "hard": len(hard),
                                                            "s3_train_images": len(base) + len(rep_paths)}, indent=2))
    mark("mine")
    return y


# ------------------------------------------------------------------ evaluation
def evaluate(cfg, models: dict[str, tuple[Path, int]], data: Path) -> dict:
    """models: name -> (weights, imgsz). Reports mAP (Ultralytics val) + drone recall by size + false alarms."""
    from ultralytics import YOLO

    e, pe = cfg["eval"], cfg["p"]["eval"]
    rng = random.Random(0)
    if pe.get("test_subset"):
        data = subset_data("eval", cfg, test_n=pe["test_subset"])
        test_imgs = _pick("test", pe["test_subset"], cfg["data"]["seed"])
    else:
        test_imgs = sorted((DS / "test" / "images").iterdir())
    test_imgs = rng.sample(test_imgs, min(pe["max_images"], len(test_imgs)))
    report = {}
    for name, (w, imgsz) in models.items():
        if not Path(w).exists():
            continue
        log.info(f"[eval] {name} @ {imgsz}px on {len(test_imgs):,} test images")
        free_gpu()
        model = YOLO(str(w))
        res = {"imgsz": imgsz}
        try:
            m = model.val(data=str(data), split="test", imgsz=imgsz, batch=pe["batch"], device=pick_device(),
                          plots=False, verbose=False, project=str(RUNS / "eval"), name=name, exist_ok=True)
            names = model.names
            di = [k for k, v in names.items() if v.lower().startswith("drone")]
            di = di[0] if di else 0
            idx = list(m.box.ap_class_index)
            res.update(mAP50_all=float(m.box.map50), mAP50_95_all=float(m.box.map),
                       drone_AP50=float(m.box.ap50[idx.index(di)]) if di in idx else None,
                       drone_AP50_95=float(m.box.ap[idx.index(di)]) if di in idx else None)
        except Exception as ex:
            log.warning(f"[eval] val() failed for {name}: {ex}")
        del model
        free_gpu()
        model = YOLO(str(w))

        tot = {"tiny": [0, 0], "small": [0, 0], "medium": [0, 0], "large": [0, 0]}
        fp_imgs_nodrone = n_nodrone = fp_total = fp_look = n_look = 0
        tp = gt_all = 0
        for path, r in _predict_iter(model, test_imgs, imgsz, e["conf"], pe["batch"]):
            a = _analyse(path, r, e["iou_match"])
            for area, hit in zip(a["areas"], a["gt_hit"]):
                b = _size_bucket(area)
                tot[b][0] += int(hit)
                tot[b][1] += 1
            tp += int(np.sum(a["gt_hit"]))
            gt_all += a["gt_drone"]
            fp_total += a["fp"]
            if a["gt_drone"] == 0:
                n_nodrone += 1
                fp_imgs_nodrone += int(a["n_pred"] > 0)
            if a["has_other"]:
                n_look += 1
                fp_look += a["fp_lookalike"]
        prec = tp / max(tp + fp_total, 1)
        rec = tp / max(gt_all, 1)
        res.update(
            conf=e["conf"], drone_recall=rec, drone_precision=prec, drone_F1=2 * prec * rec / max(prec + rec, 1e-9),
            recall_by_size={k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in tot.items()},
            false_alarm_rate_no_drone_images=fp_imgs_nodrone / max(n_nodrone, 1), no_drone_images=n_nodrone,
            lookalike_called_drone=fp_look, lookalike_images=n_look,
        )
        report[name] = res
        log.info(f"[eval] {name}: " + json.dumps({k: v for k, v in res.items() if k != 'recall_by_size'}, default=str))
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _summary_md(report)
    mark("eval")
    return report


def _fmt(v):
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def _summary_md(rep: dict) -> None:
    lines = ["# Drone YOLO results (held-out test set)", "",
             "| model | imgsz | drone AP50 | drone AP50-95 | recall@conf | precision@conf | F1 | tiny rec | small rec | medium rec | false alarm (no-drone imgs) | look-alikes called drone |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in rep.items():
        rb = r.get("recall_by_size", {})
        lines.append("| " + " | ".join([n, str(r.get("imgsz")), _fmt(r.get("drone_AP50")), _fmt(r.get("drone_AP50_95")),
                                         _fmt(r.get("drone_recall")), _fmt(r.get("drone_precision")), _fmt(r.get("drone_F1")),
                                         _fmt(rb.get("tiny", (None,))[0]), _fmt(rb.get("small", (None,))[0]), _fmt(rb.get("medium", (None,))[0]),
                                         _fmt(r.get("false_alarm_rate_no_drone_images")),
                                         f"{r.get('lookalike_called_drone')}/{r.get('lookalike_images')}"]) + " |")
    lines += ["", "Size buckets are by box area share: tiny < 16x16 px, small < 32x32, medium < 96x96 at 640x640.",
              "Recall/precision use the operating confidence from config.yaml and IoU >= 0.3."]
    (RESULTS / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ export
def finalize(cfg, report: dict, candidates: dict[str, tuple[Path, int]]) -> Path:
    from ultralytics import YOLO

    own = {k: v for k, v in report.items() if k != "baseline_illimax" and k in candidates}
    if not own:
        raise SystemExit("No trained model to export.")
    best_name = max(own, key=lambda k: (own[k].get("drone_F1") or 0, own[k].get("drone_AP50") or 0))
    w, imgsz = candidates[best_name]
    out = RESULTS / "final"
    out.mkdir(parents=True, exist_ok=True)
    final_pt = out / "drone_yolo26s.pt"
    shutil.copy2(w, final_pt)
    try:
        onnx = YOLO(str(final_pt)).export(format="onnx", imgsz=imgsz, simplify=True)
        shutil.move(str(onnx), out / "drone_yolo26s.onnx") if Path(onnx).parent != out else None
    except Exception as ex:
        log.warning(f"ONNX export failed (the .pt is still fine): {ex}")
    (out / "MODEL_CARD.md").write_text(
        f"# drone_yolo26s\n\nChosen stage: **{best_name}** (best drone F1 on the held-out test set).\n\n"
        f"- Input size: {imgsz}\n- Classes: {dict(enumerate(CLASSES))} (use `classes=[0]` for drones only)\n"
        f"- Operating confidence used in evaluation: {cfg['eval']['conf']}\n\n"
        "```python\nfrom ultralytics import YOLO\nm = YOLO('drone_yolo26s.pt')\n"
        f"m.track('video.mp4', imgsz={imgsz}, conf=0.25, classes=[0], tracker='configs/drone_bytetrack.yaml')\n```\n\n"
        "Metrics: see ../SUMMARY.md. Data: Seraphim Drone Detection Dataset (CC BY 4.0), "
        "Master-Reservoir (DetFly + AOD4, CC BY 4.0). Baseline/initialisation: Ultralytics YOLO26 (AGPL-3.0).\n",
        encoding="utf-8")
    mark("final", best_name)
    log.info(f"Final model: {best_name} -> {final_pt}")
    return final_pt
