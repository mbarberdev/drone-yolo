"""Track drones in a video file or webcam and report each track's on-screen speed.

python scripts/track_video.py --source clip.mp4                 (results/final model)
python scripts/track_video.py --source 0 --show                 (webcam)
python scripts/track_video.py --source clip.mp4 --min-frames 8  (only report tracks that last 8+ frames)

On-screen speed is in pixels/second. To convert to m/s you need the distance to the drone:
  m/s ~= px/s * distance_m * 2 * tan(HFOV/2) / image_width_px
"""
import argparse
import math
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--weights", default=str(ROOT / "results" / "final" / "drone_yolo26s.pt"))
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--min-frames", type=int, default=5, help="ignore tracks shorter than this (filters flicker)")
ap.add_argument("--show", action="store_true")
ap.add_argument("--save", default=str(ROOT / "results" / "tracked.mp4"))
a = ap.parse_args()

src = int(a.source) if a.source.isdigit() else a.source
cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
cap.release()

model = YOLO(a.weights)
tracks = defaultdict(list)  # id -> [(frame, cx, cy)]
writer = None
for f, r in enumerate(model.track(src, imgsz=a.imgsz, conf=a.conf, classes=[0], stream=True, persist=True,
                                  tracker=str(ROOT / "configs" / "drone_bytetrack.yaml"), verbose=False)):
    frame = r.plot()
    if r.boxes.id is not None:
        for tid, (cx, cy, _, _) in zip(r.boxes.id.int().tolist(), r.boxes.xywh.tolist()):
            tracks[tid].append((f, cx, cy))
    if a.save:
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
    if a.show:
        cv2.imshow("drones", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
if writer:
    writer.release()

print(f"\n{'track':>5} {'frames':>6} {'seconds':>7} {'px/s':>8}")
for tid, pts in sorted(tracks.items()):
    if len(pts) < a.min_frames:
        continue
    (f0, x0, y0), (f1, x1, y1) = pts[0], pts[-1]
    dt = max((f1 - f0) / fps, 1e-6)
    print(f"{tid:>5} {len(pts):>6} {dt:>7.1f} {math.hypot(x1 - x0, y1 - y0) / dt:>8.1f}")
print(f"\nSaved annotated video: {a.save}" if a.save else "")
