"""Create a tiny fake RAW layout mimicking Seraphim + Master-Reservoir, for smoke tests."""
import json, os, random, sys
from pathlib import Path
import cv2, numpy as np
D = Path(os.environ["DRONE_DATA"]); R = D / "raw"; rng = random.Random(0)
def img(path, objs):
    h, w = rng.choice([(480, 640), (720, 1280)])
    im = np.full((h, w, 3), (235, 206, 135), np.uint8)
    im = (im + np.random.randint(-15, 15, im.shape)).clip(0, 255).astype(np.uint8)
    rows = []
    for c in objs:
        bw, bh = rng.uniform(0.02, 0.12), rng.uniform(0.02, 0.08); x, y = rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
        col = [(30, 30, 30), (60, 90, 120), (200, 200, 210), (40, 120, 40)][c]
        p1 = (int((x - bw / 2) * w), int((y - bh / 2) * h)); p2 = (int((x + bw / 2) * w), int((y + bh / 2) * h))
        (cv2.rectangle if c in (0, 3) else cv2.ellipse)(im, *( (p1, p2, col, -1) if c in (0,3) else (((p1[0]+p2[0])//2,(p1[1]+p2[1])//2), ((p2[0]-p1[0])//2,(p2[1]-p1[1])//2), 0, 0, 360, col, -1)))
        rows.append((c, x, y, bw, bh))
    path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), im); return rows
def lab(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text("".join(f"{c} {x} {y} {w} {h}\n" for c, x, y, w, h in rows))
for split, n in (("train", 60), ("test", 15)):
    for b in ("batch_001", "batch_002"):
        for i in range(n // 2):
            stem = f"img{i:05d}_jpg.rf.{rng.getrandbits(32):08x}"
            rows = img(R/"seraphim"/split/"images"/b/f"{stem}.jpg", [0]*rng.randint(1,2))
            lab(R/"seraphim"/split/"labels"/b/f"{stem}.txt", rows)   # seraphim source class 0
for i in range(80):
    # master ids: 0 Drone 1 Bird 2 Helicopter 3 Airplane ; draw uses unified ids
    src = rng.choice([[0],[1],[2],[3],[0,1],[]])
    uni = [{0:0,1:1,2:3,3:2}[c] for c in src]
    rows = img(R/"master"/"Master_dataset"/"Master_dataset"/"images"/f"V_DRONE_{i:04d}.jpg", uni)
    lab(R/"master"/"Master_dataset"/"Master_dataset"/"labels"/f"V_DRONE_{i:04d}.txt", [(s,)+r[1:] for s, r in zip(src, rows)])
(D/"state.json").write_text(json.dumps({"download": True}))
print("fake raw ready")
