# drone_yolo26s

Chosen stage: **s1_base640** (best drone F1 on the held-out test set).

- Input size: 640
- Classes: {0: 'drone', 1: 'bird', 2: 'airplane', 3: 'helicopter'} (use `classes=[0]` for drones only)
- Operating confidence used in evaluation: 0.25

```python
from ultralytics import YOLO
m = YOLO('drone_yolo26s.pt')
m.track('video.mp4', imgsz=640, conf=0.25, classes=[0], tracker='configs/drone_bytetrack.yaml')
```

Metrics: see ../SUMMARY.md. Data: Seraphim Drone Detection Dataset (CC BY 4.0), Master-Reservoir (DetFly + AOD4, CC BY 4.0). Baseline/initialisation: Ultralytics YOLO26 (AGPL-3.0).
