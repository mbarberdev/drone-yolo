# Drone YOLO results (held-out test set)

| model | imgsz | drone AP50 | drone AP50-95 | recall@conf | precision@conf | F1 | tiny rec | small rec | medium rec | false alarm (no-drone imgs) | look-alikes called drone |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_illimax | 1280 | 0.952 | 0.671 | 0.922 | 0.980 | 0.950 | 0.913 | 0.899 | 0.893 | 0.017 | 0/220 |
| s1_base640 | 640 | 0.966 | 0.686 | 0.953 | 0.990 | 0.971 | 0.907 | 0.935 | 0.952 | 0.017 | 3/220 |
| s2_hires | 1280 | 0.965 | 0.657 | 0.958 | 0.971 | 0.965 | 0.943 | 0.945 | 0.962 | 0.068 | 14/220 |

Size buckets are by box area share: tiny < 16x16 px, small < 32x32, medium < 96x96 at 640x640.
Recall/precision use the operating confidence from config.yaml and IoU >= 0.3.
