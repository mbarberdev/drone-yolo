# drone-yolo

A YOLO26s object detector for a drone security camera. It finds small quadcopters (under 250 g) flying across the frame at 1 to 5 m/s and keeps birds, airplanes and helicopters from being reported as drones.

**Author:** Max ([mbarberdev](https://github.com/mbarberdev))

## Summary

| | |
|---|---|
| Model | YOLO26s, 9.95M parameters, fine-tuned from COCO weights |
| Classes | `0 drone`, `1 bird`, `2 airplane`, `3 helicopter` (only drone is reported at run time) |
| Final weights | `results/final/drone_yolo26s.pt` (20 MB) and `results/final/drone_yolo26s.onnx` (38 MB) |
| Input size | 640 x 640 |
| Training data | 181,606 training images, 18,510 validation images, 15,141 test images |
| Training | Two stages on an RTX 4070: 12 epochs at 640 px (7.2 h), then 8 epochs at 1280 px (2.0 h) |

### Results (4,000 held-out test images, confidence 0.25)

| Model | Recall | Precision | Drone AP50 | Drone AP50-95 | False alarms on no-drone images |
|---|---|---|---|---|---|
| **Stage 1, 640 px (final)** | **95.3%** | **99.0%** | **0.966** | **0.686** | **1.7%** |
| Stage 2, 1280 px | 95.8% | 97.1% | 0.965 | 0.657 | 6.8% |

Stage 1 is the final model because it raises the fewest false alarms. Stage 2 (`results/s2_hires/best.pt`) finds more tiny, distant drones (94.3% against 90.7%) and is kept for setups where range matters more than an occasional false alert. Full numbers are in `results/SUMMARY.md` and `results/metrics.json`.

### Repository layout

```
config.yaml                    training profiles and hyperparameters
configs/drone_bytetrack.yaml   tracker settings for small, fast drones
scripts/pipeline.py            download, build dataset, train, evaluate, export
scripts/track_video.py         detection and tracking on a video or webcam
results/                       trained weights, metrics and training charts
```

## Using the model on macOS or Linux

### 1. Install

```bash
git clone https://github.com/mbarberdev/drone-yolo
cd drone-yolo
python3 -m venv .venv
source .venv/bin/activate
```

Install PyTorch for your machine:

```bash
# macOS (Apple Silicon uses its GPU automatically) or Linux with an NVIDIA GPU
pip install torch torchvision

# Linux without a GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then the rest:

```bash
pip install -r requirements.txt
```

Check which device will be used (prints `cuda`, `mps` or `cpu`):

```bash
python -c "import torch; print('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')"
```

### 2. Track drones in a video or a webcam

```bash
# video file: saves an annotated copy to results/tracked.mp4 and prints each track's speed in pixels per second
python scripts/track_video.py --source path/to/video.mp4 --imgsz 640

# webcam with a live window (press q to quit)
python scripts/track_video.py --source 0 --imgsz 640 --show
```

On macOS the first webcam run asks for camera permission for your terminal app. Allow it in System Settings, Privacy and Security, Camera, then run the command again.

To try the longer-range stage 2 model, add `--weights results/s2_hires/best.pt --imgsz 1280`.

### 3. Run detection on images

```bash
yolo predict model=results/final/drone_yolo26s.pt source=path/to/images imgsz=640 conf=0.25 classes=0 save=True
```

Annotated images are saved under `runs/detect/predict`.

### 4. Use it from Python

```python
from ultralytics import YOLO

model = YOLO("results/final/drone_yolo26s.pt")

# single image
for box in model("frame.jpg", imgsz=640, conf=0.25, classes=[0])[0].boxes:
    print(box.xyxy.tolist(), float(box.conf))

# video stream with tracking
for r in model.track("video.mp4", imgsz=640, conf=0.25, classes=[0], stream=True,
                     tracker="configs/drone_bytetrack.yaml"):
    if r.boxes.id is not None:
        print(r.boxes.id.tolist(), r.boxes.xywh.tolist())
```

`conf` is the confidence threshold. Raise it for fewer false alarms, lower it to catch fainter drones.

### 5. Without PyTorch (ONNX)

`results/final/drone_yolo26s.onnx` runs with ONNX Runtime on any platform:

```bash
yolo predict model=results/final/drone_yolo26s.onnx source=path/to/video.mp4 imgsz=640 classes=0
```

For a native macOS or iOS app, export to Core ML:

```bash
pip install coremltools
yolo export model=results/final/drone_yolo26s.pt format=coreml imgsz=640
```

## Resuming training on macOS

The Windows `.bat` files do not apply on a Mac. Run the Python scripts directly from the activated environment.

### 1. Get the data back

The datasets are not stored in this repo. This downloads about 50 GB and rebuilds the training set, so leave about 100 GB free:

```bash
python scripts/pipeline.py --profile fast8h --only download build
```

Data goes to `~/drone-yolo-data`. To use another drive, set it first, for example `export DRONE_DATA=/Volumes/External/drone-yolo-data`.

### 2. Set batch sizes for the Mac

Automatic batch sizing only works on NVIDIA GPUs, so on a Mac replace each `batch: 0.70` in `config.yaml` with a whole number. Start with `batch: 8` for the 640 px stages and `batch: 2` for the 1280 px stages, and raise them if memory allows. Apple Silicon trains much slower than the RTX 4070 used here, so expect several times the epoch times listed above.

### 3. Pick up where training stopped

The next planned step is stage 3: find the images the model gets wrong, then retrain on them. To run it from the saved weights:

```bash
mkdir -p ~/drone-yolo-data/runs/s1_base640/weights ~/drone-yolo-data/runs/s2_hires/weights
cp results/s1_base640/best.pt ~/drone-yolo-data/runs/s1_base640/weights/best.pt
cp results/s2_hires/best.pt ~/drone-yolo-data/runs/s2_hires/weights/best.pt

caffeinate -i python scripts/pipeline.py --profile fast8h --only mine s3 eval
```

`caffeinate -i` keeps the Mac awake while it runs. When it finishes, `results/SUMMARY.md` compares all stages and the best one is copied to `results/final/`. If a run is interrupted, run the same command again and it resumes from the last finished epoch.

### 4. Or fine-tune the final model on new data

To keep training the final model directly, for example after adding labeled frames from your own camera to `~/drone-yolo-data/dataset/train/images` and `.../labels`:

```bash
yolo detect train model=results/final/drone_yolo26s.pt data=$HOME/drone-yolo-data/dataset/data.yaml \
  imgsz=640 epochs=10 batch=8 lr0=0.002 device=mps project=$HOME/drone-yolo-data/runs name=finetune
```

On Linux with an NVIDIA GPU use `device=0`. New weights are saved to `~/drone-yolo-data/runs/finetune/weights/best.pt`.
