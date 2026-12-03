# drone-yolo: a YOLO26 small-drone detector and tracker

Detects and tracks small quadcopters (under 250 g) crossing a fixed security camera at about 1–5 m/s, and keeps birds, airplanes and helicopters from being reported as drones.

## Quick start (Windows, NVIDIA GPU)

1. Unzip this folder somewhere outside OneDrive, e.g. `C:\Users\<you>\drone-yolo`.
2. Double-click **`run_all.bat`**. To get a sanity check in a few hours first, open a terminal in the folder and run `run_all.bat --profile quick`.
3. Leave it running. It keeps the PC awake and logs to `logs\pipeline.log`. If it stops for any reason (reboot, closed window, error), run it again: finished steps are skipped and training resumes from the last epoch.

When it finishes, `results\SUMMARY.md` has the scores and `results\final\` has the model.

**Disk:** datasets go to `%USERPROFILE%\drone-yolo-data`, about 90 GB at peak. To use another drive, run `set DRONE_DATA=D:\drone-yolo-data` before `run_all.bat`.

## What the pipeline does

| Step | What | Why |
|---|---|---|
| download | Seraphim Drone Detection Dataset (83k drone images) and Master-Reservoir (40k drone/bird/helicopter/airplane images, DetFly + AOD4), from Hugging Face | Broad drone variety, plus labelled look-alikes |
| build | Merges both into 4 classes (`0 drone, 1 bird, 2 airplane, 3 helicopter`). Splits are group-aware so frames of one video don't leak between train and test. Adds motion-blurred copies of 12% of drone images. | Look-alike classes teach "bird ≠ drone". Blur mimics a 1–5 m/s drone smearing during the exposure. |
| s1 | Fine-tune COCO-pretrained **YOLO26s** at 640 px | Basic training: learn what drones look like |
| s2 | Continue at **1280 px** | Small-object pass. A 250 g drone is only a few pixels wide at 50 m+. |
| mine | Run s2 over the training set and collect every missed drone and false alarm | Find what the model still gets wrong |
| s3 | Fine-tune on those hard images (×3) mixed with a random sample | Iterative training aimed at its specific weaknesses |
| eval | Compare against the pretrained `illimax/yolo26n-drone` baseline on the held-out test set: drone AP, recall by drone size (tiny, small, medium), false-alarm rate, look-alikes called drone | Pick the best stage on evidence |
| export | Copy the best model to `results/final/drone_yolo26s.pt`, plus `.onnx` | Ready for the camera app |

Profiles and every hyperparameter are in `config.yaml`.

## Using the model

```bash
# track drones in a video (or --source 0 for a webcam), prints each track's on-screen speed
.venv\Scripts\python.exe scripts\track_video.py --source clip.mp4 --show
```

`configs/drone_bytetrack.yaml` tunes ByteTrack for this case. It keeps faint or blurred detections attached to an existing track, survives about 2 s of misses, and requires a confident detection to start a new drone track.

## Running individual steps

```bash
.venv\Scripts\python.exe scripts\pipeline.py --only eval          # re-evaluate
.venv\Scripts\python.exe scripts\pipeline.py --only mine s3 eval  # another hard-example round
```

To run a fresh hard-example round, delete the `mine`, `train:s3_hardneg` and `final` entries from `drone-yolo-data\state.json` and the `runs\s3_hardneg` folder, then run the second command above.

## Moving to the Mac later

Push this folder to GitHub (`.gitignore` already excludes the venv, logs and datasets). The trained weights in `results/` are small enough to commit. On the Mac:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision && pip install -r requirements.txt
python scripts/pipeline.py --profile quick   # uses Apple's MPS GPU automatically
pip install coremltools && yolo export model=results/final/drone_yolo26s.pt format=coreml imgsz=1280   # CoreML for macOS/iOS apps
```

Re-downloading the datasets on the Mac takes about 50 GB. To iterate on your own footage, add labelled images to `drone-yolo-data/dataset/train/images` and `.../labels`, then do a fresh hard-example round as described above.

## Licences and credits

- Seraphim Drone Detection Dataset: Ł. Grzybowski / Seraphim Defence Systems, CC BY 4.0
- Master-Reservoir (DetFly + AOD4): CC BY 4.0
- Ultralytics YOLO26 and the `illimax/yolo26n-drone` baseline: AGPL-3.0. Models trained with Ultralytics inherit AGPL unless you hold an Ultralytics Enterprise licence. Keep the repo open-source or check the terms before commercial use.
