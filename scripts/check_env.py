"""Print what the training will run on. Exit code 2 if no GPU on Windows (so setup can warn)."""
import os
import shutil
import sys

import torch

from common import DATA

print(f"python      {sys.version.split()[0]}")
print(f"torch       {torch.__version__}  (CUDA build {torch.version.cuda})")
try:
    import ultralytics

    print(f"ultralytics {ultralytics.__version__}")
except Exception as e:
    print(f"ultralytics NOT importable: {e}")
print(f"data dir    {DATA}  ({shutil.disk_usage(DATA).free / 1e9:.0f} GB free)")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU         {p.name}  {p.total_memory / 1e9:.1f} GB VRAM  (compute {p.major}.{p.minor})")
    x = torch.randn(512, 512, device="cuda")
    print(f"GPU test    OK ({float((x @ x).sum()):.1f})")
    sys.exit(0)
if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("GPU         Apple MPS available")
    sys.exit(0)
print("GPU         NONE DETECTED - training would run on CPU (very slow).")
sys.exit(2 if os.name == "nt" else 0)
