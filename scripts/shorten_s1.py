"""Lower the total epoch count of an interrupted stage-1 run so `resume` finishes sooner.

python scripts/shorten_s1.py 12      (stage 1 ends after epoch 12)
Ultralytics reads resume settings from the checkpoint's train_args, so that is what gets edited.
A backup (last_backup.pt) is kept next to the original.
"""
import shutil
import sys

import torch

from common import RUNS

target = int(sys.argv[1]) if len(sys.argv) > 1 else 12
last = RUNS / "s1_base640" / "weights" / "last.pt"
if not last.exists():
    sys.exit(f"No checkpoint at {last}; nothing to shorten.")

ck = torch.load(str(last), map_location="cpu", weights_only=False)
done_epochs = ck.get("epoch", -1) + 1  # epochs fully completed
if ck.get("optimizer") is None or ck.get("epoch", -1) < 0:
    sys.exit("Stage 1 already finished; nothing to shorten.")
old = ck["train_args"]["epochs"]
if done_epochs >= target:
    target = done_epochs + 1  # resume needs at least one epoch left
    print(f"Already {done_epochs} epochs done; setting total to {target} so it finishes with one last epoch.")
backup = last.with_name("last_backup.pt")
if not backup.exists():
    shutil.copy2(last, backup)
ck["train_args"]["epochs"] = target
ck["train_args"]["close_mosaic"] = min(2, target - done_epochs)  # final epochs without mosaic, as usual
torch.save(ck, str(last))
print(f"Stage 1: {done_epochs} epochs done, total changed {old} -> {target}. Resume will run {target - done_epochs} more.")
