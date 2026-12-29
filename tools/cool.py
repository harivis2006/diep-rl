"""Write a copy of a policy that acts at a lower temperature: its action heads are divided by it, nothing else changes.

    PYTHONPATH=python python tools/cool.py runs/d26/policy.pt runs/d26c/policy.pt 0.5
"""
import os
import sys

import torch

src, dst, temp = sys.argv[1], sys.argv[2], float(sys.argv[3])
sd = torch.load(src, map_location="cpu")
sd = {k: v / temp if k.startswith("heads.") else v for k, v in sd.items()}
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
torch.save(sd, dst)
print(f"{dst}: {src} at temperature {temp}")
