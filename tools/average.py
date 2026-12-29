"""Average the weights of policies that share an ancestor (same network size) into one policy.

    PYTHONPATH=python python tools/average.py runs/s31-A/policy.pt runs/e29-A/policy.pt runs/e30/policy.pt
"""
import os
import sys

import torch

dst, files = sys.argv[1], sys.argv[2:]
sds = [torch.load(f, map_location="cpu") for f in files]
out = {k: sum(sd[k].float() for sd in sds) / len(sds) for k in sds[0]}
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
torch.save(out, dst)
print(f"{dst}: average of {', '.join(files)}")
