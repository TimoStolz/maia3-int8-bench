"""Maia-3-Checkpoint (.pt) → <key>.weights für den Prototyp.

python export_weights.py <checkpoint.pt> <heads> <out.weights>
Format: u64 Headerlänge (little endian), JSON {"heads", "tensors": {Name: [Offset, Form]}}, dann f32.
Das Ergebnis muss bitgleich mit dem lokal erzeugten sein (Prüfsummen in models.txt).
"""

import json
import sys

import numpy as np
import torch

path, heads, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
state = torch.load(path, map_location="cpu", weights_only=True)
if isinstance(state, dict) and "model_state_dict" in state:
    state = state["model_state_dict"]

header, blobs, offset = {"heads": heads, "tensors": {}}, [], 0
for name, value in state.items():
    arr = np.ascontiguousarray(value.detach().to(torch.float32).numpy(), dtype=np.float32)
    header["tensors"][name] = [offset, list(arr.shape)]
    blobs.append(arr.tobytes())
    offset += arr.size
raw = json.dumps(header).encode()
with open(out, "wb") as f:
    f.write(len(raw).to_bytes(8, "little"))
    f.write(raw)
    for blob in blobs:
        f.write(blob)
