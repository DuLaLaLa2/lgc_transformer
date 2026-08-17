import torch
from pathlib import Path

path = Path(
    "/root/autodl-tmp/myproject_3D-SRPE/features/merged/RNA-495_Train/0001_3pla_L.pt"
)

data = torch.load(path, map_location="cpu")

print("keys:", data.keys())
print("id:", data["id"])
print("sequence length:", len(data["sequence"]))
print("label:", data["label"].shape)
print("esm2_embedding:", data["esm2_embedding"].shape)
print("ca_coords:", data["ca_coords"].shape)
print("coord_mask:", data["coord_mask"].shape)

L = len(data["sequence"])

assert data["label"].shape == (L,)
assert data["esm2_embedding"].shape == (L, 2560)
assert data["ca_coords"].shape == (L, 3)
assert data["coord_mask"].shape == (L,)

print("Merged file is valid.")