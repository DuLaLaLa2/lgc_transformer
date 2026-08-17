from pathlib import Path

from torch.utils.data import DataLoader

from src.data.rna_dataset import RNABindingDataset, pad_collate_fn
'''
ids: ['5bz1_A', '3kfu_E']
x: torch.Size([2, 468, 2560])
coords: torch.Size([2, 468, 3])
coord_mask: torch.Size([2, 468])
y: torch.Size([2, 468])
mask: torch.Size([2, 468])
lengths: tensor([371, 468])
positive labels: 44.0
'''

PROJECT_DIR = Path("/root/autodl-tmp/myproject_3D-SRPE")
TRAIN_DIR = PROJECT_DIR / "features" / "merged" / "RNA-495_Train"

dataset = RNABindingDataset(TRAIN_DIR)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    num_workers=2,
    collate_fn=pad_collate_fn,
)

batch = next(iter(loader))

print("ids:", batch["ids"])
print("x:", batch["x"].shape)
print("coords:", batch["coords"].shape)
print("coord_mask:", batch["coord_mask"].shape)
print("y:", batch["y"].shape)
print("mask:", batch["mask"].shape)
print("lengths:", batch["lengths"])
print("positive labels:", batch["y"][batch["mask"]].sum().item())