"""Direct VS Code entry point: click Run Python File or press F5.

Change only RUN_CONFIG below to select an experiment.  No terminal command or
manual command-line arguments are required.
"""

from pathlib import Path

from train import main as train_main


# ========================= Editable experiment settings =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_CONFIG = {
    # Set these three feature directories yourself.  Each directory must contain
    # the merged residue-level .pt files used by the existing project.
    "train_dir": PROJECT_ROOT / "features" / "merged" / "RNA_Train",
    "val_dir": PROJECT_ROOT / "features" / "merged" / "RNA_Valid",
    "test_dir": PROJECT_ROOT / "features" / "merged" / "RNA_Test",
    # "soft_specialized" = M1/M2; "mixed" = B4; "no_sequence" = E2.
    "mode": "soft_specialized",
    # E1: True removes local-frame direction and orientation features.
    "distance_only": False,
    # M1/E3: True removes the residue-level local/global fusion gate.
    "no_residue_gate": False,
    "seed": 42,
    "epochs": 80,
    "patience": 10,
    # Conservative default for variable-length proteins and shared GPUs.
    "batch_size": 1,
    "accum_steps": 8,
    "hidden_dim": 512,
    "layers": 4,
    "heads": 8,
    "ffn_dim": 2048,
    "geo_hidden": 64,
    "pair_chunk_size": 128,
    "amp": True,
    "lr": 1e-4,
    "weight_decay": 1e-2,
    "num_workers": 2,
    # Alternative to val_dir: a family/group CSV assigning train and val files
    # within train_dir. Do not set both val_dir and split_manifest.
    "split_manifest": None,
}
# ================================================================================


def as_argv(config: dict) -> list[str]:
    """Internal adapter; VS Code users only edit RUN_CONFIG."""
    arguments: list[str] = []
    for key, value in config.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                arguments.append(flag)
        elif value is not None:
            if key == "split_manifest" or key.endswith("_dir"):
                value = Path(value)
            arguments.extend((flag, str(value)))
    return arguments


if __name__ == "__main__":
    train_main(as_argv(RUN_CONFIG))
