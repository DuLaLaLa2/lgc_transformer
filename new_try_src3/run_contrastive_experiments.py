from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run none/supcon/hardneg experiments with paired settings.")
    parser.add_argument("--modes", nargs="+", default=["none", "supcon", "hardneg"], choices=["none", "supcon", "hardneg"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--extra", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    train_py = Path(__file__).resolve().parent / "train.py"
    for mode in args.modes:
        cmd = [
            sys.executable,
            str(train_py),
            "--contrastive-mode",
            mode,
            "--seed",
            str(args.seed),
            "--epochs",
            str(args.epochs),
            "--patience",
            str(args.patience),
        ]
        if args.extra:
            cmd.extend(args.extra)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

