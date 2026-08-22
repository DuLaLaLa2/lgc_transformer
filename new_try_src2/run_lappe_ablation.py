from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LapPE K ablations with the same train.py defaults.")
    parser.add_argument("--ks", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra", nargs=argparse.REMAINDER, help="Extra args forwarded to train.py after --")
    args = parser.parse_args()

    train_py = Path(__file__).resolve().parent / "train.py"
    for lap_k in args.ks:
        cmd = [
            sys.executable,
            str(train_py),
            "--use-lap-pe",
            "--lap-k",
            str(lap_k),
            "--epochs",
            str(args.epochs),
            "--patience",
            str(args.patience),
            "--seed",
            str(args.seed),
        ]
        if args.extra:
            cmd.extend(args.extra)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

