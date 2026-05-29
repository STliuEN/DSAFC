import argparse
import subprocess
import sys
from pathlib import Path

from config import DATASET_CONFIGS


def parse_args():
    parser = argparse.ArgumentParser(description="Run the six public main experiments.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["reut", "uat", "amap", "usps", "cora", "cite"],
        choices=sorted(DATASET_CONFIGS.keys()),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--dataset_dir", default="")
    parser.add_argument("--ae_graph_dir", default="")
    parser.add_argument("--manifest", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    for dataset in args.datasets:
        cmd = [
            sys.executable,
            str(root / "train.py"),
            "--dataset",
            dataset,
            "--device",
            args.device,
            "--seed_start",
            str(args.seed_start),
        ]
        if args.runs is not None:
            cmd.extend(["--runs", str(args.runs)])
        if args.epochs is not None:
            cmd.extend(["--epochs", str(args.epochs)])
        if args.dataset_dir:
            cmd.extend(["--dataset_dir", args.dataset_dir])
        if args.ae_graph_dir:
            cmd.extend(["--ae_graph_dir", args.ae_graph_dir])
        if args.manifest:
            cmd.extend(["--manifest", args.manifest])
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=root, check=True)


if __name__ == "__main__":
    main()
