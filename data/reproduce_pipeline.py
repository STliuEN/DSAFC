import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "dataset_assets"
DEFAULT_AE_GRAPH_DIR = ROOT / "ae_graph_assets"
DEFAULT_MANIFEST = ROOT / "data" / "asset_manifest.json"


def run(cmd, dry_run=False):
    print(" ".join(str(part) for part in cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Rebuild graph assets when needed, then run the public DSAFC training entry."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--ae_graph_dir", default=str(DEFAULT_AE_GRAPH_DIR))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--rebuild_raw", action="store_true")
    parser.add_argument("--rebuild_ae", action="store_true")
    parser.add_argument("--raw_k", type=int, default=5)
    parser.add_argument("--ae_epochs", type=int, default=30)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    if args.rebuild_raw:
        run(
            [
                sys.executable,
                "data/build_base_graph.py",
                "--dataset",
                args.dataset,
                "--dataset_dir",
                args.dataset_dir,
                "--manifest",
                args.manifest,
                "--k",
                str(args.raw_k),
            ],
            args.dry_run,
        )

    if args.rebuild_ae:
        run(
            [
                sys.executable,
                "data/build_ae_graph.py",
                "--dataset",
                args.dataset,
                "--dataset_dir",
                args.dataset_dir,
                "--ae_graph_dir",
                args.ae_graph_dir,
                "--manifest",
                args.manifest,
                "--device",
                args.device,
                "--epochs",
                str(args.ae_epochs),
            ],
            args.dry_run,
        )

    train_cmd = [
        sys.executable,
        "train.py",
        "--dataset",
        args.dataset,
        "--device",
        args.device,
        "--runs",
        str(args.runs),
        "--seed_start",
        str(args.seed_start),
        "--dataset_dir",
        args.dataset_dir,
        "--ae_graph_dir",
        args.ae_graph_dir,
        "--manifest",
        args.manifest,
    ]
    if args.epochs is not None:
        train_cmd.extend(["--epochs", str(args.epochs)])
    run(train_cmd, args.dry_run)


if __name__ == "__main__":
    main()
