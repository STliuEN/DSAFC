import argparse
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "asset_manifest.json"
DEFAULT_DATASET_DIR = ROOT / "dataset_assets"
DEFAULT_AE_GRAPH_DIR = ROOT / "ae_graph_assets"


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def copy_file(src, dst):
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Initialize DSAFC dataset and AE-graph asset folders from locally obtained files. "
            "Use build_base_graph.py and build_ae_graph.py afterwards for missing graph assets."
        )
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--ae_graph_dir", default=str(DEFAULT_AE_GRAPH_DIR))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--features", required=True, help="Feature npy file.")
    parser.add_argument("--labels", required=True, help="Label npy file.")
    parser.add_argument("--raw_adj", required=True, help="Raw adjacency npy file.")
    parser.add_argument("--ae_graph", default="", help="Optional prebuilt AE-refined npy edge array.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_dir).resolve()
    ae_graph_root = Path(args.ae_graph_dir).resolve()
    manifest = load_manifest(Path(args.manifest))
    entry = manifest["datasets"][args.dataset]

    copy_file(args.features, dataset_root / entry["features"])
    copy_file(args.labels, dataset_root / entry["labels"])
    if args.raw_adj and entry.get("raw_adj"):
        copy_file(args.raw_adj, dataset_root / entry["raw_adj"])
    if args.ae_graph:
        copy_file(args.ae_graph, ae_graph_root / entry["ae_graph"])

    print(f"Prepared dataset assets for {args.dataset}: {dataset_root}")
    print(f"Prepared AE graph assets for {args.dataset}: {ae_graph_root}")
    print("If graph files were not provided, rebuild them with:")
    print(f"  python data/build_base_graph.py --dataset {args.dataset} --dataset_dir {dataset_root}")
    print(f"  python data/build_ae_graph.py --dataset {args.dataset} --dataset_dir {dataset_root} --ae_graph_dir {ae_graph_root}")


if __name__ == "__main__":
    main()
