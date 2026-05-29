import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "asset_manifest.json"
DEFAULT_DATASET_DIR = ROOT / "dataset_assets"


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_features(dataset_root, entry):
    feature_path = dataset_root / entry["features"]
    if entry.get("format") == "npy":
        return np.asarray(np.load(feature_path, allow_pickle=True), dtype=np.float32)
    raise ValueError("The public asset layout expects npy feature files.")


def write_knn_graph(features, out_path, k):
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree").fit(features)
    graph = nbrs.kneighbors_graph(features).tocoo()
    edges = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for row, col in zip(graph.row.tolist(), graph.col.tolist()):
        if row != col:
            edges.append((int(row), int(col)))
    np.save(out_path, np.asarray(edges, dtype=np.int64).reshape(-1, 2))


def main():
    parser = argparse.ArgumentParser(description="Build reproducible KNN raw graph assets.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out_path", default="")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_dir).resolve()
    manifest = load_manifest(Path(args.manifest))
    entry = manifest["datasets"][args.dataset]
    features = load_features(dataset_root, entry)
    if args.out_path:
        out_path = Path(args.out_path)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
    else:
        out_path = dataset_root / args.dataset / "raw_graph.npy"
    write_knn_graph(features, out_path, int(args.k))
    print(f"Saved raw KNN graph: {out_path}")


if __name__ == "__main__":
    main()
