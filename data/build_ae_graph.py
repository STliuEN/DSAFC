import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATASET_CONFIGS
from data.evaluation import eva
from kmeans_gpu import kmeans


DEFAULT_DATASET_DIR = ROOT / "dataset_assets"
DEFAULT_AE_GRAPH_DIR = ROOT / "ae_graph_assets"
DEFAULT_MANIFEST = ROOT / "data" / "asset_manifest.json"


class AE(nn.Module):
    def __init__(self, n_input, n_z, n_enc_1=500, n_enc_2=500, n_enc_3=2000, n_dec_1=2000, n_dec_2=500, n_dec_3=500):
        super().__init__()
        self.enc_1 = Linear(n_input, n_enc_1)
        self.enc_2 = Linear(n_enc_1, n_enc_2)
        self.enc_3 = Linear(n_enc_2, n_enc_3)
        self.z_layer = Linear(n_enc_3, n_z)
        self.dec_1 = Linear(n_z, n_dec_1)
        self.dec_2 = Linear(n_dec_1, n_dec_2)
        self.dec_3 = Linear(n_dec_2, n_dec_3)
        self.x_bar_layer = Linear(n_dec_3, n_input)

    def forward(self, x):
        enc_h1 = F.relu(self.enc_1(x))
        enc_h2 = F.relu(self.enc_2(enc_h1))
        enc_h3 = F.relu(self.enc_3(enc_h2))
        z = self.z_layer(enc_h3)
        dec_h1 = F.relu(self.dec_1(z))
        dec_h2 = F.relu(self.dec_2(dec_h1))
        dec_h3 = F.relu(self.dec_3(dec_h2))
        x_bar = self.x_bar_layer(dec_h3)
        return x_bar, z


class LoadDataset(Dataset):
    def __init__(self, data):
        self.x = data

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(np.asarray(self.x[idx])).float(), torch.tensor(idx)


def set_seed(seed):
    if seed is None:
        return
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_labels(labels):
    labels = np.asarray(labels)
    if labels.ndim == 2:
        labels = labels[:, 0] if labels.shape[1] == 1 else np.argmax(labels, axis=1)
    return labels.reshape(-1).astype(np.int64)


def load_features_labels(dataset_root, entry):
    if entry.get("format") == "npy":
        features = np.asarray(np.load(dataset_root / entry["features"], allow_pickle=True), dtype=np.float32)
        labels = prepare_labels(np.load(dataset_root / entry["labels"], allow_pickle=True))
    else:
        raise ValueError("The public asset layout expects npy feature/label files.")
    return features, labels


def load_base_edges(path):
    try:
        path = Path(path)
        if path.suffix.lower() == ".npy":
            edges = np.load(path, allow_pickle=True)
        else:
            edges = np.loadtxt(path, dtype=int)
    except ValueError:
        return set()
    edges = np.asarray(edges, dtype=int)
    if edges.size == 0:
        return set()
    if edges.ndim == 1:
        edges = edges.reshape(1, 2)
    return {(int(u), int(v)) for u, v in edges[:, :2]}


def load_base_edges_from_npy(path):
    adj = np.load(path, allow_pickle=True)
    rows, cols = np.nonzero(np.asarray(adj))
    return {(int(u), int(v)) for u, v in zip(rows.tolist(), cols.tolist()) if int(u) != int(v)}


def gpu_kmeans_labels(z, cluster_num, device):
    pred_labels, _, _ = kmeans(z.detach(), num_clusters=cluster_num, distance="euclidean", device=device)
    return pred_labels.detach().cpu().numpy()


def construct_graph(features, label1, label2, label3, base_edges, out_path, topk=15, method="cos", device=torch.device("cuda")):
    work_features = torch.from_numpy(features).float().to(device)
    if method == "heat":
        dist = torch.cdist(work_features, work_features, p=2)
        sim = torch.exp(-0.5 * dist.pow(2))
    elif method == "cos":
        work_features = (work_features > 0).float()
        sim = work_features @ work_features.T
    elif method == "ncos":
        work_features = (work_features > 0).float()
        work_features = work_features / work_features.sum(dim=1, keepdim=True).clamp_min(1e-12)
        sim = work_features @ work_features.T
    else:
        raise ValueError(f"Unsupported similarity method: {method}")

    k = min(topk + 1, sim.shape[1])
    neighbors = torch.topk(sim, k=k, dim=1, largest=True).indices.cpu().numpy()
    label1 = np.asarray(label1)
    label2 = np.asarray(label2)
    label3 = np.asarray(label3)
    edges = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(neighbors):
        for j in row:
            if int(j) == i:
                continue
            same_cluster = label1[j] == label1[i] and label2[j] == label2[i] and label3[j] == label3[i]
            in_raw = (i, int(j)) in base_edges or (int(j), i) in base_edges
            if same_cluster or in_raw:
                edges.append((i, int(j)))
    np.save(out_path, np.asarray(edges, dtype=np.int64).reshape(-1, 2))


def main():
    parser = argparse.ArgumentParser(description="Rebuild AE-refined graph assets for DSAFC.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--ae_graph_dir", default=str(DEFAULT_AE_GRAPH_DIR))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--ae_k", type=int, default=15)
    parser.add_argument("--sim_method", choices=["heat", "cos", "ncos"], default="cos")
    parser.add_argument("--pretrain_seed", type=int, default=42)
    parser.add_argument("--graph_seed", type=int, default=42)
    parser.add_argument("--out_graph_path", default="")
    parser.add_argument("--model_save_path", default="")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    dataset_root = Path(args.dataset_dir).resolve()
    ae_graph_root = Path(args.ae_graph_dir).resolve()
    manifest = load_manifest(Path(args.manifest))
    entry = manifest["datasets"][args.dataset]
    cfg = DATASET_CONFIGS[args.dataset]
    features, labels = load_features_labels(dataset_root, entry)

    if entry.get("raw_graph"):
        base_edges = load_base_edges(dataset_root / entry["raw_graph"])
    elif entry.get("raw_adj"):
        base_edges = load_base_edges_from_npy(dataset_root / entry["raw_adj"])
    else:
        raise FileNotFoundError(f"No raw graph or raw adjacency indexed for {args.dataset}.")

    out_graph = Path(args.out_graph_path) if args.out_graph_path else ae_graph_root / entry["ae_graph"]
    if not out_graph.is_absolute():
        out_graph = ROOT / out_graph
    model_path = Path(args.model_save_path) if args.model_save_path else ae_graph_root / "pretrain" / args.dataset / "ae_pretrain.pkl"
    if not model_path.is_absolute():
        model_path = ROOT / model_path

    set_seed(args.pretrain_seed)
    model = AE(
        n_input=features.shape[1],
        n_z=int(cfg["cluster_num"]),
    ).to(device)
    optimizer = Adam(model.parameters(), lr=float(args.lr if args.lr is not None else 1e-3))
    dataset = LoadDataset(features)
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=True)
    full_x = torch.as_tensor(dataset.x, dtype=torch.float32, device=device)

    for epoch in range(int(args.epochs)):
        for x, _ in loader:
            x = x.to(device)
            x_bar, _ = model(x)
            loss = F.mse_loss(x_bar, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            x_bar, z = model(full_x)
            loss = F.mse_loss(x_bar, full_x)
            print(f"{epoch} loss: {loss.item():.6f}")
            if epoch != int(args.epochs) - 1:
                pred = gpu_kmeans_labels(z, int(cfg["cluster_num"]), device)
                eva(labels, pred, epoch)
            else:
                set_seed(args.graph_seed)
                labels1 = gpu_kmeans_labels(z, int(cfg["cluster_num"]), device)
                eva(labels, labels1, epoch)
                set_seed(args.graph_seed + 1)
                labels2 = gpu_kmeans_labels(z, int(cfg["cluster_num"]), device)
                eva(labels, labels2, epoch)
                set_seed(args.graph_seed + 2)
                labels3 = gpu_kmeans_labels(z, int(cfg["cluster_num"]), device)
                eva(labels, labels3, epoch)
                construct_graph(features, labels1, labels2, labels3, base_edges, out_graph, args.ae_k, args.sim_method, device)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"Saved AE graph: {out_graph}")
    print(f"Saved AE model: {model_path}")


if __name__ == "__main__":
    main()
