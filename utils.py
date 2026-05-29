import os
import random
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from munkres import Munkres
from sklearn import metrics
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
from sklearn.neighbors import NearestNeighbors

from kmeans_gpu import kmeans


SUPPORTED_DATASETS = ("reut", "uat", "amap", "usps", "cora", "cite")
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset_assets"
DEFAULT_AE_GRAPH_DIR = PROJECT_ROOT / "ae_graph_assets"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "asset_manifest.json"


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _postprocess_adj(adj):
    adj = adj.tocsr().astype(np.float32)
    adj = adj - sp.dia_matrix((adj.diagonal()[np.newaxis, :], [0]), shape=adj.shape)
    adj.eliminate_zeros()
    adj = adj + adj.T
    return adj.sign().tocsr()


def _read_edge_list_to_adj(edge_path, num_nodes):
    edge_path = Path(edge_path)
    try:
        if edge_path.suffix.lower() == ".npy":
            edges = np.load(edge_path, allow_pickle=True)
        else:
            edges = np.loadtxt(edge_path, dtype=int)
    except OSError as exc:
        raise FileNotFoundError(f"Cannot find graph file: {edge_path}") from exc
    except ValueError:
        edges = np.empty((0, 2), dtype=int)

    edges = np.asarray(edges, dtype=int)
    if edges.size == 0:
        return sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32)
    if edges.ndim == 1:
        if edges.shape[0] != 2:
            raise ValueError(f"Invalid edge-list format in {edge_path}; expected two columns.")
        edges = edges.reshape(1, 2)

    src = edges[:, 0]
    dst = edges[:, 1]
    if src.min() < 0 or dst.min() < 0 or src.max() >= num_nodes or dst.max() >= num_nodes:
        raise ValueError(f"Node index out of range in {edge_path}. Node count: {num_nodes}")

    values = np.ones(edges.shape[0], dtype=np.float32)
    adj = sp.csr_matrix((values, (src, dst)), shape=(num_nodes, num_nodes))
    return _postprocess_adj(adj)


def _prepare_label_array(label_array):
    labels = np.asarray(label_array)
    if labels.ndim == 2:
        labels = labels[:, 0] if labels.shape[1] == 1 else np.argmax(labels, axis=1)
    return np.asarray(labels).reshape(-1).astype(np.int64)


def _load_npy_adj(adj_path):
    adj_obj = np.load(adj_path, allow_pickle=True)
    if isinstance(adj_obj, np.ndarray) and adj_obj.dtype == object and adj_obj.shape == ():
        adj_obj = adj_obj.item()
    if sp.issparse(adj_obj):
        adj = adj_obj.tocsr().astype(np.float32)
    else:
        adj = sp.csr_matrix(np.asarray(adj_obj, dtype=np.float32))
    adj.eliminate_zeros()
    return adj


def _resolve_root(configured, env_name, default_path):
    configured = configured or os.environ.get(env_name, "")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    else:
        path = default_path
    return path.resolve()


def resolve_dataset_dir(dataset_dir=""):
    return _resolve_root(dataset_dir, "DSAFC_DATASET_DIR", DEFAULT_DATASET_DIR)


def resolve_ae_graph_dir(ae_graph_dir=""):
    return _resolve_root(ae_graph_dir, "DSAFC_AE_GRAPH_DIR", DEFAULT_AE_GRAPH_DIR)


def load_asset_manifest(manifest_path=""):
    path = Path(manifest_path).expanduser() if manifest_path else DEFAULT_MANIFEST
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _asset_path(asset_root, relpath):
    path = asset_root / relpath
    return str(path)


def _dataset_entry(manifest, dataset):
    try:
        return manifest["datasets"][dataset]
    except KeyError as exc:
        raise ValueError(f"Dataset '{dataset}' is not indexed by the asset manifest.") from exc


def _load_txt_features_and_labels(dataset_root, entry):
    feat_path = _asset_path(dataset_root, entry["features"])
    label_path = _asset_path(dataset_root, entry["labels"])
    try:
        features = np.loadtxt(feat_path, dtype=np.float32)
        labels = np.loadtxt(label_path, dtype=int)
    except OSError as exc:
        raise FileNotFoundError(f"Cannot find {feat_path} or {label_path}") from exc
    return features, _prepare_label_array(labels)


def _load_npy_features_and_labels(dataset_root, entry):
    feat_path = _asset_path(dataset_root, entry["features"])
    label_path = _asset_path(dataset_root, entry["labels"])
    try:
        features = np.asarray(np.load(feat_path, allow_pickle=True), dtype=np.float32)
        labels = _prepare_label_array(np.load(label_path, allow_pickle=True))
    except OSError as exc:
        raise FileNotFoundError(f"Cannot find npy feature/label files: {feat_path}, {label_path}") from exc
    return features, labels


def _build_knn_adj(features, knn_k):
    print(f"Constructing KNN graph with k={knn_k}...")
    nbrs = NearestNeighbors(n_neighbors=knn_k + 1, algorithm="ball_tree").fit(features)
    return _postprocess_adj(nbrs.kneighbors_graph(features))


def load_data(
    dataset,
    graph_mode="raw",
    knn_k=5,
    raw_graph_path="",
    ae_graph_path="",
    dataset_dir="",
    ae_graph_dir="",
    manifest_path="",
):
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset '{dataset}'. Public release supports: {', '.join(SUPPORTED_DATASETS)}")
    if graph_mode not in ("raw", "ae", "knn"):
        raise ValueError("graph_mode must be one of: raw, ae, knn")

    dataset_root = resolve_dataset_dir(dataset_dir)
    ae_graph_root = resolve_ae_graph_dir(ae_graph_dir)
    manifest = load_asset_manifest(manifest_path)
    entry = _dataset_entry(manifest, dataset)

    data_format = entry.get("format", "txt")
    if data_format == "npy":
        features, labels = _load_npy_features_and_labels(dataset_root, entry)
    elif data_format == "txt":
        features, labels = _load_txt_features_and_labels(dataset_root, entry)
    else:
        raise ValueError(f"Unsupported asset format for {dataset}: {data_format}")

    if labels.shape[0] != features.shape[0]:
        raise ValueError(f"Feature/label length mismatch for {dataset}: {features.shape[0]} vs {labels.shape[0]}")

    if graph_mode == "raw":
        if raw_graph_path:
            adj = _read_edge_list_to_adj(raw_graph_path, features.shape[0])
        elif data_format == "npy" and entry.get("raw_adj"):
            adj = _load_npy_adj(_asset_path(dataset_root, entry["raw_adj"]))
        else:
            adj = _read_edge_list_to_adj(_asset_path(dataset_root, entry["raw_graph"]), features.shape[0])
    elif graph_mode == "ae":
        graph_path = ae_graph_path or _asset_path(ae_graph_root, entry["ae_graph"])
        adj = _read_edge_list_to_adj(graph_path, features.shape[0])
    else:
        adj = _build_knn_adj(features, knn_k)

    if adj.shape[0] != features.shape[0] or adj.shape[1] != features.shape[0]:
        raise ValueError(f"Feature/adj shape mismatch for {dataset}: features={features.shape}, adj={adj.shape}")

    idx = range(features.shape[0])
    return adj, torch.FloatTensor(features), labels, idx, idx, idx


def preprocess_graph(adj, layer, norm="sym", renorm=True):
    adj = sp.coo_matrix(adj)
    ident = sp.eye(adj.shape[0])
    adj_ = adj + ident if renorm else adj
    rowsum = np.array(adj_.sum(1))

    if norm == "sym":
        degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
        adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
        laplacian = ident - adj_normalized
    elif norm == "left":
        degree_mat_inv = sp.diags(np.power(rowsum, -1.0).flatten())
        adj_normalized = degree_mat_inv.dot(adj_).tocoo()
        laplacian = ident - adj_normalized
    else:
        raise ValueError(f"Unsupported graph normalization: {norm}")

    return [ident - laplacian for _ in range(layer)]


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)


def cluster_acc(y_true, y_pred):
    y_true = np.asarray(y_true) - np.min(y_true)
    y_pred = np.asarray(y_pred).copy()
    l1 = list(set(y_true))
    l2 = list(set(y_pred))
    num_class1 = len(l1)
    num_class2 = len(l2)

    ind = 0
    if num_class1 != num_class2:
        for label in l1:
            if label not in l2 and ind < len(y_pred):
                y_pred[ind] = label
                ind += 1
    l2 = list(set(y_pred))
    if num_class1 != len(l2):
        raise RuntimeError("Predicted cluster count does not match label count after Hungarian alignment.")

    cost = np.zeros((num_class1, len(l2)), dtype=int)
    for i, c1 in enumerate(l1):
        members = [idx for idx, value in enumerate(y_true) if value == c1]
        for j, c2 in enumerate(l2):
            cost[i][j] = len([idx for idx in members if y_pred[idx] == c2])
    indexes = Munkres().compute((-cost).tolist())

    aligned = np.zeros(len(y_pred))
    for i, c1 in enumerate(l1):
        c2 = l2[indexes[i][1]]
        aligned[[idx for idx, value in enumerate(y_pred) if value == c2]] = c1
    acc = metrics.accuracy_score(y_true, aligned)
    f1_macro = metrics.f1_score(y_true, aligned, average="macro")
    return acc, f1_macro


def eva(y_true, y_pred, show_details=True):
    acc, f1 = cluster_acc(y_true, y_pred)
    nmi = nmi_score(y_true, y_pred, average_method="arithmetic")
    ari = ari_score(y_true, y_pred)
    if show_details:
        print(f":acc {acc:.4f}, nmi {nmi:.4f}, ari {ari:.4f}, f1 {f1:.4f}")
    return acc, nmi, ari, f1


def clustering(feature, true_labels, cluster_num):
    km_device = feature.device if isinstance(feature, torch.Tensor) else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predict_labels, distances, _ = kmeans(feature, num_clusters=cluster_num, distance="euclidean", device=km_device)
    predict_labels_np = predict_labels.detach().cpu().numpy()
    acc, nmi, ari, f1 = eva(true_labels, predict_labels_np, show_details=False)
    return 100 * acc, 100 * nmi, 100 * ari, 100 * f1, predict_labels_np, distances
