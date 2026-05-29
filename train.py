import argparse
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm

from attention_fusion import DualViewAttention, fuse_dual_views
from config import DATASET_CONFIGS, DEFAULT_ADAPTIVE_PRIOR
from model import Encoder_Net
from utils import clustering, load_data, preprocess_graph, setup_seed, sparse_mx_to_torch_sparse_tensor


def _as_config(dataset, args):
    cfg = dict(DEFAULT_ADAPTIVE_PRIOR)
    cfg.update(DATASET_CONFIGS[dataset])
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    if args.runs is not None:
        cfg["runs"] = int(args.runs)
    else:
        cfg["runs"] = 10
    cfg["seed_start"] = int(args.seed_start)
    cfg["device"] = args.device
    cfg["dataset_dir"] = args.dataset_dir
    cfg["ae_graph_dir"] = args.ae_graph_dir
    cfg["manifest"] = args.manifest
    return cfg


def _smooth_with_adj(adj, features, t, device):
    adj = adj - sp.dia_matrix((adj.diagonal()[np.newaxis, :], [0]), shape=adj.shape)
    adj.eliminate_zeros()
    adj_norm = preprocess_graph(adj, t, norm="sym", renorm=True)
    smooth_fea = features.float().to(device)
    adj_norm_torch = [sparse_mx_to_torch_sparse_tensor(a).coalesce().to(device) for a in adj_norm]
    for normalized_adj in adj_norm_torch:
        smooth_fea = torch.sparse.mm(normalized_adj, smooth_fea)
    return smooth_fea


def _get_high_confidence_idx(distances, threshold_ratio):
    high_confidence = torch.min(distances, dim=1).values
    sorted_confidence = torch.sort(high_confidence).values
    threshold_idx = min(len(sorted_confidence) - 1, int(len(sorted_confidence) * threshold_ratio))
    threshold = sorted_confidence[threshold_idx]
    return torch.nonzero(high_confidence < threshold, as_tuple=False).squeeze(1)


def _edge_count(adj):
    return int(adj.nnz // 2)


def _edge_feature_cosine_mean(adj, features, max_edges=200000):
    adj_upper = sp.triu(adj, k=1).tocoo()
    if adj_upper.nnz == 0:
        return 0.0

    row = adj_upper.row
    col = adj_upper.col
    if adj_upper.nnz > max_edges:
        rng = np.random.default_rng(0)
        pick = rng.choice(adj_upper.nnz, size=max_edges, replace=False)
        row = row[pick]
        col = col[pick]

    feat_np = features.detach().cpu().numpy() if isinstance(features, torch.Tensor) else np.asarray(features)
    feat_np = np.asarray(feat_np, dtype=np.float32)
    norms = np.linalg.norm(feat_np, axis=1) + 1e-12
    sims = np.sum(feat_np[row] * feat_np[col], axis=1) / (norms[row] * norms[col])
    return float(np.mean(sims))


def _compute_adaptive_structure_prior(adj_raw, adj_ae, features, cfg):
    n_nodes = max(1, int(features.shape[0]))
    raw_edges = _edge_count(adj_raw)
    ae_edges = _edge_count(adj_ae)
    raw_degree = 2.0 * raw_edges / n_nodes
    ae_degree = 2.0 * ae_edges / n_nodes
    degree_ratio = ae_edges / max(1, raw_edges)
    overlap = _edge_count(adj_raw.multiply(adj_ae)) / max(1, raw_edges)
    new_edges = adj_ae - adj_ae.multiply(adj_raw)
    new_edges.data[:] = 1
    new_edge_ratio = _edge_count(new_edges) / max(1, ae_edges)
    raw_feature_cos = _edge_feature_cosine_mean(adj_raw, features)
    ae_feature_cos = _edge_feature_cosine_mean(adj_ae, features)
    feature_gain = ae_feature_cos - raw_feature_cos

    feat_np = features.detach().cpu().numpy() if isinstance(features, torch.Tensor) else np.asarray(features)
    feat_abs = np.abs(np.asarray(feat_np, dtype=np.float32))
    nonzero = feat_abs > 1e-12
    feature_density = float(np.mean(nonzero))
    nonzero_abs_mean = float(np.mean(feat_abs[nonzero])) if np.any(nonzero) else 0.0

    diag = {
        "raw_degree": raw_degree,
        "ae_degree": ae_degree,
        "degree_ratio": degree_ratio,
        "overlap": overlap,
        "new_edge_ratio": new_edge_ratio,
        "raw_feature_cos": raw_feature_cos,
        "ae_feature_cos": ae_feature_cos,
        "feature_gain": feature_gain,
        "feature_density": feature_density,
        "nonzero_abs_mean": nonzero_abs_mean,
    }

    citation_like_sparse_features = (
        feature_density <= float(cfg["adaptive_bias_feature_density_max"])
        and nonzero_abs_mean <= float(cfg["adaptive_bias_nonzero_abs_mean_max"])
    )
    dense_feature_degradation = (
        feature_density >= float(cfg["adaptive_bias_dense_feature_density_min"])
        and feature_gain <= float(cfg["adaptive_bias_feature_loss_max"])
    )
    sparse_raw = raw_degree <= float(cfg["adaptive_bias_sparse_raw_degree_max"])
    ae_much_denser = degree_ratio >= float(cfg["adaptive_bias_ae_degree_ratio_min"])
    mostly_new = new_edge_ratio >= float(cfg["adaptive_bias_new_edge_ratio_min"])
    weak_feature_gain = feature_gain <= float(cfg["adaptive_bias_feature_gain_max"])
    raw_not_feature_only = raw_feature_cos <= float(cfg["adaptive_bias_raw_feature_cos_max"])

    target = None
    source = "none"
    if (
        citation_like_sparse_features
        and sparse_raw
        and ae_much_denser
        and mostly_new
        and weak_feature_gain
        and raw_not_feature_only
    ):
        target = "raw"
        source = "structure"
    elif dense_feature_degradation and sparse_raw and ae_much_denser and mostly_new:
        target = "raw"
        source = "structure_feature_degradation"

    return {"target": target, "cap": float(cfg["adaptive_bias_cap"]), "source": source, "diag": diag}


def _is_structure_prior_source(state):
    return str(state.get("source", "")).startswith("structure")


def _adaptive_branch_bias_cap(state, epoch, cfg):
    target = state.get("target")
    if target not in ("raw", "ae"):
        return 0.0
    activated_epoch = int(state.get("activated_epoch", epoch))
    ramp_epochs = max(1, int(cfg["adaptive_bias_ramp_epochs"]))
    ramp = min(1.0, max(0.0, float(epoch - activated_epoch + 1) / float(ramp_epochs)))
    return ramp * float(cfg["adaptive_bias_cap"])


def _compute_branch_reliability_score(hidden_emb, predict_labels_t, high_confidence_idx, cluster_num):
    if high_confidence_idx is None or high_confidence_idx.numel() == 0:
        return None

    z = F.normalize(hidden_emb[high_confidence_idx], dim=1, p=2)
    labels = predict_labels_t[high_confidence_idx]
    unique_labels = torch.unique(labels, sorted=True)
    if unique_labels.numel() < 2:
        return None

    centers = []
    sizes = []
    compact_scores = []
    for label in unique_labels:
        members = torch.nonzero(labels == label, as_tuple=False).squeeze(1)
        if members.numel() == 0:
            continue
        member_z = z[members]
        center = F.normalize(torch.mean(member_z, dim=0, keepdim=True), dim=1, p=2)
        compact = torch.mean(torch.clamp(torch.sum(member_z * center, dim=1), min=-1.0, max=1.0))
        centers.append(center.squeeze(0))
        sizes.append(float(members.numel()))
        compact_scores.append(0.5 * (compact + 1.0))

    if len(centers) < 2:
        return None

    centers_t = torch.stack(centers, dim=0)
    compact_score = torch.mean(torch.stack(compact_scores))
    center_sim = torch.clamp(centers_t @ centers_t.T, min=-1.0, max=1.0)
    offdiag = center_sim[~torch.eye(center_sim.shape[0], dtype=torch.bool, device=center_sim.device)]
    separation_score = torch.clamp(torch.mean(0.5 * (1.0 - offdiag)), min=0.0, max=1.0)

    size_t = torch.tensor(sizes, dtype=hidden_emb.dtype, device=hidden_emb.device)
    probs = size_t / torch.clamp(torch.sum(size_t), min=1.0)
    entropy = -torch.sum(probs * torch.log(torch.clamp(probs, min=1e-8)))
    max_entropy = torch.log(torch.tensor(float(max(2, min(cluster_num, len(sizes)))), dtype=hidden_emb.dtype, device=hidden_emb.device))
    balance_score = torch.clamp(entropy / torch.clamp(max_entropy, min=1e-8), min=0.0, max=1.0)
    coverage_score = torch.clamp(
        torch.tensor(float(len(sizes)) / float(max(1, cluster_num)), dtype=hidden_emb.dtype, device=hidden_emb.device),
        min=0.0,
        max=1.0,
    )
    score = 0.45 * compact_score + 0.35 * separation_score + 0.15 * balance_score + 0.05 * coverage_score
    return torch.clamp(score.detach(), min=0.0, max=1.0)


def _update_adaptive_branch_bias_state(state, raw_score, ae_score, epoch, cfg):
    if raw_score is None or ae_score is None or epoch < int(cfg["warmup_epochs"]):
        return None, 0.0

    margin = float((ae_score - raw_score).detach().cpu().item())
    ema_prev = state.get("ema_margin")
    if ema_prev is None:
        ema_margin = margin
    else:
        ema_margin = float(cfg["adaptive_bias_ema"]) * float(ema_prev) + (1.0 - float(cfg["adaptive_bias_ema"])) * margin
    state["ema_margin"] = ema_margin

    threshold = float(cfg["adaptive_bias_margin"])
    candidate = None
    if ema_margin >= threshold:
        candidate = "ae"
    elif ema_margin <= -threshold:
        candidate = "raw"

    if candidate is None:
        state["candidate"] = None
        state["candidate_count"] = 0
        if state.get("source") == "runtime":
            state["target"] = None
            state["activated_epoch"] = None
        return state.get("target"), _adaptive_branch_bias_cap(state, epoch, cfg)

    if state.get("candidate") == candidate:
        state["candidate_count"] = int(state.get("candidate_count", 0)) + 1
    else:
        state["candidate"] = candidate
        state["candidate_count"] = 1

    if int(state.get("candidate_count", 0)) >= int(cfg["adaptive_bias_patience"]):
        if state.get("target") != candidate:
            state["target"] = candidate
            state["activated_epoch"] = int(epoch)
            state["source"] = "runtime"

    return state.get("target"), _adaptive_branch_bias_cap(state, epoch, cfg)


def _center_separation_loss(centers_1, centers_2, temperature, row_weights=None):
    tau = max(1e-6, float(temperature))
    sim12 = torch.exp((centers_1 @ centers_2.T) / tau)
    sim21 = torch.exp((centers_2 @ centers_1.T) / tau)
    pos12 = torch.diagonal(sim12)
    pos21 = torch.diagonal(sim21)
    loss12 = -torch.log(pos12 / torch.clamp(torch.sum(sim12, dim=1), min=1e-12))
    loss21 = -torch.log(pos21 / torch.clamp(torch.sum(sim21, dim=1), min=1e-12))
    if row_weights is None:
        return 0.5 * (loss12.mean() + loss21.mean())

    row_weights = torch.clamp(row_weights.to(loss12.dtype), min=0.0, max=1.0)
    return 0.5 * (torch.mean(row_weights * loss12) + torch.mean(row_weights * loss21))


def _pseudo_cluster_reliability_weights(reliability_scores):
    if reliability_scores.numel() > 1:
        reliability_std = torch.std(reliability_scores, unbiased=False)
    else:
        reliability_std = torch.tensor(0.0, dtype=reliability_scores.dtype, device=reliability_scores.device)
    conservative_floor = torch.minimum(
        torch.tensor(0.6, dtype=reliability_scores.dtype, device=reliability_scores.device),
        torch.mean(reliability_scores) - 0.5 * reliability_std,
    )
    conservative_floor = torch.clamp(conservative_floor, min=0.35, max=0.6)
    badness = torch.relu(conservative_floor - reliability_scores) / torch.clamp(conservative_floor, min=1e-6)
    return (1.0 - 0.25 * badness.pow(2)).detach()


def _compute_cluster_reliability(z1, z2, centers_1, centers_2, cluster_members):
    if len(cluster_members) == 0:
        return None

    cluster_sizes = torch.tensor(
        [members.numel() for members in cluster_members],
        dtype=centers_1.dtype,
        device=centers_1.device,
    )
    max_size = torch.clamp(torch.max(cluster_sizes), min=1.0)
    size_score = torch.sqrt(cluster_sizes / max_size)

    reliability_scores = []
    for idx, members in enumerate(cluster_members):
        c1 = centers_1[idx:idx + 1]
        c2 = centers_2[idx:idx + 1]
        z1_members = F.normalize(z1[members], dim=1, p=2)
        z2_members = F.normalize(z2[members], dim=1, p=2)
        compact_1 = torch.mean(torch.clamp(torch.sum(z1_members * c1, dim=1), min=-1.0, max=1.0))
        compact_2 = torch.mean(torch.clamp(torch.sum(z2_members * c2, dim=1), min=-1.0, max=1.0))
        agreement = torch.clamp(torch.sum(c1 * c2, dim=1), min=-1.0, max=1.0).squeeze(0)
        compact_score = 0.25 * (compact_1 + compact_2 + 2.0)
        agreement_score = 0.5 * (agreement + 1.0)
        reliability_scores.append(0.5 * agreement_score + 0.4 * compact_score + 0.1 * size_score[idx])

    return torch.clamp(torch.stack(reliability_scores, dim=0), min=0.0, max=1.0)


def _ccgc_confidence_loss(z1, z2, predict_labels_t, high_confidence_idx, cluster_num, cfg):
    if high_confidence_idx.numel() == 0:
        return None

    y_sam = predict_labels_t[high_confidence_idx]
    unique_labels = torch.unique(y_sam, sorted=True)
    if unique_labels.numel() < 2:
        return None

    pos_contrastive = torch.tensor(0.0, device=z1.device)
    centers_1 = []
    centers_2 = []
    cluster_members = []
    for label in unique_labels:
        now = high_confidence_idx[y_sam == label]
        if now.numel() < 2:
            continue
        sample_size = max(1, int(now.numel() * 0.8))
        sample_idx = now[torch.randperm(now.numel(), device=z1.device)[:sample_size]]
        pos_contrastive += (2 - 2 * torch.sum(z1[sample_idx] * z2[sample_idx], dim=1)).sum()
        centers_1.append(torch.mean(z1[now], dim=0, keepdim=True))
        centers_2.append(torch.mean(z2[now], dim=0, keepdim=True))
        cluster_members.append(now)

    if len(centers_1) == 0:
        return None
    pos_contrastive = pos_contrastive / max(1, cluster_num)
    if len(centers_1) < 2:
        return pos_contrastive

    centers_1_t = torch.cat(centers_1, dim=0)
    centers_2_t = torch.cat(centers_2, dim=0)
    centers_1_n = F.normalize(centers_1_t, dim=1, p=2)
    centers_2_n = F.normalize(centers_2_t, dim=1, p=2)
    reliability_scores = _compute_cluster_reliability(z1, z2, centers_1_n, centers_2_n, cluster_members)
    if reliability_scores is None:
        reliability_scores = torch.ones(centers_1_n.shape[0], dtype=centers_1_n.dtype, device=centers_1_n.device)

    row_weights = _pseudo_cluster_reliability_weights(reliability_scores)
    sep_contrastive = _center_separation_loss(
        centers_1_n,
        centers_2_n,
        temperature=cfg["cluster_sep_tau"],
        row_weights=row_weights,
    )
    return pos_contrastive + float(cfg["alpha"]) * float(cfg["cluster_sep_weight"]) * sep_contrastive


def _instance_align_loss(hidden_raw, hidden_ae):
    return torch.mean(1 - F.cosine_similarity(hidden_raw, hidden_ae, dim=1))


def _cluster_distribution_align_loss(hidden_raw, hidden_ae, predict_labels_t, cluster_num, tau, active_idx=None):
    if active_idx is not None and active_idx.numel() > 0:
        hidden_raw = hidden_raw[active_idx]
        hidden_ae = hidden_ae[active_idx]
        predict_labels_t = predict_labels_t[active_idx]
    if hidden_raw.shape[0] == 0:
        return torch.tensor(0.0, device=hidden_raw.device)

    proto_raw = []
    proto_ae = []
    global_raw = torch.mean(hidden_raw, dim=0, keepdim=True)
    global_ae = torch.mean(hidden_ae, dim=0, keepdim=True)
    for cluster_id in range(cluster_num):
        mask = predict_labels_t == cluster_id
        if mask.any():
            proto_raw.append(torch.mean(hidden_raw[mask], dim=0, keepdim=True))
            proto_ae.append(torch.mean(hidden_ae[mask], dim=0, keepdim=True))
        else:
            proto_raw.append(global_raw)
            proto_ae.append(global_ae)

    proto_shared = F.normalize((torch.cat(proto_raw, dim=0) + torch.cat(proto_ae, dim=0)) / 2.0, dim=1, p=2)
    q_raw = F.softmax((hidden_raw @ proto_shared.T) / max(1e-6, float(tau)), dim=1)
    q_ae = F.softmax((hidden_ae @ proto_shared.T) / max(1e-6, float(tau)), dim=1)
    log_q_raw = torch.log(torch.clamp(q_raw, min=1e-8))
    log_q_ae = torch.log(torch.clamp(q_ae, min=1e-8))
    return 0.5 * (F.kl_div(log_q_raw, q_ae, reduction="batchmean") + F.kl_div(log_q_ae, q_raw, reduction="batchmean"))


def _print_prior(prior):
    diag = prior.get("diag", {})
    print(
        "ADAPTIVE_STRUCTURE_PRIOR | "
        f"target={prior.get('target') or 'none'} | source={prior.get('source', 'none')} | "
        f"raw_degree={diag.get('raw_degree', 0.0):.4f} | ae_degree={diag.get('ae_degree', 0.0):.4f} | "
        f"degree_ratio={diag.get('degree_ratio', 0.0):.4f} | new_edge_ratio={diag.get('new_edge_ratio', 0.0):.4f} | "
        f"feature_gain={diag.get('feature_gain', 0.0):.4f}"
    )


def train_once(cfg, adj_raw, adj_ae, smooth_raw, smooth_ae, smooth_init, features, labels, run_idx):
    seed = int(cfg["seed_start"]) + run_idx
    setup_seed(seed)

    best_acc, best_nmi, best_ari, best_f1, predict_labels, distances = clustering(
        smooth_init,
        labels,
        int(cfg["cluster_num"]),
    )
    predict_labels_t = torch.from_numpy(predict_labels).to(cfg["device"])
    distances = distances.to(cfg["device"])

    model = Encoder_Net(int(cfg["linlayers"]), [features.shape[1], int(cfg["dims"])]).to(cfg["device"])
    fusion_module = DualViewAttention(
        in_dim=int(cfg["dims"]),
        hidden_dim=int(cfg["fusion_hidden"]),
        temperature=float(cfg["fusion_temp"]),
        min_weight=float(cfg["fusion_min_weight"]),
        adaptive_bias_mode="cap",
    ).to(cfg["device"])
    optimizer = optim.Adam(list(model.parameters()) + list(fusion_module.parameters()), lr=float(cfg["lr"]))
    target = torch.eye(smooth_init.shape[0], device=cfg["device"])

    adaptive_bias_state = {}
    prior = cfg["adaptive_structure_prior"]
    if prior.get("target") in ("raw", "ae"):
        adaptive_bias_state["target"] = prior["target"]
        adaptive_bias_state["activated_epoch"] = 0
        adaptive_bias_state["source"] = prior.get("source", "structure")

    best_export = None
    fusion_trace = []
    pbar = tqdm(range(int(cfg["epochs"])), desc=f"Run {run_idx + 1}/{cfg['runs']} seed={seed}")
    for epoch in pbar:
        model.train()
        fusion_module.train()
        optimizer.zero_grad(set_to_none=True)

        z1_raw, z2_raw = model(smooth_raw)
        z1_ae, z2_ae = model(smooth_ae)
        hidden_raw = (z1_raw + z2_raw) / 2
        hidden_ae = (z1_ae + z2_ae) / 2

        if adaptive_bias_state.get("target") in ("raw", "ae") and _is_structure_prior_source(adaptive_bias_state):
            fusion_module.set_adaptive_branch_bias(
                adaptive_bias_state["target"],
                _adaptive_branch_bias_cap(adaptive_bias_state, epoch, cfg),
            )
        else:
            fusion_module.set_adaptive_branch_bias(None, 0.0)

        _, fusion_weights = fuse_dual_views(hidden_raw, hidden_ae, fusion_module)
        fusion_mean = torch.mean(fusion_weights, dim=0)
        high_confidence_idx = _get_high_confidence_idx(distances, float(cfg["threshold"]))

        if bool(cfg.get("adaptive_runtime", False)) and not _is_structure_prior_source(adaptive_bias_state):
            raw_reliability = _compute_branch_reliability_score(
                hidden_raw,
                predict_labels_t,
                high_confidence_idx,
                int(cfg["cluster_num"]),
            )
            ae_reliability = _compute_branch_reliability_score(
                hidden_ae,
                predict_labels_t,
                high_confidence_idx,
                int(cfg["cluster_num"]),
            )
            adaptive_target, adaptive_cap = _update_adaptive_branch_bias_state(
                adaptive_bias_state,
                raw_reliability,
                ae_reliability,
                epoch,
                cfg,
            )
            fusion_module.set_adaptive_branch_bias(adaptive_target, adaptive_cap)
            if adaptive_target in ("raw", "ae") and adaptive_cap > 0.0:
                _, fusion_weights = fuse_dual_views(hidden_raw, hidden_ae, fusion_module)
                fusion_mean = torch.mean(fusion_weights, dim=0)

        w_raw = fusion_mean[0]
        w_ae = fusion_mean[1]
        if epoch > int(cfg["warmup_epochs"]):
            loss_raw = _ccgc_confidence_loss(z1_raw, z2_raw, predict_labels_t, high_confidence_idx, int(cfg["cluster_num"]), cfg)
            loss_ae = _ccgc_confidence_loss(z1_ae, z2_ae, predict_labels_t, high_confidence_idx, int(cfg["cluster_num"]), cfg)
            if loss_raw is None or loss_ae is None:
                continue
            ramp = min(1.0, float(epoch - int(cfg["warmup_epochs"]) + 1) / max(1, int(cfg["epochs"]) - int(cfg["warmup_epochs"])))
            inst_align = _instance_align_loss(hidden_raw, hidden_ae)
            clu_align = _cluster_distribution_align_loss(
                hidden_raw,
                hidden_ae,
                predict_labels_t,
                int(cfg["cluster_num"]),
                float(cfg["dist_tau"]),
                high_confidence_idx,
            )
            loss = w_raw * loss_raw + w_ae * loss_ae + ramp * (
                float(cfg["lambda_inst"]) * inst_align + float(cfg["lambda_clu"]) * clu_align
            )
            if float(cfg["fusion_balance"]) > 0:
                balance_target = torch.tensor([0.5, 0.5], device=cfg["device"])
                loss = loss + float(cfg["fusion_balance"]) * F.mse_loss(fusion_mean, balance_target)
        else:
            recon_raw = F.mse_loss(z1_raw @ z2_raw.T, target)
            recon_ae = F.mse_loss(z1_ae @ z2_ae.T, target)
            loss = w_raw * recon_raw + w_ae * recon_ae

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            fusion_module.eval()
            with torch.no_grad():
                z1_raw, z2_raw = model(smooth_raw)
                z1_ae, z2_ae = model(smooth_ae)
                hidden_raw = (z1_raw + z2_raw) / 2
                hidden_ae = (z1_ae + z2_ae) / 2
                hidden, fusion_weights_eval = fuse_dual_views(hidden_raw, hidden_ae, fusion_module)
                fusion_mean_eval = torch.mean(fusion_weights_eval, dim=0)
            fusion_trace.append(
                (
                    int(epoch),
                    float(fusion_mean_eval[0].detach().cpu().item()),
                    float(fusion_mean_eval[1].detach().cpu().item()),
                )
            )
            acc, nmi, ari, f1, predict_labels, distances = clustering(hidden, labels, int(cfg["cluster_num"]))
            predict_labels_t = torch.from_numpy(predict_labels).to(cfg["device"])
            distances = distances.to(cfg["device"])
            if acc >= best_acc:
                best_acc, best_nmi, best_ari, best_f1 = acc, nmi, ari, f1
                best_export = {
                    "seed": seed,
                    "epoch": epoch,
                    "embedding": hidden.detach().cpu().numpy(),
                    "labels": np.asarray(labels, dtype=np.int64),
                    "pred": np.asarray(predict_labels, dtype=np.int64),
                    "metrics": np.asarray([acc, nmi, ari, f1], dtype=np.float32) / 100.0,
                    "fusion_weights": fusion_weights_eval.detach().cpu().numpy(),
                    "fusion_mean": fusion_mean_eval.detach().cpu().numpy(),
                }
            pbar.set_postfix(
                {
                    "Best ACC": f"{best_acc:.2f}",
                    "wA": f"{fusion_mean_eval[0].item():.2f}",
                    "wAE": f"{fusion_mean_eval[1].item():.2f}",
                    "bias": str(adaptive_bias_state.get("target", "-")),
                }
            )

    trace_text = ""
    if fusion_trace:
        trace_arr = np.asarray(fusion_trace, dtype=np.float32)
        trace_text = f" | FusionMean=({trace_arr[:, 1].mean():.3f},{trace_arr[:, 2].mean():.3f})"
    tqdm.write(
        f"Run {run_idx + 1:02d} Done | Seed: {seed} | ACC: {best_acc:.2f} | NMI: {best_nmi:.2f} | "
        f"ARI: {best_ari:.2f} | F1: {best_f1:.2f} | Bias: {adaptive_bias_state.get('target', 'none')}{trace_text}"
    )
    return best_acc, best_nmi, best_ari, best_f1, best_export


def run_training(args):
    if args.dataset not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset: {args.dataset}. Choose from: {', '.join(DATASET_CONFIGS)}")
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; fallback to CPU.")
        args.device = "cpu"

    cfg = _as_config(args.dataset, args)
    start_time = time.perf_counter()

    adj_raw, features, labels, _, _, _ = load_data(
        args.dataset,
        graph_mode="raw",
        knn_k=int(cfg["knn_k"]),
        dataset_dir=cfg["dataset_dir"],
        ae_graph_dir=cfg["ae_graph_dir"],
        manifest_path=cfg["manifest"],
    )
    adj_ae, features_ae, labels_ae, _, _, _ = load_data(
        args.dataset,
        graph_mode="ae",
        knn_k=int(cfg["knn_k"]),
        dataset_dir=cfg["dataset_dir"],
        ae_graph_dir=cfg["ae_graph_dir"],
        manifest_path=cfg["manifest"],
    )
    if features.shape != features_ae.shape:
        raise ValueError(f"Feature shape mismatch between raw and AE views: {features.shape} vs {features_ae.shape}")
    if len(labels) != len(labels_ae):
        raise ValueError(f"Label length mismatch between raw and AE views: {len(labels)} vs {len(labels_ae)}")

    smooth_raw = _smooth_with_adj(adj_raw, features, int(cfg["t"]), cfg["device"])
    smooth_ae = _smooth_with_adj(adj_ae, features, int(cfg["t"]), cfg["device"])
    smooth_init = (smooth_raw + smooth_ae) / 2

    cfg["adaptive_structure_prior"] = _compute_adaptive_structure_prior(adj_raw, adj_ae, features, cfg)
    _print_prior(cfg["adaptive_structure_prior"])

    acc_list = []
    nmi_list = []
    ari_list = []
    f1_list = []
    best_export = None
    for run_idx in range(int(cfg["runs"])):
        acc, nmi, ari, f1, export = train_once(
            cfg,
            adj_raw,
            adj_ae,
            smooth_raw,
            smooth_ae,
            smooth_init,
            features,
            labels,
            run_idx,
        )
        acc_list.append(acc)
        nmi_list.append(nmi)
        ari_list.append(ari)
        f1_list.append(f1)
        if export is not None and (best_export is None or export["metrics"][0] >= best_export["metrics"][0]):
            best_export = export

    acc_arr = np.asarray(acc_list)
    nmi_arr = np.asarray(nmi_list)
    ari_arr = np.asarray(ari_list)
    f1_arr = np.asarray(f1_list)

    print(f"\n{'=' * 20} FINAL RESULTS {'=' * 20}")
    print(f"Dataset : {args.dataset}")
    print(f"Runs    : {cfg['runs']}")
    print(f"Seeds   : {cfg['seed_start']}..{cfg['seed_start'] + cfg['runs'] - 1}")
    print("-" * 55)
    print("Metric  |    Mean    +/-   Std")
    print("-" * 55)
    print(f"ACC     |   {acc_arr.mean():.2f}    +/-   {acc_arr.std():.2f}")
    print(f"NMI     |   {nmi_arr.mean():.2f}    +/-   {nmi_arr.std():.2f}")
    print(f"ARI     |   {ari_arr.mean():.2f}    +/-   {ari_arr.std():.2f}")
    print(f"F1      |   {f1_arr.mean():.2f}    +/-   {f1_arr.std():.2f}")
    print("=" * 55)
    print(f"Wall time: {time.perf_counter() - start_time:.2f}s\n")

    if args.save_embedding_path:
        if best_export is None:
            raise RuntimeError("No best embedding was captured.")
        save_path = Path(args.save_embedding_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_path,
            embedding=best_export["embedding"].astype(np.float32),
            labels=best_export["labels"],
            pred=best_export["pred"],
            metrics=best_export["metrics"],
            fusion_weights=best_export["fusion_weights"].astype(np.float32),
            fusion_mean=best_export["fusion_mean"].astype(np.float32),
            dataset=np.asarray(args.dataset),
            seed=np.asarray(best_export["seed"], dtype=np.int64),
            epoch=np.asarray(best_export["epoch"], dtype=np.int64),
            method=np.asarray("DSAFC"),
        )
        print(f"Saved embedding: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Public main implementation for DSAFC.")
    parser.add_argument("--dataset", type=str, default="cora", choices=sorted(DATASET_CONFIGS.keys()))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dataset_dir", type=str, default="", help="Path to dataset assets: features, labels, and raw graphs.")
    parser.add_argument("--ae_graph_dir", type=str, default="", help="Path to AE-refined graph assets.")
    parser.add_argument("--manifest", type=str, default="", help="Asset manifest path. Defaults to data/asset_manifest.json.")
    parser.add_argument("--save_embedding_path", type=str, default="")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())

