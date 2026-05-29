from munkres import Munkres
import numpy as np
from sklearn import metrics
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score


def cluster_acc(y_true, y_pred):
    y_true = np.asarray(y_true) - np.min(y_true)
    y_pred = np.asarray(y_pred).copy()
    labels_true = list(set(y_true))
    labels_pred = list(set(y_pred))
    if len(labels_true) != len(labels_pred):
        fill_idx = 0
        for label in labels_true:
            if label not in labels_pred and fill_idx < len(y_pred):
                y_pred[fill_idx] = label
                fill_idx += 1
        labels_pred = list(set(y_pred))
    if len(labels_true) != len(labels_pred):
        raise RuntimeError("Predicted cluster count does not match label count.")

    cost = np.zeros((len(labels_true), len(labels_pred)), dtype=int)
    for i, true_label in enumerate(labels_true):
        true_members = np.where(y_true == true_label)[0]
        for j, pred_label in enumerate(labels_pred):
            cost[i][j] = int(np.sum(y_pred[true_members] == pred_label))
    indexes = Munkres().compute((-cost).tolist())
    aligned = np.zeros(len(y_pred))
    for i, true_label in enumerate(labels_true):
        pred_label = labels_pred[indexes[i][1]]
        aligned[y_pred == pred_label] = true_label
    return metrics.accuracy_score(y_true, aligned), metrics.f1_score(y_true, aligned, average="macro")


def eva(y_true, y_pred, epoch=None):
    acc, f1 = cluster_acc(y_true, y_pred)
    nmi = nmi_score(y_true, y_pred, average_method="arithmetic")
    ari = ari_score(y_true, y_pred)
    prefix = "" if epoch is None else f"{epoch} "
    print(f"{prefix}:acc {acc:.4f}, nmi {nmi:.4f}, ari {ari:.4f}, f1 {f1:.4f}")
    return acc, nmi, ari, f1
