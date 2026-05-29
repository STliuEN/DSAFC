import numpy as np
import torch


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def initialize(x, num_clusters):
    num_samples = len(x)
    indices = torch.randperm(num_samples, device=x.device)[:num_clusters]
    return torch.index_select(x, 0, indices)


def kmeans(x, num_clusters, distance="euclidean", tol=1e-4, device=torch.device("cuda")):
    if distance == "euclidean":
        pairwise_distance_function = pairwise_distance
    elif distance == "cosine":
        pairwise_distance_function = pairwise_cosine
    else:
        raise NotImplementedError(f"Unsupported distance: {distance}")

    x = x.float().to(device)
    best_distance = float("inf")
    best_initial_state = None
    for _ in range(20):
        initial_state = initialize(x, num_clusters)
        distance_sum = pairwise_distance_function(x, initial_state, device=device).sum()
        if distance_sum < best_distance:
            best_distance = distance_sum
            best_initial_state = initial_state

    initial_state = best_initial_state
    iteration = 0
    while True:
        distances = pairwise_distance_function(x, initial_state, device=device)
        choice_cluster = torch.argmin(distances, dim=1)
        previous_state = initial_state.clone()

        for index in range(num_clusters):
            selected = torch.nonzero(choice_cluster == index, as_tuple=False).squeeze(1)
            if selected.numel() == 0:
                continue
            initial_state[index] = torch.index_select(x, 0, selected).mean(dim=0)

        center_shift = torch.sum(torch.sqrt(torch.sum((initial_state - previous_state) ** 2, dim=1)))
        iteration += 1
        if iteration > 500 or center_shift ** 2 < tol:
            break

    return choice_cluster, distances, initial_state


def kmeans_predict(x, cluster_centers, distance="euclidean", device=torch.device("cuda")):
    if distance == "euclidean":
        pairwise_distance_function = pairwise_distance
    elif distance == "cosine":
        pairwise_distance_function = pairwise_cosine
    else:
        raise NotImplementedError(f"Unsupported distance: {distance}")

    x = x.float().to(device)
    distances = pairwise_distance_function(x, cluster_centers, device=device)
    return torch.argmin(distances, dim=1)


def pairwise_distance(data1, data2, device=torch.device("cuda")):
    data1, data2 = data1.to(device), data2.to(device)
    return ((data1.unsqueeze(dim=1) - data2.unsqueeze(dim=0)) ** 2.0).sum(dim=-1).squeeze()


def pairwise_cosine(data1, data2, device=torch.device("cuda")):
    data1, data2 = data1.to(device), data2.to(device)
    a = data1.unsqueeze(dim=1)
    b = data2.unsqueeze(dim=0)
    a = a / torch.clamp(a.norm(dim=-1, keepdim=True), min=1e-12)
    b = b / torch.clamp(b.norm(dim=-1, keepdim=True), min=1e-12)
    return 1 - (a * b).sum(dim=-1).squeeze()
