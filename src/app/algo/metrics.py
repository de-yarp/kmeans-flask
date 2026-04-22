import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .k_means import KMeans

CHUNK = 1024


def get_elbow_silhoutte_and_cluster_sizes(
    km: KMeans, data: np.ndarray
) -> tuple[np.floating, np.floating, np.ndarray]:
    labels = km.labels
    K = km.K
    N = len(labels)

    # one-hot cluster membership (N, K)
    membership = np.zeros((N, K))
    membership[np.arange(N), labels] = 1
    cluster_counts = membership.sum(axis=0)  # (K,)

    all_silhouettes = np.empty(N)

    for start in range(0, N, CHUNK):
        end = min(start + CHUNK, N)
        chunk = data[start:end]  # (C, D)

        dists = KMeans._get_outer_product(chunk, data).T  # (C, N)
        mean_dists = (dists @ membership) / cluster_counts  # (C, K)

        chunk_labels = labels[start:end]  # (C,)
        chunk_range = np.arange(end - start)  # [0, 1, ..., C-1]

        a = mean_dists[chunk_range, chunk_labels]  # (C,)
        own_counts = cluster_counts[chunk_labels]
        for i, count in enumerate(own_counts):
            if count == 1:
                a[i] = 0
            else:
                a[i] = a[i] * count / (count - 1)

        mean_dists[chunk_range, chunk_labels] = np.inf
        b = mean_dists.min(axis=1)  # (C,)

        all_silhouettes[start:end] = (b - a) / np.maximum(a, b)

    silhouette_k = np.array(all_silhouettes).mean()

    return km.inertia, silhouette_k, cluster_counts


def get_cluster_profiles(K: int, labels: np.ndarray, data: np.ndarray) -> np.ndarray:
    profiles = pd.DataFrame(data).groupby(labels).mean().reindex(range(K)).to_numpy()

    return profiles


def get_pca(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pca = PCA(n_components=2)
    return pca.fit_transform(data), pca.explained_variance_ratio_
