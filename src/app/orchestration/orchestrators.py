import numpy as np

from src.app.algo.artifacts import MetaConf, get_artifacts, save_figures_and_meta
from src.app.algo.k_means import KMeans
from src.app.algo.metrics import (
    get_elbow_silhoutte_and_cluster_sizes,
)
from src.app.ingestion.datasets import (
    load_dataset,
)


def run_kmeans(
    config: MetaConf,
) -> tuple[list[KMeans], np.ndarray, np.ndarray, list[list[int]]]:
    max_iter = config["max_iter"]
    num_restarts = config["num_restarts"]
    ds_type = config["ds_type"]
    on_missing = config["on_missing"]
    seed = config["seed"]

    X, _ = load_dataset(ds_type, on_missing, seed)

    all_kms: list[KMeans] = []
    all_silhouttes = []
    all_inertias = []
    cluster_counts = []
    for k in range(2, 11):
        km = KMeans(k, max_iter, num_restarts, seed)
        km.fit(X)
        inertia, silhouette, cluster_sizes = get_elbow_silhoutte_and_cluster_sizes(
            km, X
        )

        all_inertias.append(inertia)
        all_silhouttes.append(silhouette)

        all_kms.append(km)
        cluster_counts.append(cluster_sizes.tolist())

    all_silhouttes = np.array(all_silhouttes)
    all_inertias = np.array(all_inertias)

    return all_kms, all_inertias, all_silhouttes, cluster_counts


def get_user_kmeans_labels(
    X: np.ndarray, k: int, max_iter: int, num_restarts: int, seed: int
) -> np.ndarray:
    km = KMeans(k, max_iter, num_restarts, seed)
    km.fit(X)

    return km.labels


def save_artifacts(
    X: np.ndarray,
    meta: MetaConf,
    feature_names: list[str],
    best_K: int,
    user_km_labels: np.ndarray,
    all_inertias: np.ndarray,
    all_silhouettes: np.ndarray,
    cluster_counts: list[int],
    *,
    run_id: str,
) -> None:
    plots = get_artifacts(
        X,
        meta,
        feature_names,
        best_K,
        user_km_labels,
        all_inertias,
        all_silhouettes,
        cluster_counts,
    )

    save_figures_and_meta(plots, run_id=run_id, meta=meta, best_K=best_K)
