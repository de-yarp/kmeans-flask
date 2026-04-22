from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TypedDict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.app.algo.metrics import (
    get_cluster_profiles,
    get_pca,
)
from src.app.ingestion.datasets import DatasetGH, DatasetLocal, MissingPolicy

matplotlib.use("Agg")


class MetaConf(TypedDict):
    K_user: int
    max_iter: int
    num_restarts: int
    ds_type: DatasetGH | DatasetLocal
    on_missing: MissingPolicy
    seed: int


class PlotType(Enum):
    ELBOW_SILHOUETTE = "elbow_silhouette"
    PCA = "pca"
    CLUSTER_PROFILES = "cluster_profiles"
    CLUSTER_SIZES = "cluster_sizes"


# ── 1. Elbow + Silhouette (Phase 1 — k selection) ────────────────────────────


def plot_elbow_silhouette(
    inertias: np.ndarray,
    silhouettes: np.ndarray,
    optimal_k: int,
    k_range: range = range(2, 11),
) -> Figure:
    ks = list(k_range)
    offset = ks[0]

    fig, (ax_elbow, ax_sil) = plt.subplots(1, 2, figsize=(11, 4))
    fig.subplots_adjust(wspace=0.35)

    for ax, values, ylabel, title, color in (
        (ax_elbow, inertias, "Inertia (within-cluster SSE)", "Elbow Curve", "#4C72B0"),
        (ax_sil, silhouettes, "Silhouette Score", "Silhouette Score", "#55A868"),
    ):
        ax.plot(ks, values, marker="o", linewidth=2, color=color)
        ax.axvline(
            optimal_k,
            color="#DD4444",
            linestyle="--",
            linewidth=1.4,
            label=f"optimal k={optimal_k}",
        )
        ax.scatter(
            [optimal_k], [values[optimal_k - offset]], color="#DD4444", zorder=5, s=70
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("k")
        ax.set_ylabel(ylabel)
        ax.set_xticks(ks)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("K Selection", fontsize=14, y=1.02)
    fig.tight_layout()
    return fig


# ── 2. PCA Scatter (Phase 2) ──────────────────────────────────────────────────


def plot_pca(
    coords: np.ndarray,  # (N, 2)  — output of get_pca()
    labels: np.ndarray,
    explained_variance: np.ndarray,  # (2,)    — pca.explained_variance_ratio_
) -> Figure:
    k = len(np.unique(labels))
    cmap = plt.get_cmap("tab10" if k <= 10 else "tab20")

    fig, ax = plt.subplots(figsize=(7, 5))

    for cluster_id in sorted(np.unique(labels)):
        mask = labels == cluster_id
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=30,
            alpha=0.75,
            color=cmap(cluster_id / max(k - 1, 1)),
            label=f"Cluster {cluster_id}",
        )

    ax.set_title("PCA Projection", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"PC1 ({explained_variance[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained_variance[1]:.1%} variance)")
    ax.legend(title="Cluster", fontsize=9, title_fontsize=9, loc="best")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


# ── 3. Cluster Profiles Heatmap (Phase 2) ────────────────────────────────────


def plot_cluster_profiles(
    profiles: np.ndarray,  # (K, n_features) — output of get_cluster_profiles()
    feature_names: list[str],
) -> Figure:
    k, n_features = profiles.shape

    fig_w = max(7, n_features * 0.7 + 2)
    fig_h = max(3, k * 0.6 + 1.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(profiles, aspect="auto", cmap="RdYlGn")

    ax.set_xticks(range(n_features))
    ax.set_xticklabels(feature_names, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"Cluster {c}" for c in range(k)], fontsize=9)

    for row in range(k):
        for col in range(n_features):
            val = profiles[row, col]
            text_color = "black" if abs(val) < 1.2 else "white"
            ax.text(
                col,
                row,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=text_color,
            )

    plt.colorbar(im, ax=ax, label="Mean (scaled)", shrink=0.8)
    ax.set_title("Cluster Profiles", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


# ── 4. Cluster Size Distribution (Phase 2) ───────────────────────────────────


def plot_cluster_sizes(cluster_counts: np.ndarray) -> Figure:
    k = len(cluster_counts)
    cmap = plt.get_cmap("tab10" if k <= 10 else "tab20")
    colors = [cmap(i / max(k - 1, 1)) for i in range(k)]

    fig, ax = plt.subplots(figsize=(max(5, k * 0.9 + 2), 4))

    bars = ax.bar(
        [f"Cluster {i}" for i in range(k)],
        cluster_counts,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
    )

    for bar, count in zip(bars, cluster_counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(cluster_counts) * 0.01,
            str(int(count)),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title("Cluster Size Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Points")
    ax.set_ylim(0, max(cluster_counts) * 1.12)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ── Orchestrate ───────────────────────────────────---------------------------


def get_artifacts(
    X: np.ndarray,
    meta: MetaConf,
    feature_names: list[str],
    best_K: int,
    user_km_labels: np.ndarray,
    all_inertias: np.ndarray,
    all_silhouettes: np.ndarray,
    cluster_counts: list[int],
) -> dict[PlotType, Figure]:
    K_user = meta["K_user"]

    coords, variance = get_pca(X)
    cluster_profiles = get_cluster_profiles(K_user, user_km_labels, X)

    fig_elbow_silhouette = plot_elbow_silhouette(all_inertias, all_silhouettes, best_K)
    fig_pca = plot_pca(coords, user_km_labels, variance)
    fig_cluster_profiles = plot_cluster_profiles(cluster_profiles, feature_names)
    fig_cluster_sizes = plot_cluster_sizes(np.array(cluster_counts[K_user - 2]))

    return {
        PlotType.ELBOW_SILHOUETTE: fig_elbow_silhouette,
        PlotType.PCA: fig_pca,
        PlotType.CLUSTER_PROFILES: fig_cluster_profiles,
        PlotType.CLUSTER_SIZES: fig_cluster_sizes,
    }


def save_meta(path: Path, meta: MetaConf | dict) -> None:
    with path.open(mode="w", encoding="utf-8") as f:
        json.dump(meta, f)


def save_figures_and_meta(
    plots: dict[PlotType, Figure], *, run_id: str, best_K: int, meta: MetaConf
) -> None:
    path = Path("data") / run_id
    path.mkdir(parents=True, exist_ok=True)

    extend_meta = {
        **meta,
        "run_id": run_id,
        "best_K": best_K,
        "timestamp": datetime.utcnow().isoformat(),
    }
    extend_meta["ds_type"] = extend_meta["ds_type"].value
    extend_meta["on_missing"] = extend_meta["on_missing"].value

    save_meta(path / "meta.json", extend_meta)

    for plot_type, fig in plots.items():
        plot_path = path / f"{plot_type.value}.png"

        fig.savefig(
            plot_path, dpi=300, bbox_inches="tight", transparent=False, format="png"
        )
        plt.close(fig)
