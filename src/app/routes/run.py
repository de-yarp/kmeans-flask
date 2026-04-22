from __future__ import annotations

import base64
import io
import uuid

import numpy as np
from flask import Blueprint, redirect, render_template, request, session, url_for
from matplotlib.figure import Figure

from src.app.algo.artifacts import MetaConf, plot_elbow_silhouette
from src.app.ingestion.datasets import (
    DatasetGH,
    DatasetLocal,
    MissingPolicy,
    load_dataset,
)
from src.app.orchestration.orchestrators import (
    get_user_kmeans_labels,
    run_kmeans,
    save_artifacts,
)

bp = Blueprint("run", __name__)

K_RANGE = range(2, 11)


def _fig_to_b64(fig: Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _parse_dataset(value: str) -> DatasetGH | DatasetLocal:
    for cls in (DatasetGH, DatasetLocal):
        try:
            return cls(value)
        except ValueError:
            pass
    raise ValueError(f"Unknown dataset: {value}")


@bp.route("/run", methods=["POST"])
def run():
    config: MetaConf = {
        "K_user": 0,  # placeholder — not known yet
        "max_iter": int(request.form["max_iter"]),
        "num_restarts": int(request.form["num_restarts"]),
        "ds_type": _parse_dataset(request.form["dataset"]),
        "on_missing": MissingPolicy(request.form["missing_policy"]),
        "seed": int(request.form["seed"]),
    }

    all_kms, all_inertias, all_silhouettes, cluster_counts = run_kmeans(config)

    best_K_idx = all_silhouettes.argmax()
    best_km = all_kms[best_K_idx]
    optimal_k = best_km.K

    # stash everything needed for save_artifacts in session
    # numpy arrays serialised as nested lists
    session["run_state"] = {
        "config": {
            **config,
            "ds_type": config["ds_type"].value,
            "on_missing": config["on_missing"].value,
        },
        "all_inertias": all_inertias.tolist(),
        "all_silhouettes": all_silhouettes.tolist(),
        "cluster_counts": cluster_counts,
        "optimal_k": optimal_k,
    }

    # Phase 1 plots
    fig_ks = plot_elbow_silhouette(all_inertias, all_silhouettes, optimal_k, K_RANGE)

    return render_template(
        "dashboard_phase1.html",
        plot_ks=_fig_to_b64(fig_ks),
        optimal_k=optimal_k,
        k_range=list(K_RANGE),
    )


@bp.route("/artifacts", methods=["POST"])
def artifacts():
    chosen_k = int(request.form["k"])
    run_id = uuid.uuid4().hex[:8]

    state = session["run_state"]
    config: MetaConf = {
        **state["config"],
        "K_user": chosen_k,
        "ds_type": _parse_dataset(state["config"]["ds_type"]),
        "on_missing": MissingPolicy(state["config"]["on_missing"]),
    }

    all_inertias = np.array(state["all_inertias"])
    all_silhouettes = np.array(state["all_silhouettes"])
    cluster_counts = state["cluster_counts"]

    # get X for PCA — load dataset again (already cached, so fast)
    X, feature_names = load_dataset(
        config["ds_type"], config["on_missing"], config["seed"]
    )

    user_km_labels = get_user_kmeans_labels(
        X, config["K_user"], config["max_iter"], config["num_restarts"], config["seed"]
    )

    save_artifacts(
        X=X,
        meta=config,
        feature_names=feature_names,
        best_K=state["optimal_k"],
        user_km_labels=user_km_labels,
        all_inertias=all_inertias,
        all_silhouettes=all_silhouettes,
        cluster_counts=cluster_counts,
        run_id=run_id,
    )

    return redirect(url_for("history.dashboard", run_id=run_id))
