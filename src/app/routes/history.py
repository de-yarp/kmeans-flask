from __future__ import annotations

import json
from pathlib import Path

from flask import Blueprint, abort, render_template

bp = Blueprint("history", __name__)

DATA_DIR = Path("data")


@bp.route("/history")
def history():
    runs = []
    for meta_path in sorted(DATA_DIR.glob("*/meta.json"), reverse=True):
        with open(meta_path) as f:
            runs.append(json.load(f))
    return render_template("history.html", runs=runs)


@bp.route("/run/<run_id>")
def dashboard(run_id: str):
    run_dir = DATA_DIR / run_id
    meta_path = run_dir / "meta.json"

    if not meta_path.exists():
        abort(404)

    with open(meta_path) as f:
        meta = json.load(f)

    def img(name: str) -> str:
        return f"/data/{run_id}/{name}.png"

    return render_template(
        "dashboard_phase2.html",
        meta=meta,
        plot_pca=img("pca"),
        plot_profiles=img("cluster_profiles"),
        plot_sizes=img("cluster_sizes"),
        plot_ks=img("elbow_silhouette"),
    )
