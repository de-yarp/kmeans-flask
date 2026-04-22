from flask import Blueprint, render_template

from src.app.ingestion.datasets import DatasetGH, DatasetLocal, MissingPolicy

bp = Blueprint("main", __name__)

ALL_DATASETS = [(d.value, d.value.replace("_", " ").title()) for d in DatasetGH] + [
    (d.value, d.value.replace("_", " ").title()) for d in DatasetLocal
]

MISSING_POLICIES = [(p.value, p.value.title()) for p in MissingPolicy]


@bp.route("/")
def index():
    return render_template(
        "index.html",
        datasets=ALL_DATASETS,
        missing_policies=MISSING_POLICIES,
    )
