# Cluster Lab

An interactive K-means clustering explorer built with Flask. Select a dataset, tune parameters, and explore cluster structure through elbow curves, silhouette scores, PCA projections, and cluster profiles — all in the browser.

---

## Features

- **K-means from scratch** — numpy implementation with k-means++ initialization, configurable restarts, and convergence detection
- **Automatic k selection** — runs k=2..10, marks optimal k via silhouette score
- **Two-phase dashboard** — review elbow/silhouette plots first, confirm or override k, then generate artifacts
- **Persistent run history** — every finalized run saved to `data/{run_id}/` with plots and metadata
- **5 curated datasets** — covering real-world structure, natural clusters, and K-means failure modes
- **Dark theme** — throughout the UI and generated plots

---

## Datasets

| Dataset | Description |
|---|---|
| Seeds | Wheat kernel geometry — 3 natural clusters (UCI) |
| Mall Customers | Age, income, spending score — ~200 customers |
| Wine Quality | Physicochemical properties — good cluster structure |
| Country Indicators | GDP, life expectancy, child mortality, fertility rate — ~170 countries |
| Two Moons | Synthetic, non-convex — demonstrates K-means limitations |

---

## Setup

**Requirements:** Python 3.12+, [uv](https://github.com/astral-sh/uv)

```bash
git clone https://github.com/de-yarp/kmeans-flask
cd kmeans-flask
uv sync
```

---

## Running

```bash
uv run python src/app/routes/entry_run.py
```

The app opens in your default browser automatically at `http://localhost:5001`.

---

## Project Structure

```
src/app/
├── algo/
│   ├── k_means.py          # KMeans class — fit, k-means++ init, inertia
│   ├── metrics.py          # Silhouette score, cluster profiles, PCA
│   ├── artifacts.py        # Plot functions + save_artifacts orchestrator
│   └── style.mplstyle      # Matplotlib dark theme
├── ingestion/
│   ├── datasets.py         # Dataset enums, loaders, CSV cache
│   └── request_core.py     # World Bank API fetcher (tenacity retry)
├── orchestration/
│   └── orchestrators.py    # run_kmeans, save_artifacts, get_user_kmeans_labels
├── routes/
│   ├── main.py             # Index page
│   ├── run.py              # /run and /artifacts endpoints
│   ├── history.py          # /history and /run/<run_id> endpoints
│   └── entry_run.py        # App entry point
├── templates/              # Jinja2 HTML templates
├── static/
│   └── style.css           # UI stylesheet
└── __init__.py             # App factory
data/
├── datasets/               # Cached CSVs (created on first run)
└── {run_id}/               # Saved run artifacts
    ├── elbow_silhouette.png
    ├── pca.png
    ├── cluster_profiles.png
    ├── cluster_sizes.png
    └── meta.json
```

---

## Configuration

Each run accepts:

| Parameter | Description |
|---|---|
| Dataset | One of the 5 curated datasets |
| Max iterations | K-means convergence cutoff |
| Restarts | Number of independent runs (best inertia kept) |
| Missing values | Drop rows or fill with column mean |
| Seed | Random seed for reproducibility |

---

## Tech Stack

- **Flask** — web framework
- **NumPy / Pandas** — data handling and K-means implementation
- **Matplotlib** — plot generation
- **scikit-learn** — StandardScaler and PCA only
- **requests + tenacity** — dataset fetching with retry
- **uv** — package management
