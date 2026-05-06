"""K-means clustering of connectivity matrices and per-subject state metrics.

Outputs (under STATES_DIR):
    state_metrics.csv               long-format metrics across all bands/conditions
    centroids_{band}_{cond}.csv     stacked cluster centroids (n_clusters * P rows)

Per-subject metrics:
    coverage_k                      fraction of windows assigned to state k
    avg_dwell_s_k                   mean continuous dwell time in state k (seconds)
    transition_rate_per_min         number of state switches per minute
"""
from __future__ import annotations
from pathlib import Path
import bct
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def _state_metrics(labels: np.ndarray, n_clusters: int, step_s: float, win_sec: float):
    n = len(labels)
    if n == 0:
        return np.zeros(n_clusters), np.zeros(n_clusters), 0.0

    # Coverage
    coverage = np.bincount(labels, minlength=n_clusters) / n

    # Find blocks of consecutive states
    cuts    = np.flatnonzero(np.diff(labels)) + 1
    starts  = np.concatenate([[0], cuts])
    lengths = np.diff(np.concatenate([starts, [n]]))
    states  = labels[starts]

    # Calculate exact duration in seconds for each block (matches Script 2 logic)
    run_durations = (lengths - 1) * step_s + win_sec

    # Sum durations and count visits per cluster
    dwell_sum = np.zeros(n_clusters)
    counts    = np.zeros(n_clusters, dtype=int)
    np.add.at(dwell_sum, states, run_durations)
    np.add.at(counts,    states, 1)
    
    # Calculate average dwell time
    avg_dwell = np.where(counts > 0, dwell_sum / counts, 0.0)

    # Calculate exact total duration in minutes (matches Script 2 logic)
    duration_min = ((n - 1) * step_s + win_sec) / 60.0
    tr_per_min   = len(cuts) / duration_min if duration_min > 0 else 0.0
    
    return coverage, avg_dwell, tr_per_min


def _subject_id(stem: str) -> str:
    return stem.split("_rj_")[0]


def _load_parcel_names(src_dir: Path, n_parcels: int) -> list[str]:
    names_file = src_dir / "parcel_names.txt"
    if names_file.exists():
        names = names_file.read_text().splitlines()
        if len(names) == n_parcels:
            return names
    return [f"p{i+1}" for i in range(n_parcels)]


def compute_states(ciplv_dir: Path, out_dir: Path, src_dir: Path,
                   bands, conditions, *,
                   n_clusters: int, threshold: float,
                   win_sec: float, ovl_sec: float,
                   random_state: int = 0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    step_s = win_sec - ovl_sec
    rows: list[dict] = []

    for band in bands:
        for cond in conditions:
            files = sorted((ciplv_dir / band / cond).glob("*_ciPLV_norm.npy"))
            if not files:
                continue

            X, owners = [], []
            for f in files:
                mats = np.load(f)
                for m in mats:
                    X.append(bct.threshold_proportional(m, threshold, copy=True).flatten())
                owners.append((_subject_id(f.stem), len(mats)))
            X = np.asarray(X, dtype=np.float32)

            scaler = StandardScaler()
            km = KMeans(n_clusters=n_clusters, n_init=10,
                        random_state=random_state).fit(scaler.fit_transform(X))
            centroids = scaler.inverse_transform(km.cluster_centers_)
            P = int(np.sqrt(centroids.shape[1]))
            names = _load_parcel_names(src_dir, P)

            mi = pd.MultiIndex.from_product(
                [range(1, n_clusters + 1), names], names=["cluster", "parcel"]
            )
            cent_df = pd.DataFrame(
                np.vstack([centroids[k].reshape(P, P) for k in range(n_clusters)]),
                index=mi, columns=names,
            )
            cent_df.to_csv(out_dir / f"centroids_{band}_{cond}.csv", sep=";")

            cursor = 0
            for subj, count in owners:
                # Pass win_sec to calculate exact times
                cov, dwell, tr = _state_metrics(
                    km.labels_[cursor:cursor + count], n_clusters, step_s, win_sec
                )
                cursor += count
                row = {"subject": subj, "band": band, "condition": cond,
                       "transition_rate_per_min": tr}
                for k in range(n_clusters):
                    row[f"coverage_{k+1}"]    = cov[k]
                    row[f"avg_dwell_s_{k+1}"] = dwell[k]
                rows.append(row)

    pd.DataFrame(rows).to_csv(out_dir / "state_metrics.csv", sep=";", index=False)