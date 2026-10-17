"""Exploratory clustering of three continuous labels, separately per split."""

import csv
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cluster_labels(labels, split, output_dir, max_clusters=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values = np.asarray(labels[:, :3], dtype=np.float64)
    finite = np.isfinite(values).all(axis=1)
    source_rows = np.flatnonzero(finite)
    values = values[finite]
    limit = min(max_clusters, len(values) - 1, len(np.unique(values, axis=0)))
    if limit < 2:
        raise ValueError(f"{split}: insufficient distinct finite rows for clustering")
    # Fit independently for each split so no split influences the other.
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    subset = np.random.default_rng(42).choice(len(values), min(3000, len(values)), replace=False)
    scores, models = [], {}
    for k in range(1, limit + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(scaled)
        sampled_labels = model.labels_[subset]
        distinct = len(np.unique(sampled_labels))
        silhouette = (silhouette_score(scaled[subset], sampled_labels)
                      if 1 < distinct < len(subset) else np.nan)
        scores.append(dict(k=k, inertia=model.inertia_, silhouette=silhouette))
        models[k] = model
        print(f"{split}: k={k}, silhouette={silhouette:.4f}", flush=True)

    candidates = [row for row in scores if np.isfinite(row["silhouette"])]
    if not candidates:
        raise ValueError(f"{split}: no candidate has a valid silhouette score")
    best = max(candidates, key=lambda row: row["silhouette"])
    model = models[best["k"]]
    # Number clusters in ascending order of their column-0 center.
    centers = scaler.inverse_transform(model.cluster_centers_)
    order = np.argsort(centers[:, 0])
    mapping = np.empty(len(order), dtype=int)
    mapping[order] = np.arange(len(order))
    assignments = mapping[model.labels_]
    stability = []
    for seed in (7, 21, 99):
        alternative = KMeans(n_clusters=best["k"], n_init=10, random_state=seed).fit(scaled)
        stability.append(adjusted_rand_score(model.labels_, alternative.labels_))

    summary = []
    for cluster in range(best["k"]):
        members = values[assignments == cluster]
        row = dict(cluster=cluster, count=len(members), percent=100 * len(members) / len(values))
        for col in range(3):
            for name, function in (("mean", np.mean), ("median", np.median),
                                   ("min", np.min), ("max", np.max), ("std", np.std)):
                row[f"column_{col}_{name}"] = function(members[:, col])
        summary.append(row)
    write_csv(output_dir / f"{split}_cluster_scores.csv", scores)
    write_csv(output_dir / f"{split}_cluster_summary.csv", summary)
    # -1 preserves original row alignment for any excluded nonfinite rows.
    full_labels = np.full(len(labels), -1, dtype=int)
    full_labels[source_rows] = assignments
    np.save(output_dir / f"{split}_cluster_labels.npy", full_labels)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, (a, b) in zip(axes, ((0, 1), (0, 2), (1, 2))):
        for cluster in range(best["k"]):
            selected = subset[assignments[subset] == cluster]
            ax.scatter(values[selected, a], values[selected, b], s=5, alpha=0.35,
                       label=f"Group {cluster}")
        ax.set(xlabel=f"Column {a}", ylabel=f"Column {b}")
    axes[-1].legend(markerscale=3)
    fig.suptitle(f"{split}: k={best['k']}, silhouette={best['silhouette']:.3f} (sampled rows)")
    fig.savefig(output_dir / f"{split}_clusters.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot([r["k"] for r in scores], [r["inertia"] for r in scores], "o-")
    axes[0].set(xlabel="Number of clusters", ylabel="Inertia", title="Elbow diagnostic")
    axes[1].plot([r["k"] for r in scores], [r["silhouette"] for r in scores], "o-")
    axes[1].set(xlabel="Number of clusters", ylabel="Silhouette", title="Higher is better")
    fig.savefig(output_dir / f"{split}_cluster_selection.png", dpi=160)
    plt.close(fig)

    report = (f"{split}: selected k={best['k']} among k=2..{limit}; "
              f"silhouette={best['silhouette']:.4f}.\n"
              f"Random-initialization stability (ARI): {stability}\n"
              f"Finite rows: {len(values)}; excluded rows: {len(labels) - len(values)}.\n"
              "Method: independent standardization; KMeans with 10 initializations; "
              "silhouette on a fixed random sample of at most 3000 rows.\n"
              "Cluster count is an exploratory partition, not a proven number of natural classes.\n"
              "Silhouette does not evaluate k=1; a continuous population can still be partitioned.\n"
              "Cluster IDs are local to each split and are not matched physical classes.\n"
              "Test clustering is exploratory; for predictive evaluation fit the scaler and "
              "clustering model only on train, then apply them to test.\n")
    (output_dir / f"{split}_clustering.txt").write_text(report, encoding="utf-8")
    print(report, flush=True)
    for row in summary:
        print(f"  Group {row['cluster']}: n={row['count']} ({row['percent']:.1f}%), "
              f"means={[round(row[f'column_{col}_mean'], 4) for col in range(3)]}")
    return summary
