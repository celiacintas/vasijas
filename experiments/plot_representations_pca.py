"""Plot PCA of visual encoder and projector representations colored by culture.

Adapted from IBM/personas-llms-analysis generate_PCA_directions —
replaces positive/negative direction labels with cultural artifact labels.
"""

import argparse
import collections
import pickle
from pathlib import Path
from textwrap import wrap

import csv
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline


def load_representations(pkl_path):
    """Load representations.pkl, skip if truncated/corrupt."""
    try:
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"  Warning: could not load {pkl_path}: {e}")
        return None


CULTURE_LABEL_MAP = {
    "iberian": "Iberian",
    "predynastic-egyptian": "Predynastic Egyptian",
    "kushite": "Kushite",
    "andean": "Andean",
    "east african": "East African",
    "west african": "West African",
}

EXCLUDED_CULTURES = {"iberian"}


def format_culture(culture):
    """Return title-cased culture label."""
    return CULTURE_LABEL_MAP.get(culture.lower(), culture.title())


def build_culture_palette(labels):
    """Build a fixed, deterministic culture -> color mapping shared across plots."""
    unique_labels = sorted(set(labels))
    palette = sns.color_palette("tab10", len(unique_labels))
    return {lab: color for lab, color in zip(unique_labels, palette)}


def pool_representations(reps_dict, component="vision_encoder"):
    """Mean-pool over token dimension for each image, return (arrays, cultures, filenames)."""
    vectors = []
    cultures = []
    filenames = []
    for fname, entry in reps_dict.items():
        culture = entry.get("culture", "unknown")
        if culture.lower() in EXCLUDED_CULTURES:
            continue
        tensor = entry.get(component)
        if tensor is None:
            continue
        arr = tensor.float().cpu().numpy()
        # shape: [1, n_tokens, hidden_dim] or [n_tokens, hidden_dim]
        if arr.ndim == 3:
            arr = arr[0]  # drop batch dim
        pooled = arr.mean(axis=0)  # [hidden_dim]
        vectors.append(pooled)
        cultures.append(format_culture(culture))
        filenames.append(fname)
    return np.array(vectors), cultures, filenames


def compute_cluster_metrics(X, labels):
    """Compute clustering metrics for each cultural cluster.

    Returns (per_cluster_rows, summary) where per_cluster_rows is a list of dicts
    with intra/inter-cluster Euclidean distances per culture, and summary holds
    global Silhouette and Davies-Bouldin scores.
    """
    unique_labels = sorted(set(labels))
    centroids = {}
    for lab in unique_labels:
        idx = [i for i, label in enumerate(labels) if label == lab]
        centroids[lab] = X[idx].mean(axis=0)

    per_cluster = []
    for lab in unique_labels:
        idx = [i for i, label in enumerate(labels) if label == lab]
        pts = X[idx]
        # intra-cluster: mean pairwise euclidean distance within the cluster
        if len(pts) > 1:
            intra_mean = float(pdist(pts, metric="euclidean").mean())
        else:
            intra_mean = 0.0
        # inter-cluster: mean distance from this cluster's centroid to others
        other_centroids = np.array([centroids[o] for o in unique_labels if o != lab])
        inter_mean = float(cdist(centroids[lab][None, :], other_centroids).mean())
        per_cluster.append(
            {
                "culture": lab,
                "n_samples": len(pts),
                "intra_cluster_mean_euclidean": intra_mean,
                "inter_cluster_mean_euclidean": inter_mean,
            }
        )

    # centroid-to-centroid pairwise distances
    centroid_matrix = np.array([centroids[lab] for lab in unique_labels])
    centroid_dist = squareform(pdist(centroid_matrix, metric="euclidean"))
    pairwise = []
    for (i, a), (j, b) in itertools.combinations(list(enumerate(unique_labels)), 2):
        pairwise.append(
            {
                "culture_a": a,
                "culture_b": b,
                "centroid_euclidean": float(centroid_dist[i, j]),
            }
        )

    summary = {
        "silhouette_score": float(silhouette_score(X, labels)),
        "davies_bouldin_score": float(davies_bouldin_score(X, labels)),
        "n_clusters": len(unique_labels),
        "n_samples": len(X),
    }
    return per_cluster, pairwise, summary


def bootstrap_cluster_metrics(X, labels, n_bootstrap=1000, random_state=0):
    """Bootstrap cluster metrics by resampling representations within each culture.

    Returns a dict with mean/std for silhouette, davies_bouldin, and mean
    intra/inter-cluster Euclidean distances across bootstrap samples.
    """
    rng = np.random.default_rng(random_state)
    labels = np.asarray(labels)
    unique_labels = sorted(set(labels))
    label_indices = {lab: np.where(labels == lab)[0] for lab in unique_labels}

    keys = [
        "silhouette_score",
        "davies_bouldin_score",
        "intra_cluster_mean_euclidean",
        "inter_cluster_mean_euclidean",
    ]
    samples = {k: [] for k in keys}

    for _ in range(n_bootstrap):
        boot_idx = []
        boot_labels = []
        for lab in unique_labels:
            idx = label_indices[lab]
            sampled = rng.choice(idx, size=len(idx), replace=True)
            boot_idx.append(sampled)
            boot_labels.extend([lab] * len(sampled))
        boot_idx = np.concatenate(boot_idx)
        Xb = X[boot_idx]
        yb = boot_labels

        # skip degenerate resamples (should not happen with stratified resampling)
        if len(set(yb)) < 2:
            continue
        try:
            sil = float(silhouette_score(Xb, yb))
            db = float(davies_bouldin_score(Xb, yb))
        except ValueError:
            continue

        # intra/inter means across cultures
        intra_vals = []
        inter_vals = []
        centroids = {}
        for lab in unique_labels:
            pts = Xb[np.array([i for i, lbl in enumerate(yb) if lbl == lab])]
            centroids[lab] = pts.mean(axis=0)
            if len(pts) > 1:
                intra_vals.append(float(pdist(pts, metric="euclidean").mean()))
            else:
                intra_vals.append(0.0)
        for lab in unique_labels:
            others = np.array([centroids[o] for o in unique_labels if o != lab])
            inter_vals.append(float(cdist(centroids[lab][None, :], others).mean()))

        samples["silhouette_score"].append(sil)
        samples["davies_bouldin_score"].append(db)
        samples["intra_cluster_mean_euclidean"].append(float(np.mean(intra_vals)))
        samples["inter_cluster_mean_euclidean"].append(float(np.mean(inter_vals)))

    out = {}
    for k in keys:
        vals = np.array(samples[k], dtype=float)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    out["n_bootstrap"] = int(len(samples[keys[0]]))
    return out


def build_layers_dict(data, components=("vision_encoder", "projector")):
    """Build { (component, culture): [pooled_embedding_arrays] } from reps dict."""
    layers = collections.defaultdict(list)
    for entry in data.values():
        culture = entry.get("culture", "unknown")
        if culture.lower() in EXCLUDED_CULTURES:
            continue
        label = format_culture(culture)
        for component in components:
            tensor = entry.get(component)
            if tensor is None:
                continue
            arr = tensor.float().cpu().numpy()
            if arr.ndim == 3:
                arr = arr[0]  # drop batch dim
            layers[(component, label)].append(arr.mean(axis=0))
    return dict(layers)


def get_embedding_vectors(layers, layer_ix, dims):
    """Prep features X and numeric labels y for a given component from embeddings."""
    print(f"  embeddings from component: {layer_ix}")
    layer_ = list()
    for d in dims.keys():
        for i in range(len(layers[(layer_ix, d)])):
            layer_.extend(
                [np.append(layers[(layer_ix, d)][i].reshape(1, -1), np.array(dims[d]))],
            )

    X_ = pd.DataFrame(layer_)
    X = X_[X_.columns[:-1]]
    y = X_[X_.columns[-1]]

    return X, y


def get_scores_classifier_layers(layers, layer_idxs, dims, n_pcs=4):
    """Grid-search ExtraTrees per component/feature-set, then report CV scores.

    Compares full pooled vectors vs first n PCA components as inputs.

    Returns (metrics, best_params) where metrics maps (component, feature_set) to
    [prec_mean, prec_std, f1_mean, f1_std, acc_mean, acc_std] and best_params
    maps the same key to best hyperparameters found.
    """
    scores_m = ["precision_weighted", "f1_weighted", "accuracy"]
    base_grid = {
        "n_estimators": [40, 100, 200],
        "max_depth": [None, 10, 30],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", "log2"],
    }
    metrics = collections.defaultdict(list)
    best_params = {}
    for layer in layer_idxs:
        X, y = get_embedding_vectors(layers, layer, dims)
        n_pcs_eff = min(n_pcs, X.shape[0], X.shape[1])
        feature_sets = [
            ("full", None),
            (f"pca_{n_pcs_eff}", n_pcs_eff),
        ]
        for feat_name, pca_n in feature_sets:
            if pca_n is None:
                estimator = ExtraTreesClassifier(random_state=0)
                param_grid = base_grid
            else:
                estimator = Pipeline(
                    [
                        ("pca", PCA(n_components=pca_n)),
                        ("clf", ExtraTreesClassifier(random_state=0)),
                    ]
                )
                param_grid = {f"clf__{k}": v for k, v in base_grid.items()}
            search = GridSearchCV(
                estimator,
                param_grid,
                cv=5,
                scoring="f1_weighted",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X, y)
            key = (layer, feat_name)
            clean_params = {
                k.replace("clf__", ""): v for k, v in search.best_params_.items()
            }
            best_params[key] = clean_params
            print(f"  Best params for {layer} [{feat_name}]: {clean_params}")
            best_est = search.best_estimator_
            for s in scores_m:
                scores = cross_val_score(best_est, X, y, cv=10, scoring=s)
                metrics[key].extend([scores.mean(), scores.std()])
    return metrics, best_params


def plot_cls_layers(
    metrics,
    layer_idxs,
    dims,
    dir_output="./output",
    model_name="",
):
    """Plot heatmap of classifier metrics per component/feature-set."""
    metrics_df = pd.DataFrame(
        {
            f"{layer} ({feat})": [v[i] for i in (0, 2, 4)]
            for (layer, feat), v in metrics.items()
        }
    )
    metrics_df.index = ["precision_weighted", "f1_weighted", "accuracy"]
    metrics_df.columns = [str(i).replace("_", " ").title() for i in metrics_df.columns]
    plt.title(
        "\n".join(
            wrap(
                "{} representations as predictors for {}".format(
                    model_name,
                    list(dims.keys()),
                ),
            ),
        ),
    )
    sns.heatmap(
        metrics_df,
        cmap=sns.color_palette("tab10", 3),
        linewidths=0.5,
        annot=True,
    )
    plt.tight_layout()
    save_path = "{}/fig_cls_metrics_{}.png".format(dir_output, model_name)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def plot_pca_pairgrid(X, labels, title, save_path, n_components=4, palette=None):
    """PCA + PairGrid: PC0 on y-axis, all PCs on x-axis, colored by culture."""
    pca = PCA(n_components=n_components)
    X_r = pca.fit_transform(X)

    df = pd.DataFrame(X_r, columns=[f"PC{i}" for i in range(n_components)])
    df["Pottery Attribution Origin"] = labels

    g = sns.PairGrid(
        df,
        hue="Pottery Attribution Origin",
        y_vars=["PC0"],
        x_vars=df.columns.values[:-1],
        palette=palette,
    )
    g.map_diag(sns.histplot, multiple="stack", element="step", palette=palette)
    g.map_upper(sns.kdeplot, alpha=0.6, palette=palette)
    g.map_offdiag(sns.scatterplot, alpha=0.4, s=15, palette=palette)
    g.add_legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)

    plt.suptitle(title, y=1.02, fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def plot_pca_scatter(X, labels, title, save_path, palette=None):
    """2D PCA scatter plot, all cultures on one figure."""
    pca = PCA(n_components=2)
    X_r = pca.fit_transform(X)

    df = pd.DataFrame(
        {"PC0": X_r[:, 0], "PC1": X_r[:, 1], "Pottery Attribution Origin": labels}
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    for culture in sorted(df["Pottery Attribution Origin"].unique()):
        mask = df["Pottery Attribution Origin"] == culture
        ax.scatter(
            df.loc[mask, "PC0"],
            df.loc[mask, "PC1"],
            label=culture,
            alpha=0.5,
            s=15,
            color=palette[culture],
        )

    explained = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC0 ({explained[0]:.1f}%)")
    ax.set_ylabel(f"PC1 ({explained[1]:.1f}%)")
    ax.set_title(title)
    ax.legend(fontsize=7, markerscale=2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot PCA of vision encoder / projector representations by culture."
    )
    parser.add_argument(
        "--representations-dir",
        type=Path,
        default=Path("server_runs/representations_option_prompt"),
        help="Directory containing <ModelName>/representations.pkl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("server_runs/pca_plots"),
        help="Output directory for plots",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of model directories to process (default: all)",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=4,
        help="Number of PCA components for PairGrid (default: 4)",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap resamples for cluster metric uncertainty (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for bootstrapping (default: 0)",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    per_cluster_rows = []
    pairwise_rows = []
    cls_summary_rows = []

    model_dirs = sorted(args.representations_dir.iterdir())
    if args.models:
        model_dirs = [d for d in model_dirs if d.name in args.models]

    for model_dir in model_dirs:
        pkl = model_dir / "representations.pkl"
        if not pkl.exists():
            print(f"Skipping {model_dir.name}: no representations.pkl")
            continue

        model_name = model_dir.name
        print(f"\n{'=' * 60}")
        print(f"  {model_name}")
        print(f"{'=' * 60}")

        data = load_representations(pkl)
        if data is None or len(data) == 0:
            continue

        out = args.output_dir / model_name
        out.mkdir(parents=True, exist_ok=True)

        for component in ("vision_encoder", "projector"):
            print(f"\n  --- {component} ---")
            X, cultures, filenames = pool_representations(data, component)
            if len(X) == 0:
                print(f"  No {component} data found, skipping")
                continue

            print(f"  Shapes: X={X.shape}, cultures={len(set(cultures))} classes")

            per_cluster, pairwise, metrics = compute_cluster_metrics(X, cultures)
            intra_mean = float(
                np.mean([r["intra_cluster_mean_euclidean"] for r in per_cluster])
            )
            inter_mean = float(
                np.mean([r["inter_cluster_mean_euclidean"] for r in per_cluster])
            )
            metrics["intra_cluster_mean_euclidean"] = intra_mean
            metrics["inter_cluster_mean_euclidean"] = inter_mean

            boot = bootstrap_cluster_metrics(
                X, cultures, n_bootstrap=args.bootstrap, random_state=args.seed
            )
            metrics.update(boot)
            print(
                f"  Silhouette: {metrics['silhouette_score_mean']:.4f} ± {metrics['silhouette_score_std']:.4f}  "
                f"Davies-Bouldin: {metrics['davies_bouldin_score_mean']:.4f} ± {metrics['davies_bouldin_score_std']:.4f}  "
                f"Intra: {metrics['intra_cluster_mean_euclidean_mean']:.4f} ± {metrics['intra_cluster_mean_euclidean_std']:.4f}  "
                f"Inter: {metrics['inter_cluster_mean_euclidean_mean']:.4f} ± {metrics['inter_cluster_mean_euclidean_std']:.4f}"
                f"  (n_bootstrap={metrics['n_bootstrap']})"
            )
            for row in per_cluster:
                print(
                    f"    {row['culture']:<22} n={row['n_samples']:>3}  "
                    f"intra={row['intra_cluster_mean_euclidean']:.4f}  "
                    f"inter={row['inter_cluster_mean_euclidean']:.4f}"
                )

            summary_rows.append(
                {"model": model_name, "component": component, **metrics}
            )
            for row in per_cluster:
                per_cluster_rows.append(
                    {"model": model_name, "component": component, **row}
                )
            for row in pairwise:
                pairwise_rows.append(
                    {"model": model_name, "component": component, **row}
                )

            title_pair = (
                f"{model_name} {component.replace('_', ' ').title()}\n"
                f"Hidden dim {X.shape[1]} | {X.shape[0]} images"
            )
            palette = build_culture_palette(cultures)
            plot_pca_pairgrid(
                X,
                cultures,
                title_pair,
                out / f"pca_pairgrid_{component}.png",
                n_components=args.components,
                palette=palette,
            )

            title_scatter = (
                f"{model_name} {component.replace('_', ' ').title()} — PCA 2D\n"
                f"{X.shape[0]} images, {len(set(cultures))} cultures"
            )
            plot_pca_scatter(
                X,
                cultures,
                title_scatter,
                out / f"pca_scatter_{component}.png",
                palette=palette,
            )

        # CLS analysis: cross-validated classifier per component to see
        # whether the projector or vision encoder carries the culture signal.
        print("\n  --- cls layers (vision_encoder vs projector) ---")
        components = ("vision_encoder", "projector")
        layers = build_layers_dict(data, components)
        if not layers:
            print("  No cls data found, skipping")
            continue
        labels = sorted({label for (_, label) in layers})
        dims = {lab: i for i, lab in enumerate(labels)}
        print(
            f"  Cultures: {labels}, n_total samples: {sum(len(v) for v in layers.values())}"
        )
        cls_metrics, best_params = get_scores_classifier_layers(
            layers, components, dims, n_pcs=args.components
        )
        for (comp, feat_name), vals in cls_metrics.items():
            prec, prec_std, f1, f1_std, acc, acc_std = vals
            print(
                f"  {comp:<16} [{feat_name:<6}] precision={prec:.4f}±{prec_std:.4f}  "
                f"f1={f1:.4f}±{f1_std:.4f}  accuracy={acc:.4f}±{acc_std:.4f}"
            )
            row = {
                "model": model_name,
                "component": comp,
                "feature_set": feat_name,
                "precision_weighted": prec,
                "precision_weighted_std": prec_std,
                "f1_weighted": f1,
                "f1_weighted_std": f1_std,
                "accuracy": acc,
                "accuracy_std": acc_std,
            }
            row.update(
                {
                    f"best_{k}": v
                    for k, v in best_params.get((comp, feat_name), {}).items()
                }
            )
            cls_summary_rows.append(row)
        if cls_metrics:
            plot_cls_layers(
                cls_metrics,
                components,
                dims,
                dir_output=str(out),
                model_name=model_name,
            )

    # Export all metrics to CSV
    def _write_csv(path, rows):
        if not rows:
            return
        fieldnames = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    fieldnames.append(k)
                    seen.add(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Wrote {len(rows)} rows to {path}")

    def _tex_escape(s):
        return str(s).replace("_", r"\_")

    def _write_cls_metrics_tex(path, rows):
        if not rows:
            return
        tex = [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lllccc}",
            r"\toprule",
            r"Model & Component & Features & Precision & F1 & Accuracy \\",
            r"\midrule",
        ]
        for i, r in enumerate(rows):
            tex.append(
                f"{_tex_escape(r['model'])} & {_tex_escape(r['component'])} & {_tex_escape(r.get('feature_set', 'full'))} "
                f"& {r['precision_weighted']:.3f} $\\pm$ {r['precision_weighted_std']:.3f} "
                f"& {r['f1_weighted']:.3f} $\\pm$ {r['f1_weighted_std']:.3f} "
                f"& {r['accuracy']:.3f} $\\pm$ {r['accuracy_std']:.3f} \\\\"
            )
            if i < len(rows) - 1 and rows[i + 1]["model"] != r["model"]:
                tex.append(r"\midrule")
        tex += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Cross-validated ExtraTrees metrics (10-fold CV, grid-searched) comparing full vectors vs first $n$ PCA components.}",
            r"\label{tab:cls-metrics}",
            r"\end{table}",
        ]
        path.write_text("\n".join(tex), encoding="utf-8")
        print(f"  LaTeX table → {path}")

    def _fmt_pm(row, key, decimals=3):
        mean_k = f"{key}_mean"
        std_k = f"{key}_std"
        if mean_k in row and std_k in row:
            return f"{row[mean_k]:.{decimals}f} $\\pm$ {row[std_k]:.{decimals}f}"
        return f"{row[key]:.{decimals}f}"

    def _write_cluster_metrics_tex(path, rows):
        if not rows:
            return
        has_boot = any("silhouette_score_mean" in r for r in rows)
        tex = [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{llcccc}",
            r"\toprule",
            r"Model & Component & Silhouette $\uparrow$ & Davies-Bouldin $\downarrow$ & Intra $\downarrow$ & Inter $\uparrow$ \\",
            r"\midrule",
        ]
        for i, r in enumerate(rows):
            tex.append(
                f"{_tex_escape(r['model'])} & {_tex_escape(r['component'])} "
                f"& {_fmt_pm(r, 'silhouette_score')} "
                f"& {_fmt_pm(r, 'davies_bouldin_score')} "
                f"& {_fmt_pm(r, 'intra_cluster_mean_euclidean')} "
                f"& {_fmt_pm(r, 'inter_cluster_mean_euclidean')} \\\\"
            )
            if i < len(rows) - 1 and rows[i + 1]["model"] != r["model"]:
                tex.append(r"\midrule")
        caption = "Cluster metrics across culture classes (mean $\\pm$ std"
        if has_boot:
            n_boot = rows[0].get("n_bootstrap", "N")
            caption += f", {n_boot} bootstrap resamples stratified by culture"
        caption += ")."
        tex += [
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{{caption}}}",
            r"\label{tab:cluster-metrics}",
            r"\end{table}",
        ]
        path.write_text("\n".join(tex), encoding="utf-8")
        print(f"  LaTeX table → {path}")

    _write_csv(args.output_dir / "cluster_metrics.csv", per_cluster_rows)
    _write_csv(args.output_dir / "centroid_distances.csv", pairwise_rows)
    _write_csv(args.output_dir / "summary_scores.csv", summary_rows)
    _write_csv(args.output_dir / "cls_metrics.csv", cls_summary_rows)
    _write_cls_metrics_tex(args.output_dir / "cls_metrics_table.tex", cls_summary_rows)
    _write_cluster_metrics_tex(
        args.output_dir / "cluster_metrics_table.tex", summary_rows
    )

    print(f"\nDone. Plots and CSVs saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
