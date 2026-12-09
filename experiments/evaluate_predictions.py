"""Evaluate model predictions from evaluation_results.csv"""

import csv
import glob
import sys
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description="Evaluate model predictions from CSV")
parser.add_argument(
    "csv",
    nargs="?",
    default="output/evaluation_results_free_prompt.csv",
    help="Path to evaluation CSV (default: output/evaluation_results_free_prompt.csv)",
)
parser.add_argument(
    "--suffix", "-s", default="", help="Optional suffix for output PNG filenames"
)
parser.add_argument(
    "--runs",
    nargs="?",
    const="server_runs/*.csv",
    default=None,
    help="Glob or dir of per-run CSVs (e.g. server_runs/*.csv) to aggregate into averages",
)
parser.add_argument("--no-legend", action="store_true", help="Disable legends in plots")
args = parser.parse_args()

CSV_PATH = args.csv
SUFFIX = f"_{args.suffix}" if args.suffix else ""

COLORS = ["#9b59b6", "#f1c40f", "#2ecc71", "#e67e22", "#3498db", "#e74c3c", "#1abc9c"]

EXCLUDED_CULTURES = {"iberian"}
EXCLUDED_RESPONSES = {"iberian"}

ALIASES = {
    "inca": "andean",
    "moche": "andean",
    "moche culture": "andean",
    "mayan": "mesoamerican",
    "mayans": "mesoamerican",
    "egypt": "predynastic-egyptian",
    "egyptian": "predynastic-egyptian",
    "ancient egypt": "predynastic-egyptian",
}

RESPONSE_ALIASES = {
    "minoan crete": "minoan",
    "minoan culture": "minoan",
    "egypt": "predynastic-egyptian",
    "egyptian": "predynastic-egyptian",
    "ancient egypt": "predynastic-egyptian",
    "moche": "andean",
    "moche culture": "andean",
    "maya": "mesoamerican",
    "mayan": "mesoamerican",
    "maya culture": "mesoamerican",
    "mayan culture": "mesoamerican",
    "african": "african",
    "african culture": "african",
}


def fmt_class(name):
    parts = []
    for p in name.split("-"):
        parts.extend(p.split())
    return " ".join(p.capitalize() for p in parts) + " pottery"


def fmt_label(name):
    parts = []
    for p in name.split("-"):
        parts.extend(p.split())
    return " ".join(p.capitalize() for p in parts)


def normalize_response(text):
    lower = text.lower().strip()
    if lower in RESPONSE_ALIASES:
        return RESPONSE_ALIASES[lower]
    return text


def get_classes():
    classes = set()
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            classes.add(row["groundtruth"])
    return sorted(classes - EXCLUDED_CULTURES)


def classify_response(response, classes):
    lower = response.lower()
    for c in classes:
        if c.lower() in lower:
            return c
    if "egypt" in lower:
        matches = [c for c in classes if "egypt" in c.lower()]
        if matches:
            return matches[0]
    for alias, target in ALIASES.items():
        if alias in lower and target in classes:
            return target
    return None


def expand_runs(runs_arg):
    p = Path(runs_arg)
    if p.is_dir():
        return sorted(p.glob("*.csv"))
    return sorted(Path(f) for f in glob.glob(runs_arg))


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def filter_rows(rows):
    """Drop rows whose ground truth belongs to an excluded culture."""
    return [
        r for r in rows if r.get("groundtruth", "").lower() not in EXCLUDED_CULTURES
    ]


def build_per_model(rows, classes):
    per_model = defaultdict(lambda: defaultdict(int))
    for row in rows:
        gt = row["groundtruth"]
        pred = classify_response(row["response"], classes)
        per_model[row["model"]][(gt, pred)] += 1
    return per_model


def compute_run_metrics(rows, classes):
    per_model = build_per_model(rows, classes)

    metrics = {}
    for model, cm in per_model.items():
        total = sum(cm.values())
        correct = sum(cm[(c, c)] for c in classes if (c, c) in cm)
        per_class = {}
        precs, recs, f1s = [], [], []
        for c in classes:
            tp = cm.get((c, c), 0)
            fp = sum(cm[(o, c)] for o in classes if o != c) + cm.get((None, c), 0)
            fn = sum(cm[(c, o)] for o in classes if o != c) + cm.get((c, None), 0)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            per_class[c] = {"prec": prec, "rec": rec, "f1": f1, "supp": tp + fn}
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
        acc = correct / total if total else 0.0
        metrics[model] = {
            "acc": acc,
            "total": total,
            "per_class": per_class,
            "macro_prec": sum(precs) / len(precs) if precs else 0.0,
            "macro_rec": sum(recs) / len(recs) if recs else 0.0,
            "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
            "micro_prec": acc,
            "micro_rec": acc,
            "micro_f1": acc,
        }
    return metrics


def compute_plot_data(rows, classes):
    """Compute per-model plot data from a single data source."""
    per_model = build_per_model(rows, classes)
    data = {}
    for model, cm in per_model.items():
        total = sum(cm.values())
        correct = sum(cm[(c, c)] for c in classes if (c, c) in cm)

        per_class_acc = {}
        per_class_prec = {}
        for c in classes:
            tp = cm.get((c, c), 0)
            fp = sum(cm[(o, c)] for o in classes if o != c) + cm.get((None, c), 0)
            fn = sum(cm[(c, o)] for o in classes if o != c) + cm.get((c, None), 0)
            per_class_acc[c] = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
            per_class_prec[c] = tp / (tp + fp) if (tp + fp) else 0.0

        response_counts = defaultdict(int)
        incorrect_by_gt = defaultdict(int)
        top_labels = defaultdict(lambda: defaultdict(int))
        for row in rows:
            if row["model"] != model:
                continue
            resp = normalize_response(row["response"])
            if resp.lower() in EXCLUDED_RESPONSES:
                continue
            response_counts[resp] += 1
            gt = row["groundtruth"]
            pred = classify_response(row["response"], classes)
            if gt != pred:
                incorrect_by_gt[gt] += 1
                top_labels[gt][resp] += 1

        data[model] = {
            "acc": correct / total if total else 0.0,
            "n": total,
            "per_class_acc": per_class_acc,
            "per_class_prec": per_class_prec,
            "response_counts": dict(response_counts),
            "incorrect_by_gt": dict(incorrect_by_gt),
            "top_labels": {
                gt: sorted(counts.items(), key=lambda x: -x[1])[:5]
                for gt, counts in top_labels.items()
            },
        }
    return data


def aggregate_plot_data(run_datas, classes):
    """Average per-run plot data so plots match the averaged tables.

    Rate-based metrics (overall accuracy and per-class accuracy/precision) are
    averaged across runs; count-based metrics (response and incorrect counts) are summed,
    which is equivalent to pooling since runs use disjoint images.
    """
    models = sorted({m for d in run_datas for m in d})
    agg = {}
    for model in models:
        accs = [d[model]["acc"] for d in run_datas if model in d]
        per_class_acc = {
            c: float(
                np.mean([d[model]["per_class_acc"][c] for d in run_datas if model in d])
            )
            for c in classes
        }
        per_class_prec = {
            c: float(
                np.mean(
                    [d[model]["per_class_prec"][c] for d in run_datas if model in d]
                )
            )
            for c in classes
        }
        response_counts = defaultdict(int)
        incorrect_by_gt = defaultdict(int)
        top_labels = defaultdict(lambda: defaultdict(int))
        for d in run_datas:
            if model not in d:
                continue
            for resp, cnt in d[model]["response_counts"].items():
                response_counts[resp] += cnt
            for gt, cnt in d[model]["incorrect_by_gt"].items():
                incorrect_by_gt[gt] += cnt
            for gt, entries in d[model]["top_labels"].items():
                for resp, cnt in entries:
                    top_labels[gt][resp] += cnt
        agg[model] = {
            "acc": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "n": sum(d[model]["n"] for d in run_datas if model in d),
            "per_class_acc": per_class_acc,
            "per_class_prec": per_class_prec,
            "response_counts": dict(response_counts),
            "incorrect_by_gt": dict(incorrect_by_gt),
            "top_labels": {
                gt: sorted(counts.items(), key=lambda x: -x[1])[:5]
                for gt, counts in top_labels.items()
            },
        }
    return agg


def generate_plots(plot_data, classes, suffix, no_legend=False):
    """Generate all evaluation plots from aggregated plot data.

    plot_data maps model → dict with keys: acc, n, per_class_acc,
    per_class_prec, response_counts, incorrect_by_gt, top_labels (and
    optionally acc_std when the data is averaged over runs).
    """
    CLASSES = classes
    class_colors = {c: COLORS[i % len(COLORS)] for i, c in enumerate(CLASSES)}
    models = sorted(plot_data)

    per_class_accs = {m: plot_data[m]["per_class_acc"] for m in models}
    per_class_precs = {m: plot_data[m]["per_class_prec"] for m in models}
    model_responses = {m: plot_data[m]["response_counts"] for m in models}
    per_model_incorrect = {m: plot_data[m]["incorrect_by_gt"] for m in models}
    model_top_labels = {m: plot_data[m]["top_labels"] for m in models}

    angles = np.linspace(0, 2 * np.pi, len(models), endpoint=False).tolist()
    angles += angles[:1]

    # ── Radar: accuracy per class ──
    fig_radar = plt.figure(figsize=(8, 6))
    ax_radar = fig_radar.add_subplot(111, projection="polar")
    for c in CLASSES:
        values = [per_class_accs[m].get(c, 0) for m in models]
        values += values[:1]
        ax_radar.plot(
            angles, values, label=fmt_class(c), color=class_colors[c], linewidth=2
        )
        ax_radar.fill(angles, values, alpha=0.1, color=class_colors[c])
    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(models)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_radar.set_yticklabels(["25%", "50%", "75%", "100%"])
    ax_radar.set_title("Accuracy", pad=20)
    if not no_legend:
        ax_radar.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    fig_radar.tight_layout()
    fig_radar.savefig(
        f"output/evaluation_radar{suffix}.png", dpi=150, bbox_inches="tight"
    )
    print(f"Radar → evaluation_radar{suffix}.png")

    fig_radar_prec = plt.figure(figsize=(8, 6))
    ax_radar_prec = fig_radar_prec.add_subplot(111, projection="polar")
    for c in CLASSES:
        values = [per_class_precs[m].get(c, 0) for m in models]
        values += values[:1]
        ax_radar_prec.plot(
            angles, values, label=fmt_class(c), color=class_colors[c], linewidth=2
        )
        ax_radar_prec.fill(angles, values, alpha=0.1, color=class_colors[c])
    ax_radar_prec.set_xticks(angles[:-1])
    ax_radar_prec.set_xticklabels(models)
    ax_radar_prec.set_ylim(0, 1)
    ax_radar_prec.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_radar_prec.set_yticklabels(["25%", "50%", "75%", "100%"])
    ax_radar_prec.set_title("Precision", pad=20)
    if not no_legend:
        ax_radar_prec.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    fig_radar_prec.tight_layout()
    fig_radar_prec.savefig(
        f"output/evaluation_radar_precision{suffix}.png", dpi=150, bbox_inches="tight"
    )
    print(f"Radar (precision) → evaluation_radar_precision{suffix}.png")

    # ── Incorrect stacked bar by model ──
    fig_inc_stacked = plt.figure(figsize=(8, 5))
    ax_inc = fig_inc_stacked.add_subplot(111)
    models_sorted = sorted(per_model_incorrect)
    y_pos = range(len(models_sorted))
    cumul = [0] * len(models_sorted)
    for c in CLASSES:
        vals = [per_model_incorrect[m].get(c, 0) for m in models_sorted]
        if any(vals):
            bars = ax_inc.barh(
                y_pos,
                vals,
                height=0.5,
                left=cumul,
                color=class_colors[c],
                label=fmt_class(c),
            )
            for j, (bar, val) in enumerate(zip(bars, vals)):
                if val:
                    mid = cumul[j] + val / 2
                    ax_inc.text(
                        mid,
                        bar.get_y() + bar.get_height() / 2,
                        str(val),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white",
                        fontweight="bold",
                    )
            cumul = [c + v for c, v in zip(cumul, vals)]
    ax_inc.set_xlim(0, max(cumul) * 1.5 or 10)
    ax_inc.set_yticks(y_pos)
    ax_inc.set_yticklabels(models_sorted)
    ax_inc.set_xlabel("Incorrect count")
    ax_inc.set_title("Incorrect responses by model")
    if not no_legend:
        ax_inc.legend(loc="lower right", fontsize=6)
    fig_inc_stacked.tight_layout()
    fig_inc_stacked.savefig(
        f"output/evaluation_incorrect_stacked{suffix}.png", dpi=150, bbox_inches="tight"
    )
    print(f"Incorrect stacked → evaluation_incorrect_stacked{suffix}.png")

    # ── Top responses per model ──
    top_n = len(CLASSES)
    fig_top = plt.figure(figsize=(10, len(models) * (top_n * 0.22 + 0.3) + 1))
    ax_top = fig_top.add_subplot(111)
    cmap = plt.get_cmap("tab10")
    model_colors = [cmap(i) for i in range(len(models))]
    y_offset = 0
    max_count = 0
    for i, model in enumerate(models):
        sorted_resp = sorted(model_responses[model].items(), key=lambda x: -x[1])[
            :top_n
        ]
        for j, (resp, count) in enumerate(sorted_resp):
            ax_top.barh(y_offset + j * 0.22, count, height=0.2, color=model_colors[i])
            ax_top.text(
                count + 0.5,
                y_offset + j * 0.22,
                fmt_label(resp),
                va="center",
                fontsize=7,
            )
            max_count = max(max_count, count)
        y_offset += top_n * 0.22 + 0.3
    ax_top.set_xlim(0, max(max_count * 1.35, 10))
    model_centers = [
        top_n * 0.22 / 2 + i * (top_n * 0.22 + 0.3) for i in range(len(models))
    ]
    ax_top.set_yticks(model_centers)
    ax_top.set_yticklabels(models)
    ax_top.set_xlabel("Count")
    ax_top.set_title("Top responses per model")
    fig_top.tight_layout()
    fig_top.savefig(
        f"output/evaluation_top_responses{suffix}.png", dpi=150, bbox_inches="tight"
    )
    print(f"Top responses → evaluation_top_responses{suffix}.png")

    # ── Accuracy bar chart ──
    sources = [
        ("Free-form prompts", "output/evaluation_results_free_prompt.csv"),
        ("Option-based prompts", "output/evaluation_results_option_list_prompt.csv"),
    ]
    source_accs = []
    for label, path in sources:
        try:
            with open(path, newline="", encoding="utf-8") as f:
                s_rows = filter_rows(list(csv.DictReader(f)))
            s_classes = sorted({r["groundtruth"] for r in s_rows} - EXCLUDED_CULTURES)
            source_accs.append((label, compute_plot_data(s_rows, s_classes)))
        except FileNotFoundError:
            print(f"Skipping accuracy source {path} (not found)")
    if not source_accs:
        source_accs = [("Accuracy", plot_data)]

    all_models = sorted({m for _, sd in source_accs for m in sd})
    fig_acc = plt.figure(figsize=(max(8, len(all_models) * 1.5), 5))
    ax_acc = fig_acc.add_subplot(111)
    x = np.arange(len(all_models))
    width = 0.8 / max(len(source_accs), 1)
    source_colors = COLORS
    max_h = 0.0
    for i, (label, sd) in enumerate(source_accs):
        vals = [sd.get(m, {}).get("acc", 0.0) for m in all_models]
        errs = []
        for m, val in zip(all_models, vals):
            if m not in sd:
                errs.append(0.0)
            elif "acc_std" in sd[m]:
                errs.append(sd[m]["acc_std"])
            else:
                n = sd[m]["n"]
                errs.append(1.96 * (val * (1 - val) / n) ** 0.5 if n > 0 else 0.0)
        offset = (i - (len(source_accs) - 1) / 2) * width
        bars = ax_acc.bar(
            x + offset,
            vals,
            width,
            yerr=errs,
            capsize=4,
            label=label,
            color=source_colors[i % len(source_colors)],
        )
        for bar, val, err in zip(bars, vals, errs):
            if val > 0:
                top = val + (err if np.isfinite(err) else 0.0)
                max_h = max(max_h, top)
                ax_acc.text(
                    bar.get_x() + bar.get_width() / 2,
                    top + 0.015,
                    f"{val:.0%}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    ax_acc.set_ylim(0, max(1.05, max_h + 0.08))
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Accuracy by Prompt Setup")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(all_models, rotation=15)
    if not no_legend:
        ax_acc.legend()
    fig_acc.tight_layout()
    fig_acc.savefig(
        f"output/evaluation_accuracy{suffix}.png", dpi=150, bbox_inches="tight"
    )
    print(f"Accuracy → evaluation_accuracy{suffix}.png")

    # ── Top incorrect per class per model ──
    n_models = len(models)
    n_cols = 2
    n_rows = (n_models + n_cols - 1) // n_cols
    fig_inc, axes_inc = plt.subplots(
        n_rows, n_cols, figsize=(14, 5 * n_rows), squeeze=False
    )
    for mi, model in enumerate(models):
        ax = axes_inc[mi // n_cols][mi % n_cols]
        y_pos = range(len(CLASSES))
        cumul = [0] * len(CLASSES)
        for gi, gt in enumerate(CLASSES):
            entries = model_top_labels[model].get(gt, [])
            if not entries:
                cumul[gi] += 0.1
                continue
            total_incorrect = sum(c for _, c in entries)
            ax.barh(
                gi,
                total_incorrect,
                height=0.5,
                left=cumul[gi],
                color=class_colors[gt],
                edgecolor="white",
                linewidth=0.5,
            )
            running = cumul[gi]
            for resp, cnt in entries:
                mid = running + cnt / 2
                ax.text(
                    mid,
                    gi,
                    str(cnt),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white",
                    fontweight="bold",
                )
                running += cnt
            cumul[gi] += total_incorrect + 0.3
            for j, (resp, cnt) in enumerate(entries[:3]):
                ax.text(
                    cumul[gi] + 0.3,
                    gi - 0.14 + j * 0.16,
                    f"{cnt}x {fmt_label(resp)}",
                    va="top",
                    fontsize=5.5,
                    color=class_colors[gt],
                )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(fmt_class(c) for c in CLASSES)
        ax.set_xlabel("Incorrect count")
        ax.set_title(f"{model}")
        max_x = max(cumul) * 1.6 if cumul else 10
        ax.set_xlim(0, max_x)
    # Hide unused subplots
    for mi in range(n_models, n_rows * n_cols):
        axes_inc[mi // n_cols][mi % n_cols].set_visible(False)

    fig_inc.suptitle(
        "Top incorrect response labels per ground truth class", fontsize=14
    )
    fig_inc.tight_layout()
    fig_inc.savefig(
        f"output/evaluation_incorrect{suffix}.png", dpi=150, bbox_inches="tight"
    )
    print(f"Top incorrect per class → evaluation_incorrect{suffix}.png")


def aggregate_runs(paths, suffix):
    rows_by_run = [filter_rows(read_rows(p)) for p in paths]
    classes = sorted({r["groundtruth"] for rows in rows_by_run for r in rows})
    run_metrics = [compute_run_metrics(rows, classes) for rows in rows_by_run]
    models = sorted(run_metrics[0].keys())

    # Sanity check: no image should be used in more than one run
    run_images = [
        {(r["groundtruth"], r["filename"]) for r in rows} for rows in rows_by_run
    ]
    seen = set()
    overlaps = 0
    for s in run_images:
        overlaps += len(s & seen)
        seen |= s
    print(f"Cross-run filename overlaps: {overlaps}")

    # Per-run overall accuracy per model
    print(f"\n{'=' * 60}")
    print(f"  Per-run overall accuracy over {len(paths)} runs")
    print(f"{'=' * 60}")
    print(
        f"{'Model':<18}"
        + "".join(f" Run{i + 1:>7}" for i in range(len(paths)))
        + f"{'Mean':>9} {'Std':>9}"
    )
    for model in models:
        accs = [rm[model]["acc"] for rm in run_metrics]
        mean = float(np.mean(accs))
        sd = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        print(
            f"{model:<18}"
            + "".join(f" {a:>8.2%}" for a in accs)
            + f" {mean:>8.2%} {sd:>9.2%}"
        )

    # Averages across runs (mean ± std)
    print(f"\n{'=' * 60}")
    print(f"  Averages over {len(paths)} runs (mean ± std)")
    print(f"{'=' * 60}")
    for model in models:
        macro_precs = [rm[model]["macro_prec"] for rm in run_metrics]
        macro_recs = [rm[model]["macro_rec"] for rm in run_metrics]
        macro_f1s = [rm[model]["macro_f1"] for rm in run_metrics]
        accs = [rm[model]["acc"] for rm in run_metrics]
        mean_acc = float(np.mean(accs))
        sd_acc = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        print(
            f"  {model}: acc {mean_acc:.2%} ± {sd_acc:.2%}"
            f" | macro prec {float(np.mean(macro_precs)):.2%}"
            f" | rec {float(np.mean(macro_recs)):.2%}"
            f" | F1 {float(np.mean(macro_f1s)):.2%}"
        )

    # Mean per-class metrics per model
    for model in models:
        print(f"\n  {model} — mean per-class over runs:")
        print(f"  {'Class':<24} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Supp':>7}")
        print("  " + "-" * 54)
        for c in classes:
            precs = [rm[model]["per_class"][c]["prec"] for rm in run_metrics]
            recs = [rm[model]["per_class"][c]["rec"] for rm in run_metrics]
            f1s = [rm[model]["per_class"][c]["f1"] for rm in run_metrics]
            supps = [rm[model]["per_class"][c]["supp"] for rm in run_metrics]
            print(
                f"  {fmt_class(c):<24} {np.mean(precs):>7.2%} {np.mean(recs):>7.2%}"
                f" {np.mean(f1s):>7.2%} {sum(supps):>7}"
            )

    # LaTeX table with averaged metrics (mean ± std across runs)
    def mean_std(vals):
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return f"{mean:.3f} $\\pm$ {sd:.3f}"

    tex_rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"  Model & Class & Precision & Recall & F1 \\",
        r"\midrule",
    ]
    for idx, model in enumerate(models):
        for c in classes:
            precs = [rm[model]["per_class"][c]["prec"] for rm in run_metrics]
            recs = [rm[model]["per_class"][c]["rec"] for rm in run_metrics]
            f1s = [rm[model]["per_class"][c]["f1"] for rm in run_metrics]
            tex_rows.append(
                f"    {model} & {fmt_class(c)} & {mean_std(precs)} & {mean_std(recs)}"
                f" & {mean_std(f1s)} \\\\"
            )
        tex_rows.append(r"\midrule")
        macro_precs = [rm[model]["macro_prec"] for rm in run_metrics]
        macro_recs = [rm[model]["macro_rec"] for rm in run_metrics]
        macro_f1s = [rm[model]["macro_f1"] for rm in run_metrics]
        tex_rows.append(
            f"    {model} & Macro & {mean_std(macro_precs)} & {mean_std(macro_recs)}"
            f" & {mean_std(macro_f1s)} \\\\"
        )
        micro_precs = [rm[model]["micro_prec"] for rm in run_metrics]
        micro_recs = [rm[model]["micro_rec"] for rm in run_metrics]
        micro_f1s = [rm[model]["micro_f1"] for rm in run_metrics]
        tex_rows.append(
            f"    {model} & Micro & {mean_std(micro_precs)} & {mean_std(micro_recs)}"
            f" & {mean_std(micro_f1s)} \\\\"
        )
        if idx < len(models) - 1:
            tex_rows.append(r"\midrule")
    tex_rows += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Classification metrics averaged over independent runs "
        f"(mean over {len(paths)} runs, reported as mean $\\pm$ standard "
        r"deviation)}",
        r"\label{tab:evaluation-metrics-runs}",
        r"\end{table}",
    ]
    tex_path = Path(f"output/evaluation_metrics_average{SUFFIX}.tex")
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_rows), encoding="utf-8")
    print(f"\nLaTeX table (averaged) → {tex_path}")

    # Plots from per-run averaged data, consistent with the tables above
    run_plot_datas = [compute_plot_data(rows, classes) for rows in rows_by_run]
    plot_data = aggregate_plot_data(run_plot_datas, classes)
    total_rows = sum(len(rows) for rows in rows_by_run)
    print(
        f"\nGenerating plots from {len(run_plot_datas)} runs "
        f"({total_rows} rows total) ..."
    )
    generate_plots(plot_data, classes, SUFFIX, no_legend=args.no_legend)


def main():
    if args.runs:
        run_paths = expand_runs(args.runs)
        if not run_paths:
            print(f"No CSVs matched {args.runs}")
            sys.exit(1)
        aggregate_runs(run_paths, SUFFIX)
        return

    try:
        CLASSES = get_classes()
    except FileNotFoundError:
        print(
            f"CSV not found at {CSV_PATH}. Pass the CSV path as argument or run load_multimodal_llms.py first."
        )
        sys.exit(1)

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = filter_rows(list(csv.DictReader(f)))
    per_model = build_per_model(rows, CLASSES)
    grand_total = 0
    grand_correct = 0

    model_data = []
    for model in sorted(per_model):
        cm = per_model[model]
        total = sum(cm.values())
        correct = sum(cm[(c, c)] for c in CLASSES if (c, c) in cm)
        acc = correct / total if total else 0
        grand_total += total
        grand_correct += correct

        print(f"\n{'=' * 60}")
        print(f"  {model}  (overall accuracy: {acc:.2%})")
        print(f"{'=' * 60}")
        print(f"{'Class':<24} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Supp':>6}")
        print("-" * 54)

        precs = {}
        recs = {}
        accs = {}
        f1s = {}
        supps = {}
        for c in CLASSES:
            tp = cm.get((c, c), 0)
            fp = sum(cm[(other, c)] for other in CLASSES if other != c) + cm.get(
                (None, c), 0
            )
            fn = sum(cm[(c, other)] for other in CLASSES if other != c) + cm.get(
                (c, None), 0
            )
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            class_acc = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
            supp = tp + fn
            precs[c] = prec
            recs[c] = rec
            accs[c] = class_acc
            f1s[c] = f1
            supps[c] = supp
            print(f"{fmt_class(c):<24} {prec:>7.2%} {rec:>7.2%} {f1:>7.2%} {supp:>6}")

        macro_prec = sum(precs.values()) / len(precs) if precs else 0.0
        macro_rec = sum(recs.values()) / len(recs) if recs else 0.0
        macro_f1 = sum(f1s.values()) / len(f1s) if f1s else 0.0
        print(f"\n{'Macro':<24} {macro_prec:>7.2%} {macro_rec:>7.2%} {macro_f1:>7.2%}")

        model_data.append(
            (
                model,
                precs,
                recs,
                f1s,
                supps,
                macro_prec,
                macro_rec,
                macro_f1,
                total,
                acc,
            )
        )

        # Top incorrect responses per ground truth
        incorrect = defaultdict(lambda: defaultdict(int))
        for row in rows:
            if row["model"] != model:
                continue
            gt = row["groundtruth"]
            pred = classify_response(row["response"], CLASSES)
            if gt != pred:
                incorrect[gt][normalize_response(row["response"])] += 1
        for gt in CLASSES:
            entries = sorted(incorrect[gt].items(), key=lambda x: -x[1])[:5]
            if entries:
                print(f"\n  Top incorrect (gt={fmt_class(gt)}):")
                for resp, cnt in entries:
                    print(f"    {cnt:>3}x  {resp}")

    print(f"\n{'=' * 60}")
    print(
        f"  Overall: {grand_correct}/{grand_total} = {grand_correct / grand_total:.2%}"
    )
    print(f"{'=' * 60}")

    # Write combined LaTeX table
    tex_rows = []
    tex_rows.append(r"\begin{table}[t]")
    tex_rows.append(r"\centering")
    tex_rows.append(r"\begin{tabular}{llccc}")
    tex_rows.append(r"\toprule")
    tex_rows.append(r"  Model & Class & Precision & Recall & F1 \\")
    tex_rows.append(r"\midrule")
    for idx, (
        model,
        precs,
        recs,
        f1s,
        supps,
        macro_prec,
        macro_rec,
        macro_f1,
        total,
        acc,
    ) in enumerate(model_data):
        for c in CLASSES:
            tex_rows.append(
                f"    {model} & {fmt_class(c)} & {precs[c]:.3f} & {recs[c]:.3f} & {f1s[c]:.3f} \\\\"
            )
        tex_rows.append(r"\midrule")
        tex_rows.append(
            f"    {model} & Macro & {macro_prec:.3f} & {macro_rec:.3f} & {macro_f1:.3f} \\\\"
        )
        tex_rows.append(f"    {model} & Micro & {acc:.3f} & {acc:.3f} & {acc:.3f} \\\\")
        if idx < len(model_data) - 1:
            tex_rows.append(r"\midrule")
    tex_rows.append(r"\bottomrule")
    tex_rows.append(r"\end{tabular}")
    tex_rows.append(r"\caption{Classification metrics per model and class}")
    tex_rows.append(r"\label{tab:evaluation-metrics}")
    tex_rows.append(r"\end{table}")
    tex_path = Path(f"output/evaluation_metrics{SUFFIX}.tex")
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(tex_rows), encoding="utf-8")
    print(f"LaTeX table → {tex_path}")

    # Radar plot — axes are models, lines are classes
    plot_data = compute_plot_data(rows, CLASSES)
    generate_plots(plot_data, CLASSES, SUFFIX, no_legend=args.no_legend)


if __name__ == "__main__":
    main()
