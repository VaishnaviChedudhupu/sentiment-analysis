"""
evaluate.py
-----------
Twitter Sentiment Analysis — Model Evaluation Module

Generates:
    - Accuracy, Precision, Recall, F1-score (macro + per-class)
    - Confusion matrices (raw counts + normalized)
    - ROC-AUC curves (One-vs-Rest, per class)
    - Precision-Recall curves
    - Side-by-side model comparison dashboard
    - Full classification reports saved to outputs/reports/
"""

import os
import pickle
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_DIR  = "models"
SPLITS_DIR  = os.path.join("data", "processed", "splits")
FIGURES_DIR = os.path.join("outputs", "figures")
REPORTS_DIR = os.path.join("outputs", "reports")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABEL_NAMES   = ["negative", "neutral", "positive"]
INV_LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

SENTIMENT_COLORS = {
    "negative": "#e74c3c",
    "neutral":  "#3498db",
    "positive": "#2ecc71",
}

MODEL_COLORS = {
    "Logistic Regression": "#2ecc71",
    "Multinomial NB":      "#3498db",
}

# ---------------------------------------------------------------------------
# Dark plot style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#1a1d27",
    "axes.edgecolor":   "#3a3d4d",
    "axes.labelcolor":  "#e0e0e0",
    "axes.titlecolor":  "#ffffff",
    "xtick.color":      "#b0b0b0",
    "ytick.color":      "#b0b0b0",
    "text.color":       "#e0e0e0",
    "grid.color":       "#2a2d3d",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   13,
    "axes.labelsize":   11,
})


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

def load_splits(splits_dir: str = SPLITS_DIR) -> dict:
    splits = {}
    for key in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]:
        path = os.path.join(splits_dir, key)
        splits[key] = (
            load_npz(path + ".npz") if key.startswith("X_")
            else np.load(path + ".npy")
        )
    logger.info(
        "Splits loaded | Train: %d | Val: %d | Test: %d",
        len(splits["y_train"]), len(splits["y_val"]), len(splits["y_test"]),
    )
    return splits


def load_model(filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded: %s", path)
    return model


def _save_fig(fig: plt.Figure, filename: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


# ---------------------------------------------------------------------------
# Core metrics computation
# ---------------------------------------------------------------------------

def compute_metrics(
    model,
    X_test,
    y_test: np.ndarray,
    model_name: str,
) -> dict:
    """
    Compute all evaluation metrics for a fitted model.

    Returns
    -------
    dict with:
        y_pred, y_prob, accuracy, precision, recall, f1 (per class + macro),
        confusion_matrix, classification_report string
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)   # shape (n_samples, 3)

    acc = accuracy_score(y_test, y_pred)

    prec, rec, f1, support = precision_recall_fscore_support(
        y_test, y_pred,
        labels        = [0, 1, 2],
        average       = None,
        zero_division = 0,
    )
    macro_prec = prec.mean()
    macro_rec  = rec.mean()
    macro_f1   = f1.mean()

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    report_str = classification_report(
        y_test, y_pred,
        labels       = [0, 1, 2],
        target_names = LABEL_NAMES,
        zero_division = 0,
    )

    logger.info(
        "%s | Accuracy: %.4f | Macro P: %.4f | Macro R: %.4f | Macro F1: %.4f",
        model_name, acc, macro_prec, macro_rec, macro_f1,
    )

    return {
        "name":         model_name,
        "model":        model,
        "y_pred":       y_pred,
        "y_prob":       y_prob,
        "accuracy":     acc,
        "precision":    dict(zip(LABEL_NAMES, prec)),
        "recall":       dict(zip(LABEL_NAMES, rec)),
        "f1":           dict(zip(LABEL_NAMES, f1)),
        "macro_prec":   macro_prec,
        "macro_rec":    macro_rec,
        "macro_f1":     macro_f1,
        "support":      dict(zip(LABEL_NAMES, support.tolist())),
        "cm":           cm,
        "report_str":   report_str,
    }


# ---------------------------------------------------------------------------
# Plot 1 — Confusion Matrices (raw + normalized, side by side per model)
# ---------------------------------------------------------------------------

def plot_confusion_matrices(results: list[dict], y_test: np.ndarray) -> None:
    """2×2 grid: raw and normalized confusion matrices for both models."""
    logger.info("Plotting confusion matrices...")

    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(13, 5 * n))
    if n == 1:
        axes = [axes]

    fig.suptitle("Confusion Matrices", fontsize=16, fontweight="bold")

    cmaps = ["Blues", "Greens", "Oranges", "Purples"]

    for row_idx, result in enumerate(results):
        cm     = result["cm"]
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

        for col_idx, (data, fmt, title_suffix) in enumerate([
            (cm,     "d",    "Raw Counts"),
            (cm_pct, ".1f",  "Normalized (%)"),
        ]):
            ax = axes[row_idx][col_idx]
            sns.heatmap(
                data,
                annot       = True,
                fmt         = fmt,
                cmap        = cmaps[row_idx * 2 + col_idx],
                xticklabels = LABEL_NAMES,
                yticklabels = LABEL_NAMES,
                ax          = ax,
                linewidths  = 0.5,
                linecolor   = "#3a3d4d",
                cbar_kws    = {"shrink": 0.8},
                annot_kws   = {"size": 11, "weight": "bold"},
            )
            ax.set_xlabel("Predicted Label", fontsize=10)
            ax.set_ylabel("True Label", fontsize=10)
            ax.set_title(f"{result['name']} — {title_suffix}", fontsize=12)

    fig.tight_layout(pad=2.5)
    _save_fig(fig, "12_confusion_matrices.png")


# ---------------------------------------------------------------------------
# Plot 2 — ROC-AUC Curves (One-vs-Rest)
# ---------------------------------------------------------------------------

def plot_roc_curves(results: list[dict], y_test: np.ndarray) -> None:
    """
    ROC curves using One-vs-Rest strategy for multiclass classification.
    One subplot per model, three curves per subplot (one per class).
    """
    logger.info("Plotting ROC-AUC curves...")

    y_bin = label_binarize(y_test, classes=[0, 1, 2])   # shape (n, 3)

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    fig.suptitle("ROC-AUC Curves (One-vs-Rest)", fontsize=16, fontweight="bold")

    line_styles = ["-", "--", "-."]
    class_colors = list(SENTIMENT_COLORS.values())

    for ax, result in zip(axes, results):
        y_prob = result["y_prob"]   # (n_samples, 3)

        auc_scores = []
        for i, (label, color, ls) in enumerate(
            zip(LABEL_NAMES, class_colors, line_styles)
        ):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            roc_auc     = auc(fpr, tpr)
            auc_scores.append(roc_auc)
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2,
                    label=f"{label.capitalize()} (AUC = {roc_auc:.3f})")

        # Diagonal baseline
        ax.plot([0, 1], [0, 1], color="#666", linestyle=":", linewidth=1.5,
                label="Random (AUC = 0.500)")

        macro_auc = np.mean(auc_scores)
        ax.set_title(f"{result['name']}\nMacro-avg AUC = {macro_auc:.3f}", fontsize=12)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(True)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])

        result["macro_auc"] = macro_auc
        logger.info("%s | Macro AUC: %.4f", result["name"], macro_auc)

    fig.tight_layout()
    _save_fig(fig, "13_roc_auc_curves.png")


# ---------------------------------------------------------------------------
# Plot 3 — Precision-Recall Curves
# ---------------------------------------------------------------------------

def plot_precision_recall_curves(results: list[dict], y_test: np.ndarray) -> None:
    """Precision-Recall curves per model, per class (One-vs-Rest)."""
    logger.info("Plotting Precision-Recall curves...")

    y_bin = label_binarize(y_test, classes=[0, 1, 2])

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    fig.suptitle("Precision-Recall Curves (One-vs-Rest)", fontsize=16, fontweight="bold")

    class_colors = list(SENTIMENT_COLORS.values())
    line_styles  = ["-", "--", "-."]

    for ax, result in zip(axes, results):
        y_prob = result["y_prob"]

        for i, (label, color, ls) in enumerate(
            zip(LABEL_NAMES, class_colors, line_styles)
        ):
            prec, rec, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
            ap            = average_precision_score(y_bin[:, i], y_prob[:, i])
            ax.plot(rec, prec, color=color, linestyle=ls, linewidth=2,
                    label=f"{label.capitalize()} (AP = {ap:.3f})")

        ax.set_title(f"{result['name']}", fontsize=12)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])

    fig.tight_layout()
    _save_fig(fig, "14_precision_recall_curves.png")


# ---------------------------------------------------------------------------
# Plot 4 — Full Metrics Dashboard
# ---------------------------------------------------------------------------

def plot_metrics_dashboard(results: list[dict]) -> None:
    """
    4-panel dashboard:
        Top-left  : Accuracy comparison
        Top-right : Macro metrics radar-style grouped bar
        Bottom    : Per-class P / R / F1 for each model
    """
    logger.info("Plotting metrics dashboard...")

    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)
    fig.suptitle("Model Evaluation Dashboard", fontsize=18, fontweight="bold")

    model_names  = [r["name"] for r in results]
    model_colors = [MODEL_COLORS.get(n, "#9b59b6") for n in model_names]

    # ── Panel 1: Accuracy + Macro F1 grouped bar ──────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    x       = np.arange(len(results))
    width   = 0.3
    accs    = [r["accuracy"] * 100 for r in results]
    f1s     = [r["macro_f1"] * 100 for r in results]

    b1 = ax1.bar(x - width / 2, accs, width, label="Accuracy",
                 color=model_colors, alpha=0.9, edgecolor="#ffffff20")
    b2 = ax1.bar(x + width / 2, f1s,  width, label="Macro F1",
                 color=model_colors, alpha=0.5, edgecolor="#ffffff40",
                 hatch="//")

    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, fontsize=10)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Accuracy vs Macro F1")
    ax1.axhline(87, color="#e74c3c", linestyle="--", linewidth=1.5,
                label="87% target", alpha=0.8)
    ax1.legend(fontsize=9)
    ax1.grid(axis="y")
    for bar, val in zip(list(b1) + list(b2), accs + f1s):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1,
                 f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # ── Panel 2: Macro P / R / F1 ─────────────────────────────────────────
    ax2    = fig.add_subplot(gs[0, 1])
    metric_labels = ["Macro Precision", "Macro Recall", "Macro F1"]
    x2     = np.arange(len(metric_labels))
    width2 = 0.35

    for i, (result, color) in enumerate(zip(results, model_colors)):
        vals = [
            result["macro_prec"] * 100,
            result["macro_rec"]  * 100,
            result["macro_f1"]   * 100,
        ]
        offset = (i - len(results) / 2 + 0.5) * width2
        bars   = ax2.bar(x2 + offset, vals, width2, label=result["name"],
                         color=color, alpha=0.85, edgecolor="#ffffff20")
        for bar, val in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.5,
                     f"{val:.1f}", ha="center", fontsize=8)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(metric_labels, fontsize=10)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Macro-Averaged Metrics")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y")

    # ── Panel 3 & 4: Per-class P / R / F1 per model ──────────────────────
    for panel_idx, result in enumerate(results[:2]):
        ax = fig.add_subplot(gs[1, panel_idx])
        x3 = np.arange(len(LABEL_NAMES))
        w  = 0.25

        p_vals = [result["precision"][l] * 100 for l in LABEL_NAMES]
        r_vals = [result["recall"][l]    * 100 for l in LABEL_NAMES]
        f_vals = [result["f1"][l]        * 100 for l in LABEL_NAMES]

        b_p = ax.bar(x3 - w, p_vals, w, label="Precision",
                     color="#3498db", alpha=0.85, edgecolor="#ffffff20")
        b_r = ax.bar(x3,     r_vals, w, label="Recall",
                     color="#2ecc71", alpha=0.85, edgecolor="#ffffff20")
        b_f = ax.bar(x3 + w, f_vals, w, label="F1-Score",
                     color="#e67e22", alpha=0.85, edgecolor="#ffffff20")

        for bars in [b_p, b_r, b_f]:
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5,
                        f"{bar.get_height():.0f}",
                        ha="center", fontsize=8)

        ax.set_xticks(x3)
        ax.set_xticklabels([l.capitalize() for l in LABEL_NAMES], fontsize=10)
        ax.set_ylim(0, 120)
        ax.set_ylabel("Score (%)")
        ax.set_title(f"{result['name']} — Per-Class Metrics")
        ax.legend(fontsize=9)
        ax.grid(axis="y")

    _save_fig(fig, "15_metrics_dashboard.png")


# ---------------------------------------------------------------------------
# Plot 5 — Prediction Confidence Distribution
# ---------------------------------------------------------------------------

def plot_confidence_distribution(results: list[dict], y_test: np.ndarray) -> None:
    """
    Histogram of the model's max predicted probability (confidence).
    Correct vs incorrect predictions shown separately.
    """
    logger.info("Plotting confidence distributions...")

    n   = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]

    fig.suptitle("Prediction Confidence Distribution", fontsize=16, fontweight="bold")

    for ax, result in zip(axes, results):
        y_prob      = result["y_prob"]
        y_pred      = result["y_pred"]
        confidence  = y_prob.max(axis=1)
        correct_mask = y_pred == y_test

        ax.hist(confidence[correct_mask],  bins=25, alpha=0.7,
                color="#2ecc71", label="Correct",   edgecolor="#ffffff20")
        ax.hist(confidence[~correct_mask], bins=25, alpha=0.7,
                color="#e74c3c", label="Incorrect", edgecolor="#ffffff20")

        ax.set_title(f"{result['name']}", fontsize=12)
        ax.set_xlabel("Max Predicted Probability (Confidence)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=10)
        ax.grid(True)

    fig.tight_layout()
    _save_fig(fig, "16_confidence_distribution.png")


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def save_full_reports(results: list[dict]) -> None:
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Per-model text report
    for r in results:
        slug = r["name"].lower().replace(" ", "_")
        path = os.path.join(REPORTS_DIR, f"{slug}_test_report.txt")
        with open(path, "w") as f:
            f.write(f"{'='*55}\n")
            f.write(f"  {r['name']} — Test Set Evaluation\n")
            f.write(f"{'='*55}\n\n")
            f.write(f"Accuracy  : {r['accuracy']*100:.2f}%\n")
            f.write(f"Macro P   : {r['macro_prec']*100:.2f}%\n")
            f.write(f"Macro R   : {r['macro_rec']*100:.2f}%\n")
            f.write(f"Macro F1  : {r['macro_f1']*100:.2f}%\n")
            if "macro_auc" in r:
                f.write(f"Macro AUC : {r['macro_auc']:.4f}\n")
            f.write(f"\n{r['report_str']}\n")
        logger.info("Text report saved: %s", path)

    # Combined summary CSV
    rows = []
    for r in results:
        row = {
            "Model":       r["name"],
            "Accuracy_%":  round(r["accuracy"]   * 100, 2),
            "Macro_P_%":   round(r["macro_prec"] * 100, 2),
            "Macro_R_%":   round(r["macro_rec"]  * 100, 2),
            "Macro_F1_%":  round(r["macro_f1"]   * 100, 2),
        }
        if "macro_auc" in r:
            row["Macro_AUC"] = round(r["macro_auc"], 4)
        for label in LABEL_NAMES:
            row[f"F1_{label}_%"] = round(r["f1"][label] * 100, 2)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(REPORTS_DIR, "full_evaluation_summary.csv")
    df.to_csv(csv_path, index=False)
    logger.info("Summary CSV saved: %s", csv_path)


def print_evaluation_summary(results: list[dict]) -> None:
    print("\n" + "=" * 70)
    print("  FINAL EVALUATION SUMMARY (Test Set)")
    print("=" * 70)
    header = f"  {'Model':<26} {'Acc':>7}  {'MacroP':>7}  {'MacroR':>7}  {'MacroF1':>8}"
    if any("macro_auc" in r for r in results):
        header += f"  {'AUC':>7}"
    print(header)
    print("  " + "-" * 66)
    for r in results:
        line = (
            f"  {r['name']:<26} "
            f"{r['accuracy']*100:>6.2f}%  "
            f"{r['macro_prec']*100:>6.2f}%  "
            f"{r['macro_rec']*100:>6.2f}%  "
            f"{r['macro_f1']*100:>7.2f}%"
        )
        if "macro_auc" in r:
            line += f"  {r['macro_auc']:>7.4f}"
        print(line)
    print("=" * 70)
    best = max(results, key=lambda r: r["accuracy"])
    print(f"\n  Best model: {best['name']} — {best['accuracy']*100:.2f}% accuracy\n")


# ---------------------------------------------------------------------------
# Master evaluation pipeline
# ---------------------------------------------------------------------------

def run_evaluation(splits: dict = None) -> dict:
    """
    Full evaluation pipeline.

    Steps
    -----
    1. Load saved models + test split
    2. Compute all metrics for each model
    3. Plot confusion matrices (raw + normalized)
    4. Plot ROC-AUC curves (OvR)
    5. Plot Precision-Recall curves
    6. Plot metrics dashboard
    7. Plot confidence distribution
    8. Save all reports
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    if splits is None:
        splits = load_splits()

    X_test = splits["X_test"]
    y_test = splits["y_test"]

    # Load models
    models = {}
    for fname, label in [
        ("logistic_regression.pkl", "Logistic Regression"),
        ("naive_bayes.pkl",         "Multinomial NB"),
    ]:
        path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(path):
            logger.warning("Model not found: %s — skipping", path)
            continue
        models[label] = load_model(fname)

    if not models:
        logger.error("No models found in %s. Run train.py first.", MODELS_DIR)
        return {}

    # Compute metrics
    results = []
    for name, model in models.items():
        result = compute_metrics(model, X_test, y_test, name)
        results.append(result)

    # Visualizations
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_precision_recall_curves(results, y_test)
    plot_metrics_dashboard(results)
    plot_confidence_distribution(results, y_test)

    # Reports
    save_full_reports(results)
    print_evaluation_summary(results)

    # Print individual classification reports
    for r in results:
        print(f"\n{'─'*55}")
        print(f"  {r['name']} — Classification Report")
        print(f"{'─'*55}")
        print(r["report_str"])

    return {"results": results, "splits": splits}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if not os.path.exists(SPLITS_DIR):
        logger.error("Splits not found. Run feature_engineering.py first.")
        return

    for fname in ["logistic_regression.pkl", "naive_bayes.pkl"]:
        if not os.path.exists(os.path.join(MODELS_DIR, fname)):
            logger.error("Model %s not found. Run train.py first.", fname)
            return

    run_evaluation()


if __name__ == "__main__":
    main()
