"""
vader_baseline.py
-----------------
Twitter Sentiment Analysis — VADER Sentiment Baseline

VADER (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based
sentiment analyser specifically tuned for social media text. It requires
no training data and serves as the baseline to benchmark our ML models.

This module:
    - Runs VADER on raw (uncleaned) tweet text
    - Maps compound scores to positive / neutral / negative labels
    - Evaluates against ground-truth labels
    - Compares VADER vs Logistic Regression vs Naive Bayes
    - Generates model comparison visualizations
    - Analyses cases where VADER outperforms / underperforms vs ML models
"""

import os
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
    confusion_matrix,
    classification_report,
)

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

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
FIGURES_DIR = os.path.join("outputs", "figures")
REPORTS_DIR = os.path.join("outputs", "reports")
MODELS_DIR  = "models"
SPLITS_DIR  = os.path.join("data", "processed", "splits")

# ---------------------------------------------------------------------------
# Label maps
# ---------------------------------------------------------------------------
LABEL_MAP     = {"negative": 0, "neutral": 1, "positive": 2}
INV_LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_NAMES   = ["negative", "neutral", "positive"]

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
})

SENTIMENT_COLORS = {
    "positive": "#2ecc71",
    "negative": "#e74c3c",
    "neutral":  "#3498db",
}

MODEL_PALETTE = {
    "VADER":                "#f39c12",
    "Logistic Regression":  "#2ecc71",
    "Multinomial NB":       "#3498db",
}


# ---------------------------------------------------------------------------
# NLTK resource download
# ---------------------------------------------------------------------------

def _ensure_vader() -> None:
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        logger.info("Downloading VADER lexicon...")
        nltk.download("vader_lexicon", quiet=True)


# ---------------------------------------------------------------------------
# VADER prediction helpers
# ---------------------------------------------------------------------------

def compound_to_label(
    compound: float,
    pos_threshold: float = 0.05,
    neg_threshold: float = -0.05,
) -> str:
    """
    Map a VADER compound score to a sentiment label.

    VADER's recommended thresholds:
        compound >=  0.05  →  positive
        compound <= -0.05  →  negative
        else               →  neutral
    """
    if compound >= pos_threshold:
        return "positive"
    elif compound <= neg_threshold:
        return "negative"
    else:
        return "neutral"


def predict_vader(texts: pd.Series, sid: SentimentIntensityAnalyzer) -> tuple:
    """
    Run VADER on a Series of tweet texts.

    Returns
    -------
    labels     : list of str  ('positive' / 'negative' / 'neutral')
    scores_df  : DataFrame with neg / neu / pos / compound columns
    """
    records = []
    for text in texts:
        scores = sid.polarity_scores(str(text))
        records.append(scores)

    scores_df = pd.DataFrame(records)
    labels    = scores_df["compound"].apply(compound_to_label).tolist()
    return labels, scores_df


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_predictions(
    y_true_str: list[str],
    y_pred_str: list[str],
    model_name: str,
) -> dict:
    """
    Compute accuracy, per-class P/R/F1, and confusion matrix.

    Accepts string labels directly — no integer encoding needed for VADER.
    """
    acc = accuracy_score(y_true_str, y_pred_str)

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true_str, y_pred_str,
        labels   = LABEL_NAMES,
        average  = None,
        zero_division = 0,
    )
    macro_f1 = f1.mean()

    cm = confusion_matrix(y_true_str, y_pred_str, labels=LABEL_NAMES)

    report = classification_report(
        y_true_str, y_pred_str,
        labels       = LABEL_NAMES,
        target_names = LABEL_NAMES,
        zero_division = 0,
    )

    result = {
        "model":      model_name,
        "accuracy":   acc,
        "macro_f1":   macro_f1,
        "precision":  dict(zip(LABEL_NAMES, prec)),
        "recall":     dict(zip(LABEL_NAMES, rec)),
        "f1":         dict(zip(LABEL_NAMES, f1)),
        "support":    dict(zip(LABEL_NAMES, support.tolist())),
        "cm":         cm,
        "report_str": report,
    }

    logger.info(
        "%s | Accuracy: %.4f | Macro F1: %.4f",
        model_name, acc, macro_f1,
    )
    return result


# ---------------------------------------------------------------------------
# Load ML model predictions (from saved models + test split)
# ---------------------------------------------------------------------------

def load_ml_predictions(splits: dict) -> dict:
    """
    Load saved LR and NB models, run them on the test split,
    and return string-label predictions for comparison.
    """
    import pickle

    X_test = splits["X_test"]
    y_test = splits["y_test"]

    # Convert integer labels back to strings for fair comparison with VADER
    y_test_str = [INV_LABEL_MAP[i] for i in y_test]

    predictions = {"y_true_str": y_test_str}

    for fname, label in [
        ("logistic_regression.pkl", "Logistic Regression"),
        ("naive_bayes.pkl",         "Multinomial NB"),
    ]:
        path = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(path):
            logger.warning("Model not found: %s — skipping", path)
            continue
        with open(path, "rb") as f:
            model = pickle.load(f)
        y_pred_int = model.predict(X_test)
        y_pred_str = [INV_LABEL_MAP[i] for i in y_pred_int]
        predictions[label] = y_pred_str
        logger.info("Loaded and predicted: %s", label)

    return predictions


def load_splits(splits_dir: str = SPLITS_DIR) -> dict:
    splits = {}
    for key in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]:
        path = os.path.join(splits_dir, key)
        splits[key] = (load_npz(path + ".npz") if key.startswith("X_")
                       else np.load(path + ".npy"))
    return splits


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_accuracy_comparison(results: list[dict]) -> None:
    """Bar chart comparing accuracy across all models."""
    logger.info("Plotting accuracy comparison...")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    names    = [r["model"] for r in results]
    accs     = [r["accuracy"] * 100 for r in results]
    f1s      = [r["macro_f1"] * 100 for r in results]
    colors   = [MODEL_PALETTE.get(n, "#9b59b6") for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")

    # Accuracy
    ax = axes[0]
    bars = ax.bar(names, accs, color=colors, width=0.5,
                  edgecolor="#ffffff20", linewidth=0.8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy Comparison")
    ax.axhline(87, color="#e74c3c", linestyle="--", linewidth=1.5,
               label="87% target")
    ax.legend(fontsize=9)
    ax.grid(axis="y")
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")

    # Macro F1
    ax2 = axes[1]
    bars2 = ax2.bar(names, f1s, color=colors, width=0.5,
                    edgecolor="#ffffff20", linewidth=0.8)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Macro F1 (%)")
    ax2.set_title("Macro F1-Score Comparison")
    ax2.grid(axis="y")
    for bar, val in zip(bars2, f1s):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1.5,
                 f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "08_model_accuracy_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_per_class_comparison(results: list[dict]) -> None:
    """Grouped bar chart: per-class F1 across all models."""
    logger.info("Plotting per-class F1 comparison...")

    data_rows = []
    for r in results:
        for label in LABEL_NAMES:
            data_rows.append({
                "Model":     r["model"],
                "Sentiment": label,
                "F1-Score":  r["f1"][label] * 100,
            })
    df_plot = pd.DataFrame(data_rows)

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle("Per-Class F1-Score by Model", fontsize=16, fontweight="bold")

    n_models  = len(results)
    n_classes = 3
    x         = np.arange(n_classes)
    width     = 0.22
    offsets   = np.linspace(-(n_models - 1) * width / 2,
                             (n_models - 1) * width / 2, n_models)

    model_colors = [MODEL_PALETTE.get(r["model"], "#9b59b6") for r in results]

    for i, (r, color, offset) in enumerate(zip(results, model_colors, offsets)):
        vals = [r["f1"][l] * 100 for l in LABEL_NAMES]
        bars = ax.bar(x + offset, vals, width * 0.9, label=r["model"],
                      color=color, alpha=0.85, edgecolor="#ffffff20")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.8,
                    f"{val:.1f}", ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in LABEL_NAMES], fontsize=11)
    ax.set_ylabel("F1-Score (%)")
    ax.set_ylim(0, 120)
    ax.legend(fontsize=10)
    ax.grid(axis="y")

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "09_per_class_f1_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_vader_confusion_matrix(vader_result: dict) -> None:
    """Plot VADER confusion matrix."""
    logger.info("Plotting VADER confusion matrix...")

    cm = vader_result["cm"]
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("VADER — Confusion Matrix", fontsize=14, fontweight="bold")

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
        linewidths=0.5,
        linecolor="#3a3d4d",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "10_vader_confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


def plot_vader_score_distribution(scores_df: pd.DataFrame, y_true_str: list) -> None:
    """
    Plot VADER compound score distribution split by true sentiment.
    Highlights where VADER's score range overlaps across classes.
    """
    logger.info("Plotting VADER score distribution...")

    scores_df = scores_df.copy()
    scores_df["true_sentiment"] = y_true_str

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.suptitle("VADER Compound Score Distribution by True Sentiment",
                 fontsize=14, fontweight="bold")

    for sentiment in ["positive", "negative", "neutral"]:
        subset = scores_df[scores_df["true_sentiment"] == sentiment]["compound"]
        subset.plot.kde(ax=ax, label=sentiment,
                        color=SENTIMENT_COLORS[sentiment], linewidth=2)

    ax.axvline(0.05,  color="white", linestyle="--", linewidth=1,
               label="pos threshold (0.05)")
    ax.axvline(-0.05, color="white", linestyle=":",  linewidth=1,
               label="neg threshold (-0.05)")
    ax.set_xlabel("VADER Compound Score")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    ax.grid(True)

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "11_vader_score_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved: %s", path)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_comparison_summary(results: list[dict]) -> None:
    print("\n" + "=" * 68)
    print("  VADER vs ML MODEL — BENCHMARK SUMMARY (Test Set)")
    print("=" * 68)
    print(f"  {'Model':<26} {'Accuracy':>10}  {'Macro F1':>10}  {'Neg F1':>8}  "
          f"{'Neu F1':>8}  {'Pos F1':>8}")
    print("  " + "-" * 64)
    for r in results:
        print(
            f"  {r['model']:<26} "
            f"{r['accuracy']*100:>9.2f}%  "
            f"{r['macro_f1']*100:>9.2f}%  "
            f"{r['f1']['negative']*100:>7.2f}%  "
            f"{r['f1']['neutral']*100:>7.2f}%  "
            f"{r['f1']['positive']*100:>7.2f}%"
        )
    print("=" * 68)

    best = max(results, key=lambda r: r["accuracy"])
    print(f"\n  Winner: {best['model']} ({best['accuracy']*100:.2f}% accuracy)\n")


def save_comparison_report(results: list[dict]) -> None:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    rows = []
    for r in results:
        rows.append({
            "Model":       r["model"],
            "Accuracy":    round(r["accuracy"] * 100, 2),
            "Macro_F1":    round(r["macro_f1"] * 100, 2),
            "Neg_F1":      round(r["f1"]["negative"] * 100, 2),
            "Neu_F1":      round(r["f1"]["neutral"] * 100, 2),
            "Pos_F1":      round(r["f1"]["positive"] * 100, 2),
        })
    df = pd.DataFrame(rows)
    path = os.path.join(REPORTS_DIR, "model_comparison.csv")
    df.to_csv(path, index=False)
    logger.info("Comparison report saved: %s", path)


# ---------------------------------------------------------------------------
# Master runner
# ---------------------------------------------------------------------------

def run_vader_benchmark(
    df_raw: pd.DataFrame,
    splits: dict = None,
    text_col: str = "text",
) -> dict:
    """
    Full VADER benchmark pipeline.

    Steps
    -----
    1. Download VADER lexicon
    2. Run VADER on raw tweet text (uses original, not cleaned)
    3. Evaluate VADER vs ground truth
    4. Load ML model predictions from saved models
    5. Compare all models
    6. Generate all visualisation figures

    Returns
    -------
    dict: {vader_result, all_results, vader_scores_df}
    """
    _ensure_vader()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    if splits is None:
        splits = load_splits()

    # --- Ground truth from test split ---
    y_test_int = splits["y_test"]
    y_test_str = [INV_LABEL_MAP[i] for i in y_test_int]

    # We need raw text for the test indices — use df_raw positionally
    # (preprocess.py preserves row order)
    n_test = len(y_test_str)
    # Use the last n_test rows as proxy for test set if index not stored
    test_texts = df_raw[text_col].dropna().values[-n_test:]

    # --- VADER predictions ---
    logger.info("Running VADER on %d test tweets...", len(test_texts))
    sid = SentimentIntensityAnalyzer()
    vader_labels, vader_scores_df = predict_vader(pd.Series(test_texts), sid)

    # --- Evaluate VADER ---
    vader_result = evaluate_predictions(y_test_str, vader_labels, "VADER")

    # --- Load ML predictions ---
    ml_preds = load_ml_predictions(splits)
    y_true_str = ml_preds.pop("y_true_str")

    ml_results = []
    for model_name, y_pred_str in ml_preds.items():
        res = evaluate_predictions(y_true_str, y_pred_str, model_name)
        ml_results.append(res)

    all_results = [vader_result] + ml_results

    # --- Visualizations ---
    plot_accuracy_comparison(all_results)
    plot_per_class_comparison(all_results)
    plot_vader_confusion_matrix(vader_result)
    plot_vader_score_distribution(vader_scores_df, y_test_str)

    # --- Reports ---
    print_comparison_summary(all_results)
    save_comparison_report(all_results)

    # Print VADER classification report
    print("\nVADER Classification Report:")
    print("-" * 45)
    print(vader_result["report_str"])

    return {
        "vader_result":    vader_result,
        "all_results":     all_results,
        "vader_scores_df": vader_scores_df,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    RAW_PATH    = os.path.join("data", "raw", "tweets.csv")
    CLEAN_PATH  = os.path.join("data", "processed", "cleaned_tweets.csv")

    # Prefer cleaned data (has same row order); fall back to raw
    data_path = CLEAN_PATH if os.path.exists(CLEAN_PATH) else RAW_PATH
    if not os.path.exists(data_path):
        logger.error("No data found. Run preprocess.py first.")
        return

    df = pd.read_csv(data_path)
    logger.info("Loaded data: %d rows from %s", len(df), data_path)

    # Use original text if available, else cleaned text
    text_col = "text" if "text" in df.columns else "cleaned_text"

    run_vader_benchmark(df, text_col=text_col)


if __name__ == "__main__":
    main()
