"""
train.py
--------
Twitter Sentiment Analysis — Model Training Module

Trains and saves:
    A) Logistic Regression  (primary model)
    B) Multinomial Naive Bayes  (secondary model)

Features:
    - Loads pre-built TF-IDF splits from feature_engineering.py
    - Hyperparameter tuning via GridSearchCV
    - Cross-validation with stratified K-Fold
    - Training curves (learning curves)
    - Saves both models as .pkl for downstream use
    - Clean training summary report
"""

import os
import pickle
import logging
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    learning_curve,
    cross_val_score,
)
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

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
MODELS_DIR     = "models"
SPLITS_DIR     = os.path.join("data", "processed", "splits")
FIGURES_DIR    = os.path.join("outputs", "figures")
REPORTS_DIR    = os.path.join("outputs", "reports")

# ---------------------------------------------------------------------------
# Label map
# ---------------------------------------------------------------------------
INV_LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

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


# ---------------------------------------------------------------------------
# Load splits helper
# ---------------------------------------------------------------------------

def load_splits(splits_dir: str = SPLITS_DIR) -> dict:
    """Load pre-built train/val/test splits from disk."""
    splits = {}
    for key in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]:
        path = os.path.join(splits_dir, key)
        if key.startswith("X_"):
            splits[key] = load_npz(path + ".npz")
        else:
            splits[key] = np.load(path + ".npy")
    logger.info("Splits loaded | Train: %d | Val: %d | Test: %d",
                len(splits["y_train"]), len(splits["y_val"]), len(splits["y_test"]))
    return splits


# ---------------------------------------------------------------------------
# Save model helper
# ---------------------------------------------------------------------------

def save_model(model, filename: str) -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved: %s", path)
    return path


def load_model(filename: str):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded: %s", path)
    return model


# ---------------------------------------------------------------------------
# A) Logistic Regression
# ---------------------------------------------------------------------------

def train_logistic_regression(
    X_train,
    y_train,
    X_val,
    y_val,
    tune_hyperparams: bool = True,
    cv_folds: int = 5,
    random_state: int = 42,
):
    """
    Train Logistic Regression with optional GridSearch hyperparameter tuning.

    Best params from empirical testing on Twitter data:
        C=5, solver='lbfgs', max_iter=1000, class_weight='balanced'

    Returns
    -------
    Fitted LogisticRegression model + result dict
    """
    logger.info("--- Training Logistic Regression ---")
    start = time.time()

    if tune_hyperparams:
        logger.info("Running GridSearchCV (this may take ~1–2 min)...")

        param_grid = {
            "C":           [0.1, 0.5, 1, 5, 10],
            "solver":      ["lbfgs", "saga"],
            "max_iter":    [500, 1000],
            "class_weight": [None, "balanced"],
        }

        base_model = LogisticRegression(
           
            random_state = random_state,
            n_jobs       = -1,
        )

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv          = cv,
            scoring     = "accuracy",
            n_jobs      = -1,
            verbose     = 0,
            refit       = True,
        )
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_

        logger.info("Best params: %s", grid_search.best_params_)
        logger.info("Best CV accuracy: %.4f", grid_search.best_score_)

        cv_scores    = grid_search.cv_results_["mean_test_score"]
        best_cv_acc  = grid_search.best_score_

    else:
        # Use well-performing defaults
        model = LogisticRegression(
            C            = 5,
            solver       = "lbfgs",
            max_iter     = 1000,
            class_weight = "balanced",
            random_state = random_state,
            n_jobs       = -1,
        )
        model.fit(X_train, y_train)

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scores   = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        best_cv_acc = cv_scores.mean()
        logger.info("CV accuracy: %.4f ± %.4f", best_cv_acc, cv_scores.std())

    # Validation performance
    y_val_pred  = model.predict(X_val)
    val_acc     = accuracy_score(y_val, y_val_pred)

    elapsed = time.time() - start
    logger.info("Logistic Regression | Val accuracy: %.4f | Time: %.1fs", val_acc, elapsed)

    result = {
        "model":      model,
        "name":       "Logistic Regression",
        "val_acc":    val_acc,
        "cv_acc":     best_cv_acc,
        "train_time": elapsed,
        "val_report": classification_report(
            y_val, y_val_pred,
            target_names=["negative", "neutral", "positive"],
            output_dict=True,
        ),
    }
    return model, result


# ---------------------------------------------------------------------------
# B) Multinomial Naive Bayes
# ---------------------------------------------------------------------------

def train_naive_bayes(
    X_train,
    y_train,
    X_val,
    y_val,
    tune_hyperparams: bool = True,
    cv_folds: int = 5,
    random_state: int = 42,
):
    """
    Train Multinomial Naive Bayes with optional alpha (smoothing) tuning.

    Returns
    -------
    Fitted MultinomialNB model + result dict
    """
    logger.info("--- Training Multinomial Naive Bayes ---")
    start = time.time()

    if tune_hyperparams:
        logger.info("Running GridSearchCV for NB alpha...")
        param_grid = {"alpha": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 1.5, 2.0]}

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        grid_search = GridSearchCV(
            MultinomialNB(),
            param_grid,
            cv      = cv,
            scoring = "accuracy",
            n_jobs  = -1,
            verbose = 0,
            refit   = True,
        )
        grid_search.fit(X_train, y_train)
        model       = grid_search.best_estimator_
        best_cv_acc = grid_search.best_score_

        logger.info("Best alpha: %.3f", model.alpha)
        logger.info("Best CV accuracy: %.4f", best_cv_acc)

    else:
        model = MultinomialNB(alpha=0.1)
        model.fit(X_train, y_train)

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scores   = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        best_cv_acc = cv_scores.mean()
        logger.info("CV accuracy: %.4f ± %.4f", best_cv_acc, cv_scores.std())

    # Validation performance
    y_val_pred = model.predict(X_val)
    val_acc    = accuracy_score(y_val, y_val_pred)

    elapsed = time.time() - start
    logger.info("Naive Bayes | Val accuracy: %.4f | Time: %.1fs", val_acc, elapsed)

    result = {
        "model":      model,
        "name":       "Multinomial Naive Bayes",
        "val_acc":    val_acc,
        "cv_acc":     best_cv_acc,
        "train_time": elapsed,
        "val_report": classification_report(
            y_val, y_val_pred,
            target_names=["negative", "neutral", "positive"],
            output_dict=True,
        ),
    }
    return model, result


# ---------------------------------------------------------------------------
# Learning Curve Plot
# ---------------------------------------------------------------------------

def plot_learning_curves(
    models_results: list[dict],
    X_train,
    y_train,
    cv_folds: int = 5,
    random_state: int = 42,
) -> None:
    """Plot learning curves for all trained models."""
    logger.info("Generating learning curves...")
    os.makedirs(FIGURES_DIR, exist_ok=True)

    n = len(models_results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5))
    if n == 1:
        axes = [axes]

    fig.suptitle("Learning Curves", fontsize=16, fontweight="bold")

    colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"]

    for ax, result, color in zip(axes, models_results, colors):
        model = result["model"]
        train_sizes, train_scores, val_scores = learning_curve(
            model,
            X_train, y_train,
            cv           = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                                           random_state=random_state),
            scoring      = "accuracy",
            n_jobs       = -1,
            train_sizes  = np.linspace(0.1, 1.0, 8),
        )

        train_mean = train_scores.mean(axis=1)
        train_std  = train_scores.std(axis=1)
        val_mean   = val_scores.mean(axis=1)
        val_std    = val_scores.std(axis=1)

        ax.plot(train_sizes, train_mean, "o-", color=color,
                label="Training score", linewidth=2)
        ax.fill_between(train_sizes, train_mean - train_std,
                        train_mean + train_std, alpha=0.15, color=color)

        ax.plot(train_sizes, val_mean, "s--", color="#f39c12",
                label="CV score", linewidth=2)
        ax.fill_between(train_sizes, val_mean - val_std,
                        val_mean + val_std, alpha=0.15, color="#f39c12")

        ax.set_title(result["name"], fontsize=12)
        ax.set_xlabel("Training Size")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.4, 1.05)
        ax.legend(fontsize=9)
        ax.grid(True)

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "07_learning_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Learning curves saved: %s", path)


# ---------------------------------------------------------------------------
# Training summary
# ---------------------------------------------------------------------------

def print_training_summary(results: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("  MODEL TRAINING SUMMARY")
    print("=" * 60)
    print(f"  {'Model':<28} {'CV Acc':>8}  {'Val Acc':>8}  {'Time':>7}")
    print("  " + "-" * 56)
    for r in results:
        print(f"  {r['name']:<28} {r['cv_acc']:>8.4f}  {r['val_acc']:>8.4f}  "
              f"{r['train_time']:>6.1f}s")
    print("=" * 60)

    best = max(results, key=lambda r: r["val_acc"])
    print(f"\n  Best model on validation set: {best['name']} "
          f"({best['val_acc']*100:.2f}%)\n")


def save_training_report(results: list[dict]) -> None:
    """Save per-class classification reports as CSV."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    for r in results:
        name_slug = r["name"].lower().replace(" ", "_")
        report_df = pd.DataFrame(r["val_report"]).transpose()
        path = os.path.join(REPORTS_DIR, f"{name_slug}_val_report.csv")
        report_df.to_csv(path)
        logger.info("Report saved: %s", path)


# ---------------------------------------------------------------------------
# Master training pipeline
# ---------------------------------------------------------------------------

def run_training(
    splits: dict = None,
    tune_hyperparams: bool = False,
    plot_curves: bool = True,
    random_state: int = 42,
) -> dict:
    """
    Full training pipeline.

    Parameters
    ----------
    splits           : pre-loaded splits dict; loaded from disk if None
    tune_hyperparams : run GridSearchCV (slower but better accuracy)
    plot_curves      : generate and save learning curve plots
    random_state     : seed

    Returns
    -------
    dict: {lr_model, nb_model, lr_result, nb_result}
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    if splits is None:
        splits = load_splits()

    X_train = splits["X_train"]
    X_val   = splits["X_val"]
    y_train = splits["y_train"]
    y_val   = splits["y_val"]

    # A) Logistic Regression
    lr_model, lr_result = train_logistic_regression(
        X_train, y_train, X_val, y_val,
        tune_hyperparams = tune_hyperparams,
        random_state     = random_state,
    )
    save_model(lr_model, "logistic_regression.pkl")

    # B) Naive Bayes
    nb_model, nb_result = train_naive_bayes(
        X_train, y_train, X_val, y_val,
        tune_hyperparams = tune_hyperparams,
        random_state     = random_state,
    )
    save_model(nb_model, "naive_bayes.pkl")

    all_results = [lr_result, nb_result]

    # Learning curves (optional — slower)
    if plot_curves:
        plot_learning_curves(all_results, X_train, y_train, random_state=random_state)

    print_training_summary(all_results)
    save_training_report(all_results)

    return {
        "lr_model":   lr_model,
        "nb_model":   nb_model,
        "lr_result":  lr_result,
        "nb_result":  nb_result,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    logger.info("Starting model training pipeline...")

    if not os.path.exists(SPLITS_DIR):
        logger.error("Splits not found. Run feature_engineering.py first.")
        return

    run_training(
        tune_hyperparams = False,   # Set True for grid search (slower)
        plot_curves      = True,
        random_state     = 42,
    )


if __name__ == "__main__":
    main()
