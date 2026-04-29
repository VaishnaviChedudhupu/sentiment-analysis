"""
eda.py
------
Twitter Sentiment Analysis — Exploratory Data Analysis Module

Generates:
    1. Sentiment class distribution (bar + pie chart)
    2. Tweet length distribution by sentiment
    3. Token count distribution
    4. Top N most frequent words (overall + per sentiment)
    5. WordClouds — Positive / Negative / Neutral
    6. Bigram frequency charts
    7. All figures saved to outputs/figures/
"""

import os
import logging
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS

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
# Style config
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
    "axes.titlesize":   14,
    "axes.labelsize":   11,
})

SENTIMENT_COLORS = {
    "positive": "#2ecc71",
    "negative": "#e74c3c",
    "neutral":  "#3498db",
}

FIGURES_DIR = os.path.join("outputs", "figures")


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _ensure_figures_dir() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)


def _save(fig: plt.Figure, filename: str) -> None:
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    logger.info("Saved: %s", path)
    plt.close(fig)


def _get_top_words(text_series: pd.Series, n: int = 20) -> list[tuple[str, int]]:
    """Return top-n (word, count) pairs from a Series of cleaned strings."""
    all_words = " ".join(text_series.dropna()).split()
    return Counter(all_words).most_common(n)


def _get_bigrams(text_series: pd.Series, n: int = 15) -> list[tuple[str, int]]:
    """Return top-n bigrams from a Series of cleaned strings."""
    bigrams = []
    for text in text_series.dropna():
        tokens = text.split()
        bigrams.extend([f"{a} {b}" for a, b in zip(tokens, tokens[1:])])
    return Counter(bigrams).most_common(n)


# ---------------------------------------------------------------------------
# 1. Sentiment Distribution
# ---------------------------------------------------------------------------

def plot_sentiment_distribution(df: pd.DataFrame) -> None:
    """Bar chart + donut chart of sentiment class counts."""
    logger.info("Plotting sentiment distribution...")

    counts = df["sentiment"].value_counts().reindex(["positive", "negative", "neutral"])
    colors = [SENTIMENT_COLORS[s] for s in counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Sentiment Class Distribution", fontsize=16, fontweight="bold", y=1.02)

    # --- Bar chart ---
    ax = axes[0]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.5,
                  edgecolor="#ffffff20", linewidth=0.8)
    ax.set_title("Tweet Count by Sentiment", pad=12)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Tweets")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.grid(axis="y")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
                f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    # --- Donut chart ---
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        counts.values,
        labels=counts.index,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.78,
        wedgeprops={"edgecolor": "#0f1117", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_color("white")
        at.set_fontweight("bold")
    for t in texts:
        t.set_color("#e0e0e0")

    # Draw donut hole
    centre_circle = plt.Circle((0, 0), 0.55, fc="#1a1d27")
    ax2.add_patch(centre_circle)
    ax2.set_title("Sentiment Share (%)", pad=12)
    ax2.text(0, 0, f"N={len(df):,}", ha="center", va="center",
             fontsize=12, color="white", fontweight="bold")

    fig.tight_layout()
    _save(fig, "01_sentiment_distribution.png")


# ---------------------------------------------------------------------------
# 2. Tweet Length Distribution
# ---------------------------------------------------------------------------

def plot_tweet_length_distribution(df: pd.DataFrame) -> None:
    """KDE + box plot of tweet character length split by sentiment."""
    logger.info("Plotting tweet length distribution...")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Tweet Length Analysis", fontsize=16, fontweight="bold", y=1.02)

    # --- KDE per sentiment ---
    ax = axes[0]
    for sentiment, grp in df.groupby("sentiment"):
        grp["tweet_length"].plot.kde(ax=ax, label=sentiment,
                                     color=SENTIMENT_COLORS[sentiment], linewidth=2)
    ax.set_title("Tweet Length Density (characters)")
    ax.set_xlabel("Character Count")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True)
    ax.set_xlim(left=0)

    # --- Box plot ---
    ax2 = axes[1]
    data_by_sent = [df[df["sentiment"] == s]["tweet_length"].values
                    for s in ["positive", "negative", "neutral"]]
    bp = ax2.boxplot(data_by_sent, patch_artist=True, notch=True,
                     labels=["Positive", "Negative", "Neutral"],
                     medianprops={"color": "white", "linewidth": 2})
    for patch, color in zip(bp["boxes"], SENTIMENT_COLORS.values()):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_title("Tweet Length Spread by Sentiment")
    ax2.set_ylabel("Character Count")
    ax2.grid(axis="y")

    fig.tight_layout()
    _save(fig, "02_tweet_length_distribution.png")


# ---------------------------------------------------------------------------
# 3. Token Count Distribution
# ---------------------------------------------------------------------------

def plot_token_count_distribution(df: pd.DataFrame) -> None:
    """Histogram of token counts after preprocessing."""
    logger.info("Plotting token count distribution...")

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Token Count Distribution After Cleaning", fontsize=16, fontweight="bold")

    for sentiment in ["positive", "negative", "neutral"]:
        subset = df[df["sentiment"] == sentiment]["token_count"]
        ax.hist(subset, bins=25, alpha=0.6, label=sentiment,
                color=SENTIMENT_COLORS[sentiment], edgecolor="#ffffff20")

    ax.set_xlabel("Number of Tokens")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    _save(fig, "03_token_count_distribution.png")


# ---------------------------------------------------------------------------
# 4. Top Frequent Words (Overall + Per Sentiment)
# ---------------------------------------------------------------------------

def plot_top_words(df: pd.DataFrame, n: int = 20) -> None:
    """Horizontal bar charts — overall top-n words and per-sentiment breakdown."""
    logger.info("Plotting top frequent words...")

    fig = plt.figure(figsize=(16, 14))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.4)
    fig.suptitle(f"Top {n} Most Frequent Words", fontsize=17, fontweight="bold")

    subplots = {
        "overall":   (gs[0, :], df["cleaned_text"],                "#9b59b6"),
        "positive":  (gs[1, 0], df[df["sentiment"] == "positive"]["cleaned_text"], SENTIMENT_COLORS["positive"]),
        "negative":  (gs[1, 1], df[df["sentiment"] == "negative"]["cleaned_text"], SENTIMENT_COLORS["negative"]),
    }

    for label, (pos, series, color) in subplots.items():
        ax = fig.add_subplot(pos)
        top = _get_top_words(series, n)
        words, freqs = zip(*top)
        y_pos = range(len(words))

        ax.barh(y_pos, freqs, color=color, alpha=0.85, edgecolor="#ffffff15")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"Top {n} Words — {label.capitalize()}", fontsize=12)
        ax.set_xlabel("Frequency")
        ax.grid(axis="x")
        for i, v in enumerate(freqs):
            ax.text(v + 0.5, i, str(v), va="center", fontsize=8)

    _save(fig, "04_top_frequent_words.png")


# ---------------------------------------------------------------------------
# 5. WordClouds
# ---------------------------------------------------------------------------

def _generate_wordcloud(text: str, color: str, title: str, ax: plt.Axes) -> None:
    """Render a single WordCloud on the given axes."""
    wc = WordCloud(
        width=700,
        height=400,
        background_color="#1a1d27",
        colormap=None,
        color_func=lambda *args, **kwargs: color,
        stopwords=STOPWORDS,
        max_words=120,
        collocations=False,
        prefer_horizontal=0.85,
    ).generate(text)

    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.patch.set_facecolor("#1a1d27")


def plot_wordclouds(df: pd.DataFrame) -> None:
    """Generate WordClouds for each sentiment class."""
    logger.info("Generating WordClouds...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("WordCloud by Sentiment", fontsize=17, fontweight="bold")
    fig.patch.set_facecolor("#0f1117")

    configs = [
        ("positive", SENTIMENT_COLORS["positive"], axes[0]),
        ("negative", SENTIMENT_COLORS["negative"], axes[1]),
        ("neutral",  SENTIMENT_COLORS["neutral"],  axes[2]),
    ]

    for sentiment, color, ax in configs:
        corpus = " ".join(df[df["sentiment"] == sentiment]["cleaned_text"].dropna())
        if not corpus.strip():
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                    ha="center", color="white")
            continue
        _generate_wordcloud(corpus, color, f"{sentiment.capitalize()} Tweets", ax)

    fig.tight_layout()
    _save(fig, "05_wordclouds.png")


# ---------------------------------------------------------------------------
# 6. Bigram Frequency
# ---------------------------------------------------------------------------

def plot_bigrams(df: pd.DataFrame, n: int = 12) -> None:
    """Top-n bigrams per sentiment class."""
    logger.info("Plotting bigram frequencies...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Top {n} Bigrams by Sentiment", fontsize=16, fontweight="bold")

    sentiments = ["positive", "negative", "neutral"]
    for ax, sentiment in zip(axes, sentiments):
        series = df[df["sentiment"] == sentiment]["cleaned_text"]
        top = _get_bigrams(series, n)
        if not top:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue
        bigrams, freqs = zip(*top)
        color = SENTIMENT_COLORS[sentiment]
        ax.barh(range(len(bigrams)), freqs, color=color, alpha=0.8, edgecolor="#ffffff15")
        ax.set_yticks(range(len(bigrams)))
        ax.set_yticklabels(bigrams, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"{sentiment.capitalize()} Bigrams", fontsize=12)
        ax.set_xlabel("Frequency")
        ax.grid(axis="x")

    fig.tight_layout()
    _save(fig, "06_bigrams.png")


# ---------------------------------------------------------------------------
# 7. Summary statistics table
# ---------------------------------------------------------------------------

def print_eda_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("  EDA SUMMARY")
    print("=" * 60)
    print(f"  Total tweets        : {len(df):,}")
    print(f"  Sentiment labels    : {df['sentiment'].unique().tolist()}")
    print()
    grp = df.groupby("sentiment").agg(
        count=("cleaned_text", "count"),
        avg_tokens=("token_count", "mean"),
        avg_len=("tweet_length", "mean"),
    ).round(1)
    print(grp.to_string())
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Master runner
# ---------------------------------------------------------------------------

def run_eda(df: pd.DataFrame) -> None:
    """Run all EDA plots in sequence."""
    _ensure_figures_dir()

    plot_sentiment_distribution(df)
    plot_tweet_length_distribution(df)
    plot_token_count_distribution(df)
    plot_top_words(df, n=20)
    plot_wordclouds(df)
    plot_bigrams(df, n=12)
    print_eda_summary(df)

    logger.info("All EDA figures saved to: %s", FIGURES_DIR)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    CLEANED_PATH = os.path.join("data", "processed", "cleaned_tweets.csv")

    if not os.path.exists(CLEANED_PATH):
        logger.error("Cleaned data not found at %s. Run preprocess.py first.", CLEANED_PATH)
        return

    df = pd.read_csv(CLEANED_PATH)
    logger.info("Loaded cleaned data: %s rows", len(df))
    run_eda(df)


if __name__ == "__main__":
    main()
