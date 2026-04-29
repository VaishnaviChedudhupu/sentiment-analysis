# ============================================================
#  Twitter Sentiment Analysis — setup.py
# ============================================================

from setuptools import setup, find_packages
import os

# Read long description from README
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), "README.md")
    if os.path.exists(readme_path):
        with open(readme_path, encoding="utf-8") as f:
            return f.read()
    return ""

# Read requirements
def read_requirements():
    req_path = os.path.join(os.path.dirname(__file__), "requirements.txt")
    if os.path.exists(req_path):
        with open(req_path, encoding="utf-8") as f:
            lines = f.readlines()
        return [
            line.strip()
            for line in lines
            if line.strip()
            and not line.startswith("#")
            and not line.startswith("-")
        ]
    return []

setup(
    # ── Project Identity ─────────────────────────────────────
    name                = "twitter-sentiment-analysis",
    version             = "1.0.0",
    author              = "Your Name",
    author_email        = "your.email@example.com",
    description         = (
        "End-to-end Twitter Sentiment Analysis using NLP and Machine Learning. "
        "Classifies tweets as Positive, Negative, or Neutral using TF-IDF "
        "vectorization with Logistic Regression and Naive Bayes classifiers, "
        "benchmarked against VADER."
    ),
    long_description            = read_readme(),
    long_description_content_type = "text/markdown",
    url                 = "https://github.com/yourusername/twitter-sentiment-analysis",

    # ── Package Discovery ────────────────────────────────────
    packages            = find_packages(where="src"),
    package_dir         = {"": "src"},
    py_modules          = [
        "preprocess",
        "eda",
        "feature_engineering",
        "train",
        "evaluate",
        "vader_baseline",
        "predict",
    ],

    # ── Dependencies ─────────────────────────────────────────
    install_requires    = read_requirements(),
    python_requires     = ">=3.10",

    # ── Classifiers ──────────────────────────────────────────
    classifiers = [
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],

    # ── Keywords ─────────────────────────────────────────────
    keywords = (
        "nlp sentiment-analysis twitter machine-learning "
        "tfidf logistic-regression naive-bayes vader streamlit"
    ),

    # ── Entry Points (CLI commands) ──────────────────────────
    entry_points = {
        "console_scripts": [
            "sentiment-predict=predict:main",
        ],
    },

    # ── Extra Files ──────────────────────────────────────────
    include_package_data = True,
    package_data = {
        "": ["*.txt", "*.md", "*.cfg"],
    },

    # ── Project URLs ─────────────────────────────────────────
    project_urls = {
        "Source Code" : "https://github.com/yourusername/twitter-sentiment-analysis",
        "Bug Tracker" : "https://github.com/yourusername/twitter-sentiment-analysis/issues",
    },
)
