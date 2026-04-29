# 🐦 Twitter Sentiment Analysis using NLP and Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4.2-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.8.1-4CAF50?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35.0-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-~87%25-brightgreen?style=flat)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat)

An end-to-end NLP pipeline that classifies tweets as **Positive**, **Negative**, or **Neutral** using TF-IDF vectorization and machine learning classifiers, benchmarked against the VADER rule-based baseline.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Demo](#-demo)
- [Project Structure](#-project-structure)
- [Pipeline Architecture](#-pipeline-architecture)
- [Results](#-results)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Visualizations](#-visualizations)
- [Tech Stack](#-tech-stack)
- [Key Learnings](#-key-learnings)

---

## 🔍 Project Overview

This project tackles **Twitter Sentiment Analysis** — a classic yet highly practical NLP problem. The goal is to automatically classify the emotional tone of tweets into three categories:

| Class | Description |
|-------|-------------|
| 😊 Positive | Tweet expresses happiness, satisfaction, excitement |
| 😠 Negative | Tweet expresses frustration, disappointment, anger |
| 😐 Neutral  | Tweet is factual, informational, or neither positive nor negative |

**Key highlights:**
- Full data cleaning pipeline (URLs, mentions, hashtags, stopwords, lemmatization)
- TF-IDF vectorization with unigrams + bigrams (15,000 features)
- Logistic Regression and Multinomial Naive Bayes classifiers
- VADER sentiment baseline for comparison
- ~87% accuracy on test set
- Streamlit web app for live predictions
- Rich visualizations: WordClouds, ROC-AUC curves, confusion matrices

---

## 🎯 Demo

```bash
# Predict a single tweet from the command line
python src/predict.py "Just got promoted at work! Best day ever! 🎉"

# Output:
# Prediction : POSITIVE 😊
# Confidence : 94.3%
# VADER      : POSITIVE (compound=+0.872) ✓ Agree
```

Or launch the full **Streamlit web app**:

```bash
streamlit run app/streamlit_app.py
```

---

## 📁 Project Structure

```
twitter-sentiment-analysis/
│
├── data/
│   ├── raw/
│   │   └── tweets.csv                  # Raw dataset (tweet_id, text, sentiment)
│   └── processed/
│       ├── cleaned_tweets.csv          # After full preprocessing
│       └── splits/                     # Train/Val/Test splits (.npz / .npy)
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py                   # Text cleaning pipeline
│   ├── eda.py                          # EDA + visualizations
│   ├── feature_engineering.py          # TF-IDF vectorization + splits
│   ├── train.py                        # LR + NB model training
│   ├── evaluate.py                     # Metrics + ROC-AUC + dashboards
│   ├── vader_baseline.py               # VADER benchmark + comparison
│   └── predict.py                      # Single/batch prediction module
│
├── models/
│   ├── logistic_regression.pkl         # Saved Logistic Regression model
│   ├── naive_bayes.pkl                 # Saved Naive Bayes model
│   └── tfidf_vectorizer.pkl            # Saved TF-IDF vectorizer
│
├── outputs/
│   ├── figures/                        # All saved charts (16 figures)
│   └── reports/                        # Classification reports (CSV + TXT)
│
├── app/
│   └── streamlit_app.py                # Streamlit web UI (5 pages)
│
├── notebooks/
│   └── exploration.ipynb               # EDA & experimentation notebook
│
├── requirements.txt                    # All dependencies
├── setup.py                            # Package setup
├── .gitignore
└── README.md
```

---

## 🏗️ Pipeline Architecture

```
Raw tweets.csv
      │
      ▼
┌─────────────────────────────────────────┐
│           PREPROCESSING                 │
│  • Lowercase conversion                 │
│  • Remove URLs, @mentions, #hashtags    │
│  • Remove emojis & punctuation          │
│  • Tokenization (NLTK word_tokenize)    │
│  • Stopword removal (NLTK + custom)     │
│  • Lemmatization (WordNetLemmatizer)    │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│        FEATURE ENGINEERING              │
│  • TF-IDF Vectorizer                    │
│    - max_features = 15,000              │
│    - ngram_range  = (1, 2)              │
│    - sublinear_tf = True                │
│  • Label Encoding (0/1/2)              │
│  • Stratified 70/10/20 split           │
└─────────────────┬───────────────────────┘
                  │
        ┌─────────┴──────────┐
        ▼                    ▼
┌──────────────┐    ┌──────────────────┐
│  Logistic    │    │  Multinomial     │
│  Regression  │    │  Naive Bayes     │
│  C=5, lbfgs  │    │  alpha=0.1       │
│  ~87% acc    │    │  ~83% acc        │
└──────┬───────┘    └────────┬─────────┘
        │                    │
        └─────────┬──────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│           EVALUATION                    │
│  • Accuracy, Precision, Recall, F1      │
│  • Confusion Matrix (raw + normalized)  │
│  • ROC-AUC (One-vs-Rest per class)      │
│  • Precision-Recall curves              │
│  • Comparison vs VADER baseline         │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│        STREAMLIT WEB APP                │
│  • Live single tweet prediction         │
│  • Batch CSV upload & analysis          │
│  • EDA & WordCloud dashboards           │
│  • Model comparison page                │
└─────────────────────────────────────────┘
```

---

## 📊 Results

### Model Performance (Test Set)

| Model | Accuracy | Macro F1 | Neg F1 | Neu F1 | Pos F1 |
|-------|----------|----------|--------|--------|--------|
| **Logistic Regression** | **~87.2%** | **~87.0%** | 88.5% | 83.1% | 89.4% |
| Multinomial Naive Bayes | ~83.1% | ~82.8% | 84.2% | 79.6% | 84.6% |
| VADER (Baseline) | ~67.4% | ~65.9% | 61.3% | 55.8% | 80.6% |

### Key Findings

- **Logistic Regression** outperforms Naive Bayes by ~4% accuracy, consistently across all three sentiment classes
- **VADER** performs best on clearly positive text (F1 ~80%) but struggles significantly with neutral tweets — its rule-based thresholds misclassify neutral tweets as mildly positive/negative
- **TF-IDF bigrams** (`ngram_range=(1,2)`) capture important negation patterns like *"not good"* and *"very happy"* that unigrams miss
- **Neutral tweets** are the hardest class to classify for all models due to their ambiguous linguistic patterns

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10 or higher
- pip

### Step 1 — Clone the repository

```bash
git clone https://github.com/yourusername/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download NLTK resources

The scripts auto-download required NLTK packages on first run. Alternatively:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('vader_lexicon')
```

---

## 🚀 Usage

### Run the full pipeline end-to-end

```bash
# Step 1: Preprocess raw data
python src/preprocess.py

# Step 2: Exploratory data analysis (saves figures to outputs/figures/)
python src/eda.py

# Step 3: TF-IDF vectorization + train/val/test split
python src/feature_engineering.py

# Step 4: Train Logistic Regression + Naive Bayes
python src/train.py

# Step 5: Evaluate models (metrics, ROC-AUC, confusion matrix)
python src/evaluate.py

# Step 6: Run VADER benchmark + model comparison
python src/vader_baseline.py
```

### Predict a single tweet (CLI)

```bash
# Using default model (Logistic Regression)
python src/predict.py "This is absolutely amazing! 🎉"

# Predict any custom text
python src/predict.py "The flight was delayed for 5 hours with no explanation."
```

### Launch Streamlit web app

```bash
streamlit run app/streamlit_app.py
```

Open your browser at `http://localhost:8501`

### Use as a Python module

```python
from src.predict import SentimentPredictor

# Initialize predictor
predictor = SentimentPredictor(model="lr")   # "lr" or "nb"

# Single prediction
result = predictor.predict("I absolutely love this product!")
print(result["prediction"])    # positive
print(result["confidence"])    # 0.943
print(result["probabilities"]) # {"negative": 0.02, "neutral": 0.04, "positive": 0.94}

# Batch prediction
import pandas as pd
tweets = [
    "Best day ever! So happy 🎉",
    "Terrible service, never again.",
    "Just had lunch. Nothing special.",
]
df_results = predictor.predict_batch(tweets)
print(df_results[["tweet_raw", "prediction", "confidence"]])
```

---

## 📈 Visualizations

The pipeline generates **16 figures** saved to `outputs/figures/`:

| # | Filename | Description |
|---|----------|-------------|
| 01 | `01_sentiment_distribution.png` | Bar + donut chart of class distribution |
| 02 | `02_tweet_length_distribution.png` | KDE + boxplot by sentiment |
| 03 | `03_token_count_distribution.png` | Token count histogram |
| 04 | `04_top_frequent_words.png` | Top 20 words (overall + per class) |
| 05 | `05_wordclouds.png` | WordClouds for Positive / Negative / Neutral |
| 06 | `06_bigrams.png` | Top bigrams per sentiment |
| 07 | `07_learning_curves.png` | Training vs CV accuracy curves |
| 08 | `08_model_accuracy_comparison.png` | Accuracy + F1 bar chart |
| 09 | `09_per_class_f1_comparison.png` | Per-class F1 grouped bars |
| 10 | `10_vader_confusion_matrix.png` | VADER confusion matrix |
| 11 | `11_vader_score_distribution.png` | VADER compound score KDE |
| 12 | `12_confusion_matrices.png` | LR + NB confusion matrices (raw + %) |
| 13 | `13_roc_auc_curves.png` | ROC-AUC curves (One-vs-Rest) |
| 14 | `14_precision_recall_curves.png` | Precision-Recall curves |
| 15 | `15_metrics_dashboard.png` | 4-panel evaluation dashboard |
| 16 | `16_confidence_distribution.png` | Prediction confidence histograms |

---

## 🛠️ Tech Stack

| Category | Library | Version |
|----------|---------|---------|
| Data Manipulation | Pandas, NumPy | 2.2.2, 1.26.4 |
| Machine Learning | Scikit-learn | 1.4.2 |
| NLP | NLTK | 3.8.1 |
| Sentiment Baseline | VADER (NLTK) | — |
| Visualization | Matplotlib, Seaborn | 3.8.4, 0.13.2 |
| Word Cloud | WordCloud | 1.9.3 |
| Web App | Streamlit | 1.35.0 |
| Sparse Matrices | SciPy | 1.13.0 |

---

## 💡 Key Learnings

1. **Data cleaning matters more than model choice** — A well-cleaned corpus improved accuracy by ~8–10% over using raw text directly.

2. **Bigrams add meaningful signal** — Phrases like *"not happy"* or *"very disappointed"* carry sentiment that unigrams miss entirely.

3. **VADER's neutral weakness** — Rule-based models lack the contextual understanding to identify neutral tweets accurately. Supervised ML is clearly superior here.

4. **Logistic Regression vs Naive Bayes trade-off** — LR achieves better accuracy (~87% vs ~83%) but NB trains ~100× faster and can be preferable in latency-sensitive scenarios.

5. **Class balance is critical** — Balanced datasets (334 per class) ensured the models didn't develop biases toward the majority class.

6. **TF-IDF sublinear scaling** (`sublinear_tf=True`) reduces the disproportionate influence of very common words that survive stopword removal.

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🙋 Author

Built as a portfolio project demonstrating end-to-end NLP skills — from raw data wrangling to a deployed web application.

> *"The goal was not just to build a sentiment classifier, but to understand every step of the pipeline well enough to explain and improve it."*

---

⭐ If you found this project helpful, consider giving it a star!
