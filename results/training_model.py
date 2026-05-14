#!/usr/bin/env python3
"""
Topic Classifier Training Script — NLP-Enriched News Intelligence Platform

Trains a multi-class text classifier on the BBC News dataset.
Categories: Tech, Sport, Business, Entertainment, Politics

Output:
    ../topic_classifier.pkl   — trained Pipeline (TF-IDF + Logistic Regression)
    learning_curves.png       — saved in this results/ folder

Requirement:
    Test accuracy > 95 %

Usage:
    python results/training_model.py
"""

import os
import re
import ssl
import sys

# macOS ships without valid root certificates for Python; patch before NLTK downloads
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

import joblib
import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline

# ── NLTK data ─────────────────────────────────────────────────────────────────
for pkg in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(pkg, quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(RESULTS_DIR)
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")

TRAIN_CSV    = os.path.join(DATA_DIR, "bbc_news_train.csv")
TEST_CSV     = os.path.join(DATA_DIR, "bbc_news_tests.csv")
MODEL_PATH   = os.path.join(PROJECT_ROOT, "topic_classifier.pkl")
CURVES_PATH  = os.path.join(RESULTS_DIR, "learning_curves.png")

# Map dataset category strings → project canonical labels
CATEGORY_MAP = {
    "tech":          "Tech",
    "sport":         "Sport",
    "business":      "Business",
    "entertainment": "Entertainment",
    "politics":      "Politics",
}

# ── Text preprocessing ────────────────────────────────────────────────────────
_stemmer    = PorterStemmer()
_stop_words = set(stopwords.words("english"))


def preprocess(text: str) -> str:
    """Lowercase → strip non-alpha → tokenise → remove stop words → stem."""
    text   = text.lower()
    text   = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [
        _stemmer.stem(t)
        for t in tokens
        if t not in _stop_words and len(t) > 2
    ]
    return " ".join(tokens)

# ── Dataset loading ───────────────────────────────────────────────────────────

def load_data() -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return (X_train, X_test, y_train, y_test) as Series of processed text."""
    if not os.path.exists(TRAIN_CSV):
        sys.exit(f"ERROR: Training data not found at {TRAIN_CSV}")
    if not os.path.exists(TEST_CSV):
        sys.exit(f"ERROR: Test data not found at {TEST_CSV}")

    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    # Normalise column names (some CSVs have a leading index column)
    for df in (train_df, test_df):
        df.columns = df.columns.str.strip()
        if df.columns[0] not in ("ArticleId", "Text", "Category"):
            df.drop(df.columns[0], axis=1, inplace=True)

    train_df["Category"] = train_df["Category"].str.strip().str.lower().map(CATEGORY_MAP)
    test_df["Category"]  = test_df["Category"].str.strip().str.lower().map(CATEGORY_MAP)

    train_df.dropna(subset=["Text", "Category"], inplace=True)
    test_df.dropna(subset=["Text", "Category"], inplace=True)

    print(f"Train articles : {len(train_df)}")
    print(f"Test  articles : {len(test_df)}")
    print(f"Category distribution (train):\n{train_df['Category'].value_counts()}\n")

    print("Preprocessing text …")
    X_train = train_df["Text"].apply(preprocess)
    X_test  = test_df["Text"].apply(preprocess)
    y_train = train_df["Category"]
    y_test  = test_df["Category"]

    return X_train, X_test, y_train, y_test

# ── Learning curves ───────────────────────────────────────────────────────────

def plot_learning_curves(pipeline, X: pd.Series, y: pd.Series) -> None:
    print("\nGenerating learning curves (this may take a few minutes) …")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sizes, train_sc, val_sc = learning_curve(
        pipeline, X, y,
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )

    tmean, tstd = train_sc.mean(axis=1), train_sc.std(axis=1)
    vmean, vstd = val_sc.mean(axis=1),   val_sc.std(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(sizes, tmean, "o-", color="royalblue", label="Training score")
    ax.fill_between(sizes, tmean - tstd, tmean + tstd, alpha=0.12, color="royalblue")
    ax.plot(sizes, vmean, "o-", color="tomato",    label="Cross-validation score")
    ax.fill_between(sizes, vmean - vstd, vmean + vstd, alpha=0.12, color="tomato")
    ax.set_xlabel("Training set size")
    ax.set_ylabel("Accuracy")
    ax.set_title("Learning Curves — Topic Classifier (TF-IDF + Logistic Regression)")
    ax.legend(loc="lower right")
    ax.set_ylim(0.5, 1.05)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(CURVES_PATH, dpi=150)
    plt.close()
    print(f"Learning curves saved → {CURVES_PATH}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> Pipeline:
    X_train, X_test, y_train, y_test = load_data()

    # Build pipeline: TF-IDF bigrams + Logistic Regression
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=15_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=10,
            solver="lbfgs",
            max_iter=2_000,
            random_state=42,
        )),
    ])

    print("Training classifier …")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy : {acc:.4f}")
    print(classification_report(y_test, y_pred))

    if acc >= 0.95:
        print(f"✓  Accuracy {acc:.2%} meets the > 95 % requirement.")
    else:
        print(f"✗  Accuracy {acc:.2%} is below the 95 % requirement.")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")

    # Plot learning curves on the full available dataset
    all_X = pd.concat([X_train, X_test])
    all_y = pd.concat([y_train, y_test])
    plot_learning_curves(pipeline, all_X, all_y)

    return pipeline


if __name__ == "__main__":
    main()
