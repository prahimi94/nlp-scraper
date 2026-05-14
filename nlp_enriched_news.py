#!/usr/bin/env python3
"""
NLP-Enriched News Intelligence Engine

Reads articles from the SQLite database produced by scraper_news.py and runs
four NLP stages on each one:

  1. Entity detection   — SpaCy NER (ORG entities)
  2. Topic detection    — trained Logistic-Regression classifier (topic_classifier.pkl)
  3. Sentiment analysis — NLTK VADER (pre-trained, no training data needed)
  4. Scandal detection  — cosine distance between SpaCy word-vector embeddings
                          of scandal keywords and ORG-containing sentences

Results are written to results/enhanced_news.csv.

Usage:
    python nlp_enriched_news.py
"""

import os
import re
import sqlite3
import ssl
import sys

# macOS ships without valid root certificates for Python; patch before NLTK downloads
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

import joblib
import nltk
import numpy as np
import pandas as pd
import spacy
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem import PorterStemmer
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.metrics.pairwise import cosine_similarity

# ── NLTK data ─────────────────────────────────────────────────────────────────
for pkg in ("vader_lexicon", "punkt", "punkt_tab", "stopwords"):
    nltk.download(pkg, quiet=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
DB_PATH     = os.path.join("data", "articles.db")
MODEL_PATH  = "topic_classifier.pkl"
OUTPUT_PATH = os.path.join("results", "enhanced_news.csv")

# ── Scandal keywords ──────────────────────────────────────────────────────────
# Chosen to be specific to *corporate-caused* environmental harm.
# We deliberately exclude generic natural-disaster words ("flood", "hurricane",
# "wildfire") that carry no corporate-fault implication, to avoid false positives.
SCANDAL_KEYWORDS = [
    "oil spill",
    "chemical contamination",
    "toxic waste",
    "industrial pollution",
    "deforestation",
    "hazardous waste dumping",
    "water contamination",
    "radioactive leak",
    "ecological disaster",
    "sewage leak",
    "industrial discharge",
    "illegal dumping",
    "environmental violation",
    "forest destruction",
    "marine pollution",
    "soil contamination",
    "carbon emissions fraud",
    "pipeline leak",
    "mining disaster",
    "factory pollution",
]

# ── Text preprocessing (must match results/training_model.py exactly) ─────────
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

# ── Sentiment helpers ─────────────────────────────────────────────────────────

def sentiment_label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"

# ── Scandal detection ─────────────────────────────────────────────────────────

def build_keyword_vectors(nlp) -> np.ndarray:
    """Pre-compute 300-d SpaCy vectors for all scandal keywords."""
    vecs = []
    for kw in SCANDAL_KEYWORDS:
        doc = nlp(kw)
        if doc.has_vector:
            vecs.append(doc.vector)
    return np.array(vecs)          # shape: (n_keywords, 300)


def compute_scandal_distance(
    body: str,
    orgs: list,
    nlp,
    kw_vectors: np.ndarray,
) -> tuple:
    """
    Compute the minimum cosine distance between any scandal keyword embedding
    and any sentence in `body` that contains at least one ORG entity.

    Cosine distance = 1 - cosine_similarity.
    Range: 0 (identical direction) … 1 (orthogonal).

    A *lower* score means the sentence is semantically closer to the scandal
    keywords, i.e., the article is more likely to describe an environmental
    disaster.  Top-10 articles are those with the **lowest** scandal_distance.

    Returns
    -------
    (scandal_distance: float, flagged_entities: list[str])
    """
    if not orgs or kw_vectors.size == 0:
        return 1.0, []

    orgs_lower   = [o.lower() for o in orgs]
    sentences    = sent_tokenize(body)
    org_sents    = [s for s in sentences if any(o in s.lower() for o in orgs_lower)]

    if not org_sents:
        return 1.0, []

    min_dist       = 1.0
    flagged: list  = []

    for sent in org_sents:
        doc = nlp(sent)
        if not doc.has_vector:
            continue
        sent_vec = doc.vector.reshape(1, -1)

        # cosine_similarity returns values in [-1, 1]; clamp to [0, 1]
        sims     = cosine_similarity(sent_vec, kw_vectors)[0]
        max_sim  = float(np.clip(sims.max(), 0.0, 1.0))
        dist     = 1.0 - max_sim

        if dist < min_dist:
            min_dist = dist

        # Mark entities whose sentence is very close to a scandal keyword
        if max_sim >= 0.45:
            for org in orgs:
                if org.lower() in sent.lower() and org not in flagged:
                    flagged.append(org)

    return round(min_dist, 6), flagged

# ── Database loading ──────────────────────────────────────────────────────────

def load_articles() -> pd.DataFrame:
    if not os.path.exists(DB_PATH):
        sys.exit(
            f"Database not found at {DB_PATH}.\n"
            "Run  python scraper_news.py  first."
        )
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql_query(
        "SELECT id, uuid, url, date, headline, body FROM articles ORDER BY date DESC",
        conn,
    )
    conn.close()
    return df

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> pd.DataFrame:
    # Load NLP models
    print("Loading SpaCy model (en_core_web_md) …")
    try:
        nlp = spacy.load("en_core_web_md")
    except OSError:
        sys.exit(
            "SpaCy model not found.\n"
            "Install it with:  python -m spacy download en_core_web_md"
        )

    print("Loading topic classifier …")
    if not os.path.exists(MODEL_PATH):
        sys.exit(
            f"Model not found at {MODEL_PATH}.\n"
            "Train it with:  python results/training_model.py"
        )
    classifier = joblib.load(MODEL_PATH)

    print("Initialising VADER sentiment analyser …")
    sia = SentimentIntensityAnalyzer()

    print("Pre-computing scandal keyword embeddings …")
    kw_vectors = build_keyword_vectors(nlp)

    articles = load_articles()
    print(f"Processing {len(articles)} articles …\n")

    records = []

    for _, row in articles.iterrows():
        url      = row["url"]
        headline = " ".join(str(row["headline"]).split())
        body     = " ".join(str(row["body"]).split())
        full     = f"{headline}. {body}"

        print(f"\nEnriching {url}:")
        print("  Cleaning document ...")

        # ── 1. Entity detection ───────────────────────────────────────────────
        print("  ---------- Detect entities ----------")
        doc  = nlp(body[:100_000])   # SpaCy has an internal token limit
        orgs = sorted({
            ent.text.strip()
            for ent in doc.ents
            if ent.label_ == "ORG" and len(ent.text.strip()) > 2
        })

        if orgs:
            preview = " and ".join(orgs[:5]) + (" ..." if len(orgs) > 5 else "")
            print(f"  Detected {len(orgs)} companies which are {preview}")
        else:
            print("  No organisations detected")

        # ── 2. Topic detection ────────────────────────────────────────────────
        print("  ---------- Topic detection ----------")
        print("  Text preprocessing ...")
        topic = classifier.predict([preprocess(full)])[0]
        print(f"  The topic of the article is: {topic}")

        # ── 3. Sentiment analysis ─────────────────────────────────────────────
        print("  ---------- Sentiment analysis ----------")
        scores   = sia.polarity_scores(full)
        compound = round(scores["compound"], 4)
        label    = sentiment_label(compound)
        short_h  = headline[:60] + ("..." if len(headline) > 60 else "")
        print(f'  The article "{short_h}" has a {label} sentiment')

        # ── 4. Scandal detection ──────────────────────────────────────────────
        print("  ---------- Scandal detection ----------")
        print("  Computing embeddings and distance ...")
        dist, scandal_ents = compute_scandal_distance(body, orgs, nlp, kw_vectors)

        if scandal_ents:
            for ent in scandal_ents:
                print(f"  Environmental scandal detected for {ent}")
        else:
            print(f"  No environmental scandal detected (distance: {dist:.4f})")

        records.append({
            "uuid":             row["uuid"],
            "url":              url,
            "date":             row["date"],
            "headline":         headline,
            "body":             body,
            "org":              orgs,
            "topics":           [topic],
            "sentiment":        compound,
            "scandal_distance": dist,
            "top_10":           False,
        })

    df_out = pd.DataFrame(records)

    # Flag top-10 articles closest to scandal keywords (smallest cosine distance)
    if len(df_out) >= 10:
        top10_idx = df_out.nsmallest(10, "scandal_distance").index
        df_out.loc[top10_idx, "top_10"] = True

    # Prepend an explicit 1-based row number so row count is always visible
    df_out.insert(0, "row_number", range(1, len(df_out) + 1))

    os.makedirs("results", exist_ok=True)
    df_out.to_csv(OUTPUT_PATH, index=False)

    print(f"\n\nResults saved → {OUTPUT_PATH}")
    print(f"Articles processed : {len(df_out)}")
    print("\nTop 10 scandal-flagged articles:")
    for i, h in enumerate(df_out[df_out["top_10"]]["headline"].tolist(), 1):
        print(f"  {i}. {h[:80]}")

    return df_out


if __name__ == "__main__":
    main()
