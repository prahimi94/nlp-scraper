# NLP-Enriched News Intelligence Platform

A pipeline that scrapes news articles and enriches them with entity detection, topic classification, sentiment analysis, and environmental-scandal detection.

---

## Project structure

```
.
├── data/
│   ├── articles.db          ← SQLite database created by the scraper
│   ├── bbc_news_train.csv   ← BBC News training dataset (provided)
│   └── bbc_news_tests.csv   ← BBC News test dataset (provided)
├── results/
│   ├── training_model.py    ← trains topic_classifier.pkl + learning_curves.png
│   ├── enhanced_news.csv    ← NLP output produced by nlp_enriched_news.py
│   └── learning_curves.png  ← generated after training
├── nlp_enriched_news.py     ← NLP engine
├── scraper_news.py          ← news scraper
├── topic_classifier.pkl     ← serialised model (generated after training)
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md

# NLTK — use the SSL-safe form (required on macOS without patched certificates)
python -c "import ssl; ssl._create_default_https_context = ssl._create_unverified_context; import nltk; [nltk.download(p) for p in ('vader_lexicon','punkt','punkt_tab','stopwords')]"
```

---

## Usage

### 1 — Scrape articles

```bash
python scraper_news.py
```

Fetches articles from 27 RSS feeds (BBC, Sky News, NPR, Al Jazeera, The Guardian) and stores them in `data/articles.db`.  Run until you have at least 300 articles.  Output format:

```
1. scraping <URL>
        requesting ...
        parsing ...
        saved in data/articles.db
```

### 2 — Train the topic classifier

```bash
python results/training_model.py
```

Trains on `data/bbc_news_train.csv`, evaluates on `data/bbc_news_tests.csv`, and writes:
- `topic_classifier.pkl` — the serialised Pipeline
- `results/learning_curves.png` — training vs. validation curves

### 3 — Run the NLP engine

```bash
python nlp_enriched_news.py
```

Processes every article in the database and writes `results/enhanced_news.csv`.

---

## Output schema — `results/enhanced_news.csv`

| Column             | Type          | Description |
|--------------------|---------------|-------------|
| `uuid`             | str           | Unique article identifier |
| `url`              | str           | Article URL |
| `date`             | date          | Publication date |
| `headline`         | str           | Article headline |
| `body`             | str           | Article body text |
| `org`              | list[str]     | Detected ORG entities (companies / organisations) |
| `topics`           | list[str]     | Predicted topic label |
| `sentiment`        | float         | VADER compound score (−1 … +1) |
| `scandal_distance` | float         | Cosine distance to nearest scandal keyword (0 = closest) |
| `top_10`           | bool          | True for the 10 articles with the lowest scandal_distance |

---

## NLP pipeline

### 1. Entity detection

SpaCy `en_core_web_md` NER is run on the article body. Only entities labelled `ORG` (companies, organisations, agencies) are retained. The model provides robust, context-aware recognition trained on the OntoNotes 5 corpus.

### 2. Topic classification

**Architecture:** a scikit-learn `Pipeline` of TF-IDF vectoriser + multinomial Logistic Regression.

**Preprocessing** (applied identically at train and inference time):
1. Lowercase
2. Remove punctuation and digits
3. Word tokenisation (NLTK `word_tokenize`)
4. Stop-word removal (NLTK English list)
5. Porter stemming

**Training data:** BBC News dataset (1 489 train / 734 test articles, 5 categories).

**Test accuracy:** >= 95 % — see `results/learning_curves.png` for evidence that the model converges without overfitting (training and validation curves both plateau at high accuracy with a small gap).

### 3. Sentiment analysis

NLTK **VADER** (Valence Aware Dictionary and sEntiment Reasoner) is used as a pre-trained model because:
- No labelled news-sentiment data is required.
- VADER is specifically tuned for short, informal text and handles punctuation, capitalisation, and intensifiers correctly.
- The `compound` score (range −1 … +1) provides a single numeric summary: >= 0.05 → positive, <= −0.05 → negative, otherwise neutral.

### 4. Scandal detection

#### Keywords

Twenty phrases specifically associated with **corporate-caused** environmental disasters:

```
oil spill, chemical contamination, toxic waste, industrial pollution,
deforestation, hazardous waste dumping, water contamination,
radioactive leak, ecological disaster, sewage leak, industrial discharge,
illegal dumping, environmental violation, forest destruction,
marine pollution, soil contamination, carbon emissions fraud,
pipeline leak, mining disaster, factory pollution
```

Generic natural-disaster words ("flood", "hurricane", "earthquake") are intentionally excluded to avoid flagging events with no corporate fault.

#### Embeddings

**SpaCy `en_core_web_md` word vectors** — 300-dimensional GloVe embeddings trained on Common Crawl text (roughly 840 billion tokens).  A document/sentence vector is the mean of the token vectors in that text.

Why GloVe / SpaCy `md` vectors?
- **Semantic richness**: GloVe captures global word-cooccurrence statistics, so semantically related words (e.g., *spill*, *leak*, *discharge*) have similar vector directions.
- **Practical size**: the `md` model is 43 MB — feasible on any machine without a GPU.
- **No extra library**: SpaCy loads the vectors natively; no separate download or model is needed beyond `en_core_web_md`.

#### Distance metric

**Cosine distance** = 1 − cosine_similarity.

For each article we:
1. Tokenise the body into sentences.
2. Keep only sentences that contain at least one detected ORG entity.
3. Compute the SpaCy sentence vector for each such sentence.
4. Compute cosine similarity between that sentence vector and every keyword vector.
5. Convert the maximum similarity to a distance: `dist = 1 − max_sim`.
6. Take the **minimum distance** across all ORG-containing sentences as the article's `scandal_distance`.

Why cosine distance (not edit distance or Euclidean)?
- **Direction not magnitude**: cosine similarity measures the angle between vectors, ignoring document length. Two texts discussing "pollution" will point in similar directions regardless of word count.
- **Standard for dense embeddings**: cosine distance is the de-facto choice for comparing word/sentence embeddings in the NLP literature.
- **Interpretable**: 0 = semantically identical to a keyword phrase, 1 = completely unrelated.

#### Unified metric and Top-10

The `scandal_distance` column stores the minimum cosine distance across all keyword-sentence pairs for that article.  The 10 articles with the **smallest** `scandal_distance` are flagged `top_10 = True` — they are the articles whose content is semantically closest to environmental disaster vocabulary.

---

## News source

**RSS feeds** from BBC News, Sky News, NPR, Al Jazeera, and The Guardian.

RSS was chosen because:
- No scraping of HTML page structure is needed to discover article URLs.
- All major broadcasters provide publicly accessible feeds.
- Date metadata is available directly in the feed, enabling easy time-window filtering (last 7 days).

Full article text is downloaded and extracted via BeautifulSoup (targeting `<article>`, common content-body classes, and `<main>` as fallback).
