#!/usr/bin/env python3
"""
News Scraper — NLP-Enriched News Intelligence Platform
Scrapes articles from multiple RSS feeds and stores them in a SQLite database.

Usage:
    python scraper_news.py
"""

import os
import sqlite3
import ssl
import time
import uuid
from datetime import datetime, timedelta, timezone

# macOS Python ships without valid root certs; patch SSL before any network call
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

import feedparser
import requests
from bs4 import BeautifulSoup

# Suppress the InsecureRequestWarning that comes with verify=False
requests.packages.urllib3.disable_warnings(
    requests.packages.urllib3.exceptions.InsecureRequestWarning
)

# ── Configuration ─────────────────────────────────────────────────────────────

DB_PATH = os.path.join("data", "articles.db")
TARGET_ARTICLES = 300
DAYS_BACK = 7
REQUEST_DELAY = 1.0  # seconds between page downloads

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# Diverse RSS feeds covering Tech, Sport, Business, Entertainment, Politics
RSS_FEEDS = [
    # BBC — per category
    "http://feeds.bbci.co.uk/news/rss.xml",
    "http://feeds.bbci.co.uk/news/world/rss.xml",
    "http://feeds.bbci.co.uk/news/technology/rss.xml",
    "http://feeds.bbci.co.uk/news/business/rss.xml",
    "http://feeds.bbci.co.uk/news/sport/rss.xml",
    "http://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
    "http://feeds.bbci.co.uk/news/politics/rss.xml",
    "http://feeds.bbci.co.uk/news/health/rss.xml",
    "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    # Sky News
    "https://feeds.skynews.com/feeds/rss/home.xml",
    "https://feeds.skynews.com/feeds/rss/technology.xml",
    "https://feeds.skynews.com/feeds/rss/business.xml",
    "https://feeds.skynews.com/feeds/rss/politics.xml",
    "https://feeds.skynews.com/feeds/rss/entertainment.xml",
    "https://feeds.skynews.com/feeds/rss/world.xml",
    "https://feeds.skynews.com/feeds/rss/us.xml",
    # NPR
    "https://feeds.npr.org/1001/rss.xml",
    "https://feeds.npr.org/1014/rss.xml",
    "https://feeds.npr.org/1019/rss.xml",
    "https://feeds.npr.org/1025/rss.xml",
    "https://feeds.npr.org/1048/rss.xml",
    # Al Jazeera
    "https://www.aljazeera.com/xml/rss/all.xml",
    # The Guardian
    "https://www.theguardian.com/world/rss",
    "https://www.theguardian.com/uk/technology/rss",
    "https://www.theguardian.com/uk/business/rss",
    "https://www.theguardian.com/uk/sport/rss",
    "https://www.theguardian.com/politics/rss",
    "https://www.theguardian.com/culture/rss",
]

# ── Database helpers ──────────────────────────────────────────────────────────

def init_db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            uuid      TEXT    UNIQUE NOT NULL,
            url       TEXT    UNIQUE NOT NULL,
            date      TEXT    NOT NULL,
            headline  TEXT    NOT NULL,
            body      TEXT    NOT NULL,
            source    TEXT
        )
    """)
    conn.commit()
    return conn


def url_exists(conn: sqlite3.Connection, url: str) -> bool:
    return conn.execute("SELECT 1 FROM articles WHERE url = ?", (url,)).fetchone() is not None


def insert_article(conn, art_uuid, url, date, headline, body, source) -> bool:
    try:
        conn.execute(
            "INSERT INTO articles (uuid, url, date, headline, body, source) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (art_uuid, url, date, headline, body, source),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False


def count_articles(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]

# ── Article text extraction ───────────────────────────────────────────────────

def extract_body(url: str) -> str | None:
    """Download an article page and extract its main text via BeautifulSoup."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15, verify=False)
        resp.raise_for_status()
    except requests.RequestException:
        return None

    soup = BeautifulSoup(resp.content, "lxml")

    # Strip boilerplate
    for tag in soup(["script", "style", "nav", "header", "footer",
                     "aside", "figure", "figcaption", "noscript"]):
        tag.decompose()

    # Strategy 1 — semantic <article> tag
    container = soup.find("article")

    # Strategy 2 — common content-body class names
    if container is None:
        for cls in (
            "article-body", "article__body", "story-body", "story__body",
            "post-content", "entry-content", "main-content", "content__body",
            "article-content", "ArticleBody", "article_body",
        ):
            container = soup.find(class_=cls) or soup.find(id=cls)
            if container:
                break

    # Strategy 3 — fall back to <main>
    if container is None:
        container = soup.find("main")

    target = container or soup
    paragraphs = [
        p.get_text(" ", strip=True)
        for p in target.find_all("p")
        if len(p.get_text(strip=True)) > 40
    ]
    body = " ".join(paragraphs)
    return body if len(body) > 200 else None

# ── Feed parsing ──────────────────────────────────────────────────────────────

def _parse_entry_date(entry) -> datetime:
    for attr in ("published_parsed", "updated_parsed"):
        val = getattr(entry, attr, None)
        if val:
            return datetime(*val[:6], tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def scrape_feeds(conn: sqlite3.Connection) -> None:
    cutoff = datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)
    article_counter = 0

    for feed_url in RSS_FEEDS:
        if count_articles(conn) >= TARGET_ARTICLES:
            print(f"\nTarget of {TARGET_ARTICLES} articles reached. Stopping.")
            break

        print(f"\n=== Feed: {feed_url} ===")
        try:
            feed = feedparser.parse(feed_url)
        except Exception as exc:
            print(f"  Could not parse feed: {exc}")
            continue

        source = feed.feed.get("title", feed_url)

        for entry in feed.entries:
            if count_articles(conn) >= TARGET_ARTICLES:
                break

            url = (entry.get("link") or "").strip()
            if not url:
                continue
            if url_exists(conn, url):
                continue

            pub_date = _parse_entry_date(entry)
            if pub_date < cutoff:
                continue

            headline = (entry.get("title") or "").strip()
            if not headline:
                continue

            article_counter += 1
            print(f"\n{article_counter}. scraping {url}")
            print("        requesting ...")

            body = extract_body(url)
            if not body:
                print("        skipped (no extractable content)")
                article_counter -= 1
                time.sleep(REQUEST_DELAY)
                continue

            print("        parsing ...")
            saved = insert_article(
                conn,
                str(uuid.uuid4()),
                url,
                pub_date.strftime("%Y-%m-%d"),
                headline,
                body,
                source,
            )
            if saved:
                print(f"        saved in {DB_PATH}")
            else:
                print("        duplicate, skipped")
                article_counter -= 1

            time.sleep(REQUEST_DELAY)

# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    conn = init_db()
    existing = count_articles(conn)
    if existing:
        print(f"Database already contains {existing} articles. Collecting more...")

    scrape_feeds(conn)

    total = count_articles(conn)
    print(f"\n=== Done. Total articles in database: {total} ===")
    if total < TARGET_ARTICLES:
        print(
            f"WARNING: Only {total} articles collected (target: {TARGET_ARTICLES}).\n"
            "Add more RSS feeds to RSS_FEEDS or increase DAYS_BACK and re-run."
        )
    conn.close()


if __name__ == "__main__":
    main()
