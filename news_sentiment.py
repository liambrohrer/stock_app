"""Collect stock news from RSS and score it locally with FinBERT."""

from datetime import datetime, timedelta, timezone
import calendar
import html
import os
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo

import feedparser
import pandas as pd
import requests
from transformers import pipeline


SYMBOLS = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
}
DATA_DIR = Path(__file__).resolve().parent
ARTICLES_FILE = DATA_DIR / "news_articles.csv"
DAILY_FILE = DATA_DIR / "daily_sentiment.csv"
RSS_URL = "https://news.google.com/rss/search"
MODEL_NAME = os.environ.get("FINBERT_MODEL", "ProsusAI/finbert")
MARKET_TIMEZONE = ZoneInfo("America/New_York")
LOOKBACK_DAYS = 180


def clean_text(value: str) -> str:
    """Remove simple markup from RSS summaries before classification/storage."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", value or ""))).strip()


def fetch_feed(symbol: str, company: str, cutoff: datetime) -> list[dict]:
    query = f'("{symbol}" OR "{company}") stock after:{cutoff.date().isoformat()}'
    response = requests.get(
        RSS_URL,
        params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        headers={"User-Agent": "stock-app-news-sentiment/1.0"},
        timeout=30,
    )
    response.raise_for_status()
    feed = feedparser.parse(response.content)
    if feed.bozo and not feed.entries:
        raise RuntimeError(f"Could not parse the {symbol} RSS feed: {feed.bozo_exception}")

    rows = []
    for entry in feed.entries:
        published_parts = entry.get("published_parsed") or entry.get("updated_parsed")
        if not published_parts:
            continue
        published = datetime.fromtimestamp(
            calendar.timegm(published_parts), tz=timezone.utc
        )
        if published < cutoff:
            continue

        title = clean_text(entry.get("title", ""))
        summary = clean_text(entry.get("summary", ""))
        url = entry.get("link", "").strip()
        if not title or not url:
            continue
        source_info = entry.get("source") or {}
        source = source_info.get("title", "") if isinstance(source_info, dict) else str(source_info)
        rows.append({
            "ticker": symbol,
            "published_at": published.isoformat(),
            "date": published.astimezone(MARKET_TIMEZONE).date().isoformat(),
            "title": title,
            "source": clean_text(source),
            "url": url,
            "summary": summary,
            "text_for_sentiment": f"{title}. {summary}".strip(),
        })
    return rows


def score_articles(rows: list[dict]) -> None:
    """Add a signed probability score (-1 to +1) using a local FinBERT model."""
    if not rows:
        return

    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=-1,
    )
    texts = [row["text_for_sentiment"][:4000] for row in rows]
    predictions = classifier(
        texts,
        batch_size=8,
        truncation=True,
        max_length=512,
        top_k=None,
    )
    for row, prediction in zip(rows, predictions):
        if isinstance(prediction, dict):
            prediction = [prediction]
        probabilities = {
            result["label"].lower(): float(result["score"])
            for result in prediction
        }
        row["sentiment_score"] = max(-1.0, min(
            1.0, probabilities.get("positive", 0.0) - probabilities.get("negative", 0.0)
        ))
        # The RSS query is scoped to the ticker/company, so all matched stories
        # receive equal relevance weight in the daily aggregation.
        row["relevance_score"] = 1.0


def main() -> None:
    cutoff = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)
    new_rows = []
    failures = []
    for index, (symbol, company) in enumerate(SYMBOLS.items()):
        try:
            new_rows.extend(fetch_feed(symbol, company, cutoff))
        except (requests.RequestException, RuntimeError, ValueError) as error:
            failures.append(f"{symbol}: {error}")
            print(f"Warning: {failures[-1]}")
        if index < len(SYMBOLS) - 1:
            time.sleep(2)

    if not new_rows and failures:
        raise RuntimeError("All news feeds failed; existing sentiment files were left unchanged.")
    if not new_rows:
        print("No recent RSS articles found; existing sentiment files were left unchanged.")
        return

    score_articles(new_rows)
    columns = [
        "ticker", "published_at", "date", "title", "source", "url", "summary",
        "sentiment_score", "relevance_score",
    ]
    fresh = pd.DataFrame(new_rows)[columns]
    if ARTICLES_FILE.exists():
        old = pd.read_csv(ARTICLES_FILE)
        fresh = pd.concat([old, fresh], ignore_index=True)

    fresh = fresh.drop_duplicates(subset=["ticker", "url"], keep="last").sort_values(
        ["ticker", "published_at"]
    )
    fresh.to_csv(ARTICLES_FILE, index=False)

    fresh["weighted_score"] = fresh["sentiment_score"] * fresh["relevance_score"]
    daily = (
        fresh.groupby(["ticker", "date"], as_index=False)
        .agg(weighted_score=("weighted_score", "sum"),
             relevance=("relevance_score", "sum"),
             article_count=("url", "nunique"))
    )
    daily["sentiment_score"] = (
        daily["weighted_score"] / daily["relevance"].where(daily["relevance"] != 0)
    ).fillna(0).clip(-1, 1)
    daily["sentiment_signal"] = daily["sentiment_score"].map(
        lambda value: "positive" if value >= 0.15
        else "negative" if value <= -0.15 else "neutral"
    )
    daily = daily[["ticker", "date", "sentiment_score", "article_count", "sentiment_signal"]]
    daily.to_csv(DAILY_FILE, index=False)
    print(f"Saved {len(fresh)} articles to {ARTICLES_FILE}")
    print(f"Saved daily sentiment to {DAILY_FILE}")


if __name__ == "__main__":
    main()
