"""Fetch Alpha Vantage news sentiment and maintain daily ticker aggregates."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import pandas as pd
import requests


API_KEY = os.environ.get("ALPHA_VANTAGE_API_KEY")
SYMBOLS = ("AAPL", "MSFT", "NVDA")
DATA_DIR = Path(__file__).resolve().parent
ARTICLES_FILE = DATA_DIR / "news_articles.csv"
DAILY_FILE = DATA_DIR / "daily_sentiment.csv"
API_URL = "https://www.alphavantage.co/query"
MARKET_TIMEZONE = ZoneInfo("America/New_York")


def fetch_articles(symbol: str, start: datetime) -> list[dict]:
    response = requests.get(
        API_URL,
        params={
            "function": "NEWS_SENTIMENT",
            "tickers": symbol,
            "time_from": start.strftime("%Y%m%dT%H%M"),
            "limit": 1000,
            "apikey": API_KEY,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if "feed" not in payload:
        message = (
            payload.get("Note")
            or payload.get("Information")
            or payload.get("Error Message")
            or json.dumps(payload)
        )
        raise RuntimeError(f"Alpha Vantage news request for {symbol} failed: {message}")

    rows = []
    for article in payload["feed"]:
        ticker_data = next(
            (item for item in article.get("ticker_sentiment", [])
             if item.get("ticker") == symbol),
            None,
        )
        if ticker_data is None:
            continue
        published = datetime.strptime(
            article["time_published"], "%Y%m%dT%H%M%S"
        ).replace(tzinfo=timezone.utc)
        rows.append({
            "ticker": symbol,
            "published_at": published.isoformat(),
            "date": published.astimezone(MARKET_TIMEZONE).date().isoformat(),
            "title": article.get("title", ""),
            "source": article.get("source", ""),
            "url": article.get("url", ""),
            "summary": article.get("summary", ""),
            "sentiment_score": float(ticker_data["ticker_sentiment_score"]),
            "relevance_score": float(ticker_data["relevance_score"]),
        })
    return rows


def main() -> None:
    if not API_KEY:
        raise RuntimeError("Set ALPHA_VANTAGE_API_KEY to fetch news sentiment.")

    # About 100 trading sessions of coverage, with room for weekends/holidays.
    cutoff = datetime.now(timezone.utc) - timedelta(days=180)
    all_rows = []
    for index, symbol in enumerate(SYMBOLS):
        all_rows.extend(fetch_articles(symbol, cutoff))
        if index < len(SYMBOLS) - 1:
            time.sleep(6)

    columns = [
        "ticker", "published_at", "date", "title", "source", "url", "summary",
        "sentiment_score", "relevance_score",
    ]
    fresh = pd.DataFrame(all_rows, columns=columns)
    if ARTICLES_FILE.exists():
        old = pd.read_csv(ARTICLES_FILE)
        fresh = pd.concat([old, fresh], ignore_index=True)
    if fresh.empty:
        print("No news articles returned; existing sentiment files left unchanged.")
        return

    fresh = fresh.drop_duplicates(subset=["ticker", "url"]).sort_values(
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
    daily["sentiment_score"] = daily["weighted_score"] / daily["relevance"].where(daily["relevance"] != 0)
    daily["sentiment_score"] = daily["sentiment_score"].fillna(0).clip(-1, 1)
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
