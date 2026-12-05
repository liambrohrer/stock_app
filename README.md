# Tracking and Predicting Stock Prices

This project fetches daily prices and Alpha Vantage news sentiment for AAPL,
MSFT, and NVDA.

## News sentiment pipeline

The scheduled workflow runs `news_sentiment.py` after fetching prices. It
requests up to 1,000 recent articles per stock, saves deduplicated source
articles and ticker-specific sentiment scores to `news_articles.csv`, and
aggregates relevance-weighted daily scores in `daily_sentiment.csv`.
`results.py` adds the most recent available news score, article count, and a
coarse positive/neutral/negative label to each stock in
`latest_stock_data.json`. It also fits an ARIMAX-style SARIMAX(1,0,0) model
to next-session returns, using the latest known daily sentiment as an external
input. The JSON includes the predicted return, implied closing price, a 95%
model interval, and training sample count. If there are fewer than 10 sessions
with news coverage, it falls back to a price-only ARIMA forecast and marks the
sentiment status as unavailable. At least 30 price sessions are required.

The workflow uses the existing `ALPHA_VANTAGE_API_KEY` GitHub Actions secret.
Alpha Vantage currently lists `NEWS_SENTIMENT` as a premium API function, so
the key must have access to that endpoint. If fetching news fails, the workflow
keeps the scheduled price update running and can use previously saved news
files. The sentiment label is a descriptive signal, not a validated return
forecast; evaluate it against future price data before using it for decisions.
