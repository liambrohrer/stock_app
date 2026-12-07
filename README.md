# Tracking and Predicting Stock Prices

This project fetches daily prices for AAPL, MSFT, and NVDA, then collects
company-related stories from Google News RSS and scores them locally with
FinBERT.

## News sentiment pipeline

The scheduled workflow runs `news_sentiment.py` after fetching prices. It
collects RSS headlines and summaries for the last 180 days, saves deduplicated
articles and locally calculated ticker-specific scores to `news_articles.csv`,
and aggregates daily scores in `daily_sentiment.csv`. The sentiment score is
FinBERT's positive probability minus its negative probability, from -1 to +1.
`results.py` adds the most recent available news score, article count, and a
coarse positive/neutral/negative label to each stock in
`latest_stock_data.json`. It also fits an ARIMAX-style SARIMAX(1,0,0) model
to next-session returns, using the latest known daily sentiment as an external
input. The JSON includes the predicted return, implied closing price, a 95%
model interval, and training sample count. If there are fewer than 3 sessions
with news coverage, it falls back to a price-only ARIMA forecast and marks the
sentiment status as unavailable. At least 30 price sessions are required.

Each forecast is saved in `forecast_history.csv`. On the next successful price
update, the app matches the forecast with the next observed trading-session
close and records signed error, absolute error, absolute percentage error,
direction accuracy, and whether the actual close fell within the 95% interval.
The cumulative records are also published in `forecast_history.json` for the
website's error-over-time chart. Only resolved forecasts contribute to error
metrics.

The `ALPHA_VANTAGE_API_KEY` secret is still used for stock prices, but news
collection and scoring no longer call Alpha Vantage's news endpoint. RSS feeds
usually provide headlines and summaries rather than full article text, and the
first run can only score stories returned by the feed; later runs accumulate
daily history. The scheduled job keeps price updates running if a feed or model
download fails. FinBERT's published model card lists a CC BY-NC-SA 4.0 license;
review its terms before using the model commercially. Sentiment is an input to
the forecast, not a validated return predictor.
