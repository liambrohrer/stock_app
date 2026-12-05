from pathlib import Path
import json

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


STOCK_NAMES = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
}

DATA_DIR = Path(__file__).resolve().parent
CSV_FILES = sorted(DATA_DIR.glob("*_daily_prices.csv"))
OUTPUT_FILE = DATA_DIR / "latest_stock_data.json"
SENTIMENT_FILE = DATA_DIR / "daily_sentiment.csv"
MIN_TRAINING_SESSIONS = 30
MIN_SENTIMENT_SESSIONS = 10


def add_next_day_forecast(observation, prices, sentiment, symbol):
    """Forecast next-session return with lagged (known-at-close) sentiment."""
    history = prices[["date", "close"]].copy()
    history["date"] = pd.to_datetime(history["date"]).dt.normalize()
    history = history.sort_values("date").drop_duplicates("date", keep="last")
    history["sentiment_score"] = 0.0
    history["news_article_count"] = 0

    if not sentiment.empty:
        stock_sentiment = sentiment[sentiment["ticker"] == symbol].copy()
        if not stock_sentiment.empty:
            stock_sentiment["date"] = pd.to_datetime(stock_sentiment["date"]).dt.normalize()
            by_date = stock_sentiment.drop_duplicates("date", keep="last").set_index("date")
            history = history.set_index("date")
            history["sentiment_score"] = by_date["sentiment_score"].reindex(history.index).fillna(0.0)
            if "article_count" in by_date:
                history["news_article_count"] = by_date["article_count"].reindex(history.index).fillna(0)
            history = history.reset_index()

    history["next_session_return"] = history["close"].shift(-1) / history["close"] - 1.0
    training = history.dropna(subset=["next_session_return"]).copy()
    training = training.replace([float("inf"), float("-inf")], float("nan")).dropna(
        subset=["next_session_return", "sentiment_score"]
    )
    if len(training) < MIN_TRAINING_SESSIONS:
        observation["forecast_status"] = "insufficient_price_history"
        observation["forecast_training_sessions"] = len(training)
        return

    current_sentiment = float(history.iloc[-1]["sentiment_score"])
    endog = training["next_session_return"].astype(float)
    exog = training[["sentiment_score"]].astype(float)
    has_sentiment_history = (
        int(history["news_article_count"].gt(0).sum()) >= MIN_SENTIMENT_SESSIONS
    )
    model = SARIMAX(
        endog,
        exog=exog if has_sentiment_history else None,
        order=(1, 0, 0),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=100)
    forecast = fitted.get_forecast(
        steps=1,
        exog=(
            pd.DataFrame({"sentiment_score": [current_sentiment]})
            if has_sentiment_history else None
        ),
    )
    predicted_return = float(forecast.predicted_mean.iloc[0])
    interval = forecast.conf_int(alpha=0.05).iloc[0]
    latest_close = float(history.iloc[-1]["close"])

    observation.update({
        "forecast_method": (
            "SARIMAX(1,0,0) with daily news sentiment"
            if has_sentiment_history else "ARIMA(1,0,0); sentiment data unavailable"
        ),
        "forecast_status": "ok" if has_sentiment_history else "sentiment_unavailable",
        "forecast_as_of_date": history.iloc[-1]["date"].date().isoformat(),
        "forecast_horizon": "next trading session",
        "forecast_sentiment_score": current_sentiment,
        "forecast_training_sessions": len(training),
        "forecast_return_pct": predicted_return * 100,
        "forecast_close": latest_close * (1 + predicted_return),
        "forecast_close_95_ci": [
            latest_close * (1 + float(interval.iloc[0])),
            latest_close * (1 + float(interval.iloc[1])),
        ],
    })


def main():
    sentiment = pd.read_csv(SENTIMENT_FILE, parse_dates=["date"]) if SENTIMENT_FILE.exists() else pd.DataFrame()
    if not CSV_FILES:
        print(f"No *_daily_prices.csv files found in {DATA_DIR}")
        return

    observations = []

    for csv_file in CSV_FILES:
        symbol = csv_file.name.removesuffix("_daily_prices.csv")
        stock_name = STOCK_NAMES.get(symbol, symbol)

        try:
            df = pd.read_csv(csv_file, parse_dates=["date"])
        except (ValueError, OSError) as error:
            print(f"Skipping {csv_file.name}: {error}")
            continue

        if df.empty:
            print(f"Skipping {csv_file.name}: file has no observations")
            continue

        df = df.sort_values("date")
        latest = df.iloc[-1]
        observation = {
            "Stock": stock_name,
            "Symbol": symbol,
            "Date": latest["date"].date().isoformat(),
        }
        for column in ("open", "high", "low", "close", "volume"):
            if column in df.columns:
                value = latest[column]
                observation[column] = int(value) if column == "volume" else float(value)
        if not sentiment.empty:
            stock_sentiment = sentiment[sentiment["ticker"] == symbol].copy()
            if not stock_sentiment.empty:
                stock_sentiment["date"] = pd.to_datetime(stock_sentiment["date"])
                matching = stock_sentiment[stock_sentiment["date"].dt.date <= latest["date"].date()]
                if not matching.empty:
                    current = matching.sort_values("date").iloc[-1]
                    observation["news_sentiment"] = float(current["sentiment_score"])
                    observation["news_article_count"] = int(current["article_count"])
                    observation["news_signal"] = current["sentiment_signal"]
        try:
            add_next_day_forecast(observation, df, sentiment, symbol)
        except Exception as error:
            observation["forecast_status"] = "model_error"
            observation["forecast_error"] = str(error)
        observations.append(observation)

    if observations:
        OUTPUT_FILE.write_text(json.dumps(observations, indent=2) + "\n", encoding="utf-8")
        print(f"Saved latest observations to {OUTPUT_FILE}")
    else:
        print("No valid stock observations found.")


if __name__ == "__main__":
    main()
