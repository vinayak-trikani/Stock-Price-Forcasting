"""
Stock Price Prediction using Statistical Analysis
=================================================
Uses Moving Averages and Linear Regression to predict the NEXT day's closing
price, and checks whether the model gets the DIRECTION (up/down) right.

HOW TO RUN
----------
1) Real data from Yahoo Finance (needs internet; recommended for your resume):
   pip install yfinance
   python stock_price_prediction.py --ticker AAPL
   (Indian stocks: RELIANCE.NS, TCS.NS, INFY.NS | Index: ^NSEI)

2) Your own CSV (needs "Date" and "Close" columns):
   python stock_price_prediction.py --csv mystock.csv

3) Demo mode (synthetic prices, only to test the code):
   python stock_price_prediction.py --demo

Outputs (charts + metrics) are saved in the "outputs_stock" folder.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUT_DIR = "outputs_stock"
SHORT, LONG = 7, 30  # moving-average windows (days)


# ----------------------------------------------------------------------
# STEP 1: Load data
# ----------------------------------------------------------------------
def make_demo_prices(n=750, seed=42):
    """Synthetic random-walk prices ONLY for testing the code."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0005, 0.015, n)
    close = 100 * np.exp(np.cumsum(returns))
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame({"Close": close}, index=dates)


def load_prices(args):
    if args.demo:
        print("[INFO] DEMO mode: synthetic prices.")
        return make_demo_prices(), "DEMO"
    if args.csv:
        df = pd.read_csv(args.csv, parse_dates=["Date"]).set_index("Date").sort_index()
        return df[["Close"]].dropna(), os.path.basename(args.csv)
    try:
        import yfinance as yf
    except ImportError:
        raise SystemExit("Install yfinance first:  pip install yfinance")
    df = yf.download(args.ticker, period=args.period, auto_adjust=True, progress=False)
    if df.empty:
        raise SystemExit("No data downloaded. Check the ticker symbol and internet connection.")
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance versions
        df.columns = df.columns.get_level_values(0)
    return df[["Close"]].dropna(), args.ticker


# ----------------------------------------------------------------------
# STEP 2: Create features (only using information known TODAY)
# ----------------------------------------------------------------------
def build_features(prices):
    df = prices.copy()
    df["SMA_short"] = df["Close"].rolling(SHORT).mean()   # 7-day average
    df["SMA_long"] = df["Close"].rolling(LONG).mean()     # 30-day average
    df["Return_1d"] = df["Close"].pct_change()
    df["Return_5d"] = df["Close"].pct_change(5)
    df["Volatility_10d"] = df["Return_1d"].rolling(10).std()
    # Target: tomorrow's close
    df["Next_Close"] = df["Close"].shift(-1)
    return df


# ----------------------------------------------------------------------
# STEP 3: Train, predict and evaluate
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--period", default="3y", help="e.g. 1y, 2y, 3y, 5y")
    ap.add_argument("--csv")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    prices, name = load_prices(args)
    print(f"\n=== DATA: {name} ===")
    print(f"{len(prices)} trading days, {prices.index[0].date()} to {prices.index[-1].date()}")

    df = build_features(prices)
    features = ["Close", "SMA_short", "SMA_long", "Return_1d", "Return_5d", "Volatility_10d"]
    data = df.dropna(subset=features + ["Next_Close"]).copy()

    # Time-ordered split: train on the past (first 80%), test on the future (last 20%).
    # We do NOT shuffle, because shuffling would leak future information.
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]

    model = LinearRegression().fit(train[features], train["Next_Close"])
    pred = model.predict(test[features])
    actual = test["Next_Close"].values

    # --- Price error metrics ---
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mae = float(mean_absolute_error(actual, pred))
    mape = float(np.mean(np.abs((actual - pred) / actual)) * 100)
    r2 = float(r2_score(actual, pred))

    # --- Direction accuracy: did we correctly guess UP vs DOWN? ---
    today_close = test["Close"].values
    actual_up = actual > today_close
    model_up = pred > today_close
    dir_acc_model = float((actual_up == model_up).mean())

    # Strategy 2: Moving-average crossover (7-day above 30-day => predict UP)
    ma_up = (test["SMA_short"] > test["SMA_long"]).values
    dir_acc_ma = float((actual_up == ma_up).mean())

    # Baselines to compare honestly
    naive_pred = today_close  # "tomorrow = today"
    naive_rmse = float(np.sqrt(mean_squared_error(actual, naive_pred)))
    always_up = float(actual_up.mean())  # accuracy of always guessing "up"

    print("\n=== RESULTS ON TEST PERIOD (future data the model never saw) ===")
    print(f"Linear Regression  RMSE : {rmse:.3f}   MAE: {mae:.3f}   MAPE: {mape:.2f}%   R2: {r2:.3f}")
    print(f"Naive baseline (tomorrow = today) RMSE: {naive_rmse:.3f}")
    print(f"Direction accuracy - Linear Regression : {dir_acc_model:.1%}")
    print(f"Direction accuracy - MA crossover      : {dir_acc_ma:.1%}")
    print(f"Direction accuracy - always guess 'up' : {always_up:.1%}   (baseline)")
    print("\nHONEST NOTE: Price level looks accurate because tomorrow's price is close to "
          "today's. Direction accuracy near 50-55% is normal for real stocks; markets are "
          "very hard to predict. Report your real numbers and explain this in the interview.")

    # ---- Charts ----
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(prices.index, prices["Close"], label="Close price", color="#1f3864", lw=1.2)
    ax.plot(df.index, df["SMA_short"], label=f"{SHORT}-day average", color="#e67e22", lw=1)
    ax.plot(df.index, df["SMA_long"], label=f"{LONG}-day average", color="#2e75b6", lw=1)
    ax.set_title(f"{name}: Price with Moving Averages"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/moving_averages.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(test.index, actual, label="Actual next-day price", color="#1f3864")
    ax.plot(test.index, pred, label="Predicted (Linear Regression)", color="#c0392b", ls="--")
    ax.set_title(f"{name}: Actual vs Predicted (test period)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/actual_vs_predicted.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["Linear\nRegression", "MA\ncrossover", "Always\n'up'"]
    vals = [dir_acc_model * 100, dir_acc_ma * 100, always_up * 100]
    ax.bar(labels, vals, color=["#1f3864", "#2e75b6", "#9aa5b1"])
    ax.axhline(50, color="grey", ls="--", lw=1)
    ax.set_ylabel("Direction accuracy (%)"); ax.set_ylim(0, 100)
    ax.set_title("Did we guess UP/DOWN correctly?")
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/direction_accuracy.png", dpi=150); plt.close(fig)

    # ---- Save metrics + tomorrow's forecast ----
    latest = df.dropna(subset=features).iloc[[-1]]
    tomorrow = float(model.predict(latest[features])[0])
    summary = {
        "RMSE": rmse, "MAE": mae, "MAPE_%": mape, "R2": r2, "Naive_RMSE": naive_rmse,
        "Direction_acc_LinearRegression": dir_acc_model,
        "Direction_acc_MA_crossover": dir_acc_ma,
        "Direction_acc_always_up": always_up,
        "Forecast_next_close": tomorrow,
    }
    pd.Series(summary).to_csv(f"{OUT_DIR}/metrics.csv", header=["value"])
    print(f"\nModel forecast for the next trading day: {tomorrow:.2f} "
          f"(last close {latest['Close'].iloc[0]:.2f}). Educational use only, not financial advice.")
    print(f"[DONE] Charts and metrics saved in ./{OUT_DIR}/")
    if args.demo:
        print("[NOTE] DEMO numbers come from SYNTHETIC prices. Do NOT use them on your resume.")


if __name__ == "__main__":
    main()
