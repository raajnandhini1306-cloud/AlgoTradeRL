import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os
 
os.makedirs("data", exist_ok=True)
os.makedirs("models/scaler", exist_ok=True)
 
# --------------------------------------------------
# Load raw data
# --------------------------------------------------
df = pd.read_csv("data/AAPL.csv", skiprows=[1])
df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)
df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
df = df.dropna()
 
# --------------------------------------------------
# Feature Engineering
# --------------------------------------------------
 
# Returns
df["returns"] = df["Close"].pct_change()
df["log_returns"] = np.log(df["Close"] / df["Close"].shift(1))
 
# Moving Averages
df["ma_5"]  = df["Close"].rolling(5).mean()
df["ma_10"] = df["Close"].rolling(10).mean()
df["ma_20"] = df["Close"].rolling(20).mean()
 
# MA ratios (price-relative, avoids scale issues)
df["ma5_ratio"]  = df["Close"] / df["ma_5"]
df["ma10_ratio"] = df["Close"] / df["ma_10"]
df["ma20_ratio"] = df["Close"] / df["ma_20"]
 
# RSI (14-period)
def compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs  = avg_gain / (avg_loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi
 
df["rsi"] = compute_rsi(df["Close"])
 
# MACD
ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
df["macd"]        = ema_12 - ema_26
df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
df["macd_hist"]   = df["macd"] - df["macd_signal"]
 
# Bollinger Bands (20-period)
bb_mid             = df["Close"].rolling(20).mean()
bb_std             = df["Close"].rolling(20).std()
df["bb_upper"]     = bb_mid + 2 * bb_std
df["bb_lower"]     = bb_mid - 2 * bb_std
df["bb_width"]     = (df["bb_upper"] - df["bb_lower"]) / (bb_mid + 1e-9)
df["bb_position"]  = (df["Close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)
 
# ATR (Average True Range, 14-period)
high_low   = df["High"] - df["Low"]
high_close = (df["High"] - df["Close"].shift()).abs()
low_close  = (df["Low"]  - df["Close"].shift()).abs()
true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df["atr"]  = true_range.rolling(14).mean()
df["atr_ratio"] = df["atr"] / (df["Close"] + 1e-9)  # normalised ATR
 
# Volume features
df["volume_ma20"]    = df["Volume"].rolling(20).mean()
df["volume_ratio"]   = df["Volume"] / (df["volume_ma20"] + 1e-9)
df["volume_returns"] = df["Volume"].pct_change()
 
# Volatility
df["volatility_10"] = df["returns"].rolling(10).std()
df["volatility_20"] = df["returns"].rolling(20).std()
 
# Drop NaN rows introduced by rolling windows
df = df.dropna()
 
print(f"Total rows after feature engineering: {len(df)}")
print(f"Features: {list(df.columns)}")
 
# --------------------------------------------------
# Features used in state space (must match trading_env.py)
# --------------------------------------------------
FEATURE_COLS = [
    "returns",
    "log_returns",
    "ma5_ratio",
    "ma10_ratio",
    "ma20_ratio",
    "rsi",
    "macd_hist",
    "bb_width",
    "bb_position",
    "atr_ratio",
    "volume_ratio",
    "volatility_10",
]
 
# --------------------------------------------------
# Train / Val / Test split  (70 / 15 / 15)
# NO shuffling — time series must stay ordered
# --------------------------------------------------
n = len(df)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)
 
df_train = df.iloc[:train_end].copy()
df_val   = df.iloc[train_end:val_end].copy()
df_test  = df.iloc[val_end:].copy()
 
print(f"\nSplit sizes:")
print(f"  Train : {len(df_train)} rows  ({df_train.index[0].date()} → {df_train.index[-1].date()})")
print(f"  Val   : {len(df_val)}  rows  ({df_val.index[0].date()} → {df_val.index[-1].date()})")
print(f"  Test  : {len(df_test)}  rows  ({df_test.index[0].date()} → {df_test.index[-1].date()})")
 
# --------------------------------------------------
# Scale ONLY on training data to prevent lookahead bias
# --------------------------------------------------
scaler = StandardScaler()
df_train[FEATURE_COLS] = scaler.fit_transform(df_train[FEATURE_COLS])
df_val[FEATURE_COLS]   = scaler.transform(df_val[FEATURE_COLS])
df_test[FEATURE_COLS]  = scaler.transform(df_test[FEATURE_COLS])
 
# Save scaler so trading_env and app.py can reuse it
joblib.dump(scaler, "models/scaler/feature_scaler.pkl")
print("\nScaler saved to models/scaler/feature_scaler.pkl")
 
# --------------------------------------------------
# Save processed splits
# --------------------------------------------------
df_train.to_csv("data/AAPL_train.csv")
df_val.to_csv("data/AAPL_val.csv")
df_test.to_csv("data/AAPL_test.csv")
 
df_all = pd.concat([df_train, df_val, df_test])
df_all.to_csv("data/AAPL_processed.csv")
 
print("\nSaved:")
print("  data/AAPL_train.csv")
print("  data/AAPL_val.csv")
print("  data/AAPL_test.csv")
print("  data/AAPL_processed.csv")
print("\nPreprocessing complete.")
 
