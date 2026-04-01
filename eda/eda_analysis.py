"""
Exploratory Data Analysis and Data Cleaning
- Handles malformed CSV headers
- Converts numeric columns safely
- Generates PPT-ready visualizations
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# -----------------------------
# Create folder for figures
# -----------------------------
os.makedirs("eda/figures", exist_ok=True)

# -----------------------------
# Load raw CSV
# -----------------------------
df_raw = pd.read_csv("data/AAPL.csv")

# -----------------------------
# REMOVE NON-DATA ROWS
# (extra headers / ticker rows)
# -----------------------------
df_raw = df_raw[df_raw["Close"] != "Close"]
df_raw = df_raw[df_raw["Close"] != "AAPL"]

# -----------------------------
# FORCE NUMERIC CONVERSION
# -----------------------------
numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
for col in numeric_cols:
    df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

# -----------------------------
# DATA CLEANING
# -----------------------------
before = len(df_raw)
df_clean = df_raw.dropna().drop_duplicates().reset_index(drop=True)
after = len(df_clean)

removed = before - after
percent_removed = (removed / before) * 100

print(f"Rows before cleaning: {before}")
print(f"Rows after cleaning: {after}")
print(f"Percentage removed: {percent_removed:.2f}%")
print("Close column dtype:", df_clean["Close"].dtype)

# -----------------------------
# PIE CHART – DATA CLEANING
# -----------------------------
plt.figure(figsize=(5, 5))
plt.pie(
    [after, removed],
    labels=["Data Retained", "Data Removed"],
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Data Cleaning Summary")
plt.savefig("eda/figures/data_cleaning_pie.png", dpi=300, bbox_inches="tight")
plt.show()

# -----------------------------
# CLOSING PRICE TREND
# -----------------------------
plt.figure(figsize=(10, 4))
plt.plot(df_clean["Close"])
plt.title("Closing Price Trend Over Time")
plt.xlabel("Time")
plt.ylabel("Price")
plt.savefig("eda/figures/closing_price_trend.png", dpi=300, bbox_inches="tight")
plt.show()

# -----------------------------
# RETURNS ANALYSIS
# -----------------------------
df_clean["returns"] = df_clean["Close"].pct_change()

plt.figure(figsize=(6, 4))
plt.hist(df_clean["returns"].dropna(), bins=50)
plt.title("Distribution of Daily Returns")
plt.xlabel("Daily Returns")
plt.ylabel("Frequency")
plt.savefig("eda/figures/returns_histogram.png", dpi=300, bbox_inches="tight")
plt.show()

# -----------------------------
# MOVING AVERAGE ANALYSIS
# -----------------------------
df_clean["ma_5"] = df_clean["Close"].rolling(5).mean()
df_clean["ma_10"] = df_clean["Close"].rolling(10).mean()
df_clean["ma_20"] = df_clean["Close"].rolling(20).mean()

plt.figure(figsize=(10, 4))
plt.plot(df_clean["Close"], label="Close Price", alpha=0.6)
plt.plot(df_clean["ma_5"], label="MA 5")
plt.plot(df_clean["ma_10"], label="MA 10")
plt.plot(df_clean["ma_20"], label="MA 20")
plt.legend()
plt.title("Moving Average Analysis")
plt.xlabel("Time")
plt.ylabel("Price")
plt.savefig("eda/figures/moving_average_analysis.png", dpi=300, bbox_inches="tight")
plt.show()

# -----------------------------
# VOLUME DISTRIBUTION
# -----------------------------
plt.figure(figsize=(6, 4))
plt.hist(df_clean["Volume"], bins=50)
plt.title("Volume Distribution")
plt.xlabel("Volume")
plt.ylabel("Frequency")
plt.savefig("eda/figures/volume_histogram.png", dpi=300, bbox_inches="tight")
plt.show()

# -----------------------------
# ROLLLING VOLATALITY
# -----------------------------
# Rolling volatility (20-day)
df_clean["rolling_volatility"] = df_clean["returns"].rolling(20).std()

plt.figure(figsize=(10,4))
plt.plot(df_clean["rolling_volatility"])
plt.title("Rolling Volatility Over Time")
plt.xlabel("Time")
plt.ylabel("Volatility")
plt.savefig("eda/figures/rolling_volatility.png", dpi=300, bbox_inches="tight")
plt.show()
# Drawdown calculation
cumulative_max = df_clean["Close"].cummax()
drawdown = (df_clean["Close"] - cumulative_max) / cumulative_max

plt.figure(figsize=(10,4))
plt.plot(drawdown)
plt.title("Drawdown Over Time")
plt.xlabel("Time")
plt.ylabel("Drawdown")
plt.savefig("eda/figures/drawdown.png", dpi=300, bbox_inches="tight")
plt.show()

