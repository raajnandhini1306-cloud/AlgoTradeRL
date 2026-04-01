import pandas as pd
import matplotlib.pyplot as plt
import os

# Create folder to save figures
os.makedirs("eda/figures", exist_ok=True)

# Load raw data
df_raw = pd.read_csv("data/AAPL.csv")

# -----------------------------
# Data Cleaning
# -----------------------------
df_clean = df_raw.dropna().drop_duplicates()

before = len(df_raw)
after = len(df_clean)
removed = before - after
percent_removed = (removed / before) * 100

print(f"Rows before cleaning: {before}")
print(f"Rows after cleaning: {after}")
print(f"Percentage removed: {percent_removed:.2f}%")

# -----------------------------
# Pie Chart – Data Cleaning
# -----------------------------
plt.figure(figsize=(5,5))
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
# Closing Price Trend
# -----------------------------
plt.figure(figsize=(10,4))
plt.plot(df_clean["Close"])
plt.title("Closing Price Trend Over Time")
plt.xlabel("Time")
plt.ylabel("Price")
plt.savefig("eda/figures/closing_price_trend.png", dpi=300, bbox_inches="tight")
plt.show()

# -----------------------------
# Returns Histogram
# -----------------------------
df_clean["returns"] = df_clean["Close"].pct_change()

plt.figure(figsize=(6,4))
plt.hist(df_clean["returns"].dropna(), bins=50)
plt.title("Distribution of Daily Returns")
plt.xlabel("Daily Returns")
plt.ylabel("Frequency")
plt.savefig("eda/figures/returns_histogram.png", dpi=300, bbox_inches="tight")
plt.show()

# -----------------------------
# Moving Average Analysis
# -----------------------------
df_clean["ma_5"] = df_clean["Close"].rolling(5).mean()
df_clean["ma_10"] = df_clean["Close"].rolling(10).mean()
df_clean["ma_20"] = df_clean["Close"].rolling(20).mean()

plt.figure(figsize=(10,4))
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
# Volume Histogram
# -----------------------------
plt.figure(figsize=(6,4))
plt.hist(df_clean["Volume"], bins=50)
plt.title("Volume Distribution")
plt.xlabel("Volume")
plt.ylabel("Frequency")
plt.savefig("eda/figures/volume_histogram.png", dpi=300, bbox_inches="tight")
plt.show()
