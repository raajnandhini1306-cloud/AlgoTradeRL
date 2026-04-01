import yfinance as yf
import pandas as pd

ticker = "AAPL"

data = yf.download(
    ticker,
    start="2010-01-01",
    end="2024-01-01",
    interval="1d",
    group_by="column",      
    auto_adjust=False
)

# Reset index so Date becomes a column
data.reset_index(inplace=True)

data.to_csv(f"data/{ticker}.csv", index=False)

print("Clean data downloaded successfully")
