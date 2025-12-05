import yfinance as yf
import pandas as pd
import numpy as np
import sqlite3
from pathlib import Path
import matplotlib.pyplot as plt


def save_df_to_sqlite(df: pd.DataFrame,
                      db_filename: str = "market_data.db",
                      table_name: str = "market_data",
                      data_dir: Path | str | None = None,
                      if_exists: str = "replace") -> Path:
    """
    Save a DataFrame to a SQLite database file located in the repository's data/ folder.

    Returns the Path to the created database file.
    """
    # determine data directory (default: calvins_proj/data)
    if data_dir is None:
        data_dir = Path(__file__).resolve().parents[2] / "data"
    data_dir = Path(data_dir)
    print(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    db_path = data_dir / db_filename
    conn = sqlite3.connect(str(db_path))
    try:
        df.to_sql(table_name, conn, if_exists=if_exists, index=False)
    finally:
        conn.close()
    return db_path





def load_market_data(
    ticker: str = "SPY",
    start: str = "2000-01-01",
    end: str = None,
    vol_window: int = 20
) -> pd.DataFrame:
    """
    Downloads daily OHLCV data from Yahoo Finance and computes
    log returns, rolling realized volatility, and normalized volume.
    """
    # --- 1. Download ---
    df = yf.download(ticker, start=start, end=end, progress=False)
    df.columns = ['_'.join(col).strip() for col in df.columns.values]
    print(df.columns.tolist())

    # --- 2. Find correct price column ---


    # --- 3. Compute log returns ---
    df["Return"] = np.log(df['Close_SPY'] / df['Close_SPY'].shift(1))

    # --- 4. Rolling volatility ---
    df["RollVol"] = df["Return"].rolling(vol_window).std()

    # --- 5. Normalized volume ---
    if "Volume_SPY" in df.columns:
        df["Volume_z"] = (df["Volume_SPY"] - df["Volume_SPY"].mean()) / df["Volume_SPY"].std()
    else:
        df["Volume_z"] = np.nan  # in case volume isn’t available (e.g., some indices)
    print(df.columns.tolist())
    # --- 6. Clean up ---
    df = df.dropna(subset=["Return", "RollVol"])
    df = df[['Close_SPY', "Return", "RollVol", "Volume_z"]]
    df.rename(columns={"Close_SPY": "Close"}, inplace=True)

    return df




if __name__ == "__main__":
    df = load_market_data()
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(df["Close"], color="tab:blue", label="SPY Close")
    ax2 = ax1.twinx()
    ax2.plot(df["RollVol"], color="tab:red", alpha=0.6, label="Rolling Volatility")
    ax3 =ax1.twinx()
    ax3.plot(df["Volume_z"], color="tab:green", alpha=0.6, label="Normalized Volume")
    ax1.set_title("SPY Daily Close and 20-Day Rolling Volatility")
    ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
    plt.show()