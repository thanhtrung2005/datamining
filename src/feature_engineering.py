import pandas as pd

def create_features(input_path, output_path):

    df = pd.read_parquet(input_path)

    df["price_change"] = (df["Close"] - df["Open"]) / df["Open"]

    df["volatility"] = (df["High"] - df["Low"]) / df["Open"]

    df["MA7"] = df["Close"].rolling(7).mean()

    df["MA30"] = df["Close"].rolling(30).mean()

    df["close_1"] = df["Close"].shift(1)

    df["close_2"] = df["Close"].shift(2)

    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    df = df.dropna()

    df.to_parquet(output_path)

    print("Saved feature dataset to:", output_path)

    return df