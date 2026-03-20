import pandas as pd

def preprocess(input_path, output_path):

    df = pd.read_csv("data/raw/coin_Aave.csv")

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date")

    df = df.dropna()

    df = df.drop_duplicates()

    df.to_parquet(output_path)

    print("Saved cleaned data to:", output_path)

    return df