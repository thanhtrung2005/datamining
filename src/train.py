import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def train_model(feature_path, model_path):

    df = pd.read_parquet(feature_path)

    features = [
        "price_change",
        "volatility",
        "MA7",
        "MA30",
        "close_1",
        "close_2",
        "Volume"
    ]

    X = df[features]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestClassifier(n_estimators=100)

    model.fit(X_train, y_train)

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print("Model saved to:", model_path)

    return model, X_test, y_test