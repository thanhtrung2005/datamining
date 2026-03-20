from src.preprocess import preprocess
from src.feature_engineering import create_features
from src.train import train_model
from src.evaluate import evaluate

def main():

    raw_path = "data/raw/coin_Aave.csv"

    cleaned_path = "data/processed/cleaned.parquet"

    feature_path = "data/features/features.parquet"

    model_path = "models/model.pkl"

    preprocess(raw_path, cleaned_path)

    create_features(cleaned_path, feature_path)

    model, X_test, y_test = train_model(feature_path, model_path)

    evaluate(model, X_test, y_test)

if __name__ == "__main__":
    main()