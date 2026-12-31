from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
TARGET = "price"
EXCLUDED_COLUMNS = ["listing_id", "title", "similar_avg_price"]


def load_data() -> pd.DataFrame:
    project_root = Path(__file__).resolve().parents[1]
    return pd.read_csv(
        project_root / "data" / "listings.csv",
        encoding="utf-8-sig",
    )


def build_model(feature_columns: list[str], estimator=None) -> Pipeline:
    numeric_columns = [
        column for column in feature_columns if column in {
            "original_price",
            "months_used",
            "has_box",
            "has_receipt",
            "seller_rating",
            "photo_count",
            "desc_len",
            "similar_avg_price",
        }
    ]
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )

    if estimator is None:
        estimator = RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def main() -> None:
    data = load_data()
    y = data[TARGET]
    feature_columns = [
        column for column in data.columns
        if column not in [TARGET, *EXCLUDED_COLUMNS]
    ]
    train_indices, test_indices = train_test_split(
        data.index,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    X_train = data.loc[train_indices, feature_columns]
    X_test = data.loc[test_indices, feature_columns]
    y_train = y.loc[train_indices]
    y_test = y.loc[test_indices]

    model = build_model(feature_columns)
    model.fit(X_train, y_train)
    prediction_before = model.predict(X_test)
    mae_before = mean_absolute_error(y_test, prediction_before)

    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "models" / "price_model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    loaded_model = joblib.load(model_path)
    prediction_after = loaded_model.predict(X_test)
    mae_after = mean_absolute_error(y_test, prediction_after)

    print(f"train rows: {len(X_train)}")
    print(f"test rows: {len(X_test)}")
    print(f"features: {', '.join(feature_columns)}")
    print(f"\nmodel saved: {model_path}")
    print(f"MAE before saving: {mae_before:,.2f}")
    print(f"MAE after loading: {mae_after:,.2f}")
    print(f"MAE unchanged: {mae_before == mae_after}")


if __name__ == "__main__":
    main()
