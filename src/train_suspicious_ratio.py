from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from train_suspicious import RANDOM_STATE, TARGET, build_model, load_data


EXCLUDED_COLUMNS = ["listing_id", "title"]
RATIO_COLUMN = "price_to_recommended_ratio"
THRESHOLD = 0.2


def add_ratio_feature(data: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    price_model = joblib.load(project_root / "models" / "price_model.pkl")
    price_features = [
        column for column in data.columns
        if column not in ["price", "listing_id", "title", "similar_avg_price"]
    ]
    recommended_price = price_model.predict(data[price_features])
    result = data.copy()
    result[RATIO_COLUMN] = result["price"] / recommended_price.clip(min=1)
    return result


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data = add_ratio_feature(load_data(), project_root)
    feature_columns = [
        column for column in data.columns
        if column not in [TARGET, *EXCLUDED_COLUMNS]
    ]
    train_indices, test_indices = train_test_split(
        data.index,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=data[TARGET],
    )
    X_train = data.loc[train_indices, feature_columns]
    X_test = data.loc[test_indices, feature_columns]
    y_train = data.loc[train_indices, TARGET]
    y_test = data.loc[test_indices, TARGET]

    model = build_model(data, feature_columns)
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= THRESHOLD).astype(int)

    baseline_prediction = [0] * len(y_test)
    model_path = project_root / "models" / "suspicious_model_v2.pkl"
    joblib.dump(model, model_path)

    print("Experiment: price / recommended price feature")
    print(f"train/test: {len(X_train)}/{len(X_test)}")
    print(f"features: {', '.join(feature_columns)}")
    print(f"threshold: {THRESHOLD}")
    print("\nOverall metrics (positive class: is_suspicious=1):")
    print(
        f"baseline recall={recall_score(y_test, baseline_prediction):.4f}, "
        f"precision={precision_score(y_test, baseline_prediction, zero_division=0):.4f}, "
        f"F1={f1_score(y_test, baseline_prediction, zero_division=0):.4f}"
    )
    print(
        f"ratio model recall={recall_score(y_test, prediction):.4f}, "
        f"precision={precision_score(y_test, prediction, zero_division=0):.4f}, "
        f"F1={f1_score(y_test, prediction, zero_division=0):.4f}"
    )
    print("\nClass counts:")
    print(y_test.value_counts().sort_index().rename(index={0: "normal", 1: "suspicious"}).to_string())
    print("\nCategory recall:")
    evaluation = pd.DataFrame({"category": data.loc[test_indices, "category"], "actual": y_test, "prediction": prediction})
    for category, group in evaluation.groupby("category"):
        print(f"{category}: {recall_score(group['actual'], group['prediction'], zero_division=0):.4f}")
    print(f"\nmodel saved: {model_path}")


if __name__ == "__main__":
    main()
