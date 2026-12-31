import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, recall_score
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from train_price import EXCLUDED_COLUMNS as PRICE_EXCLUDED  # noqa: E402
from train_price import RANDOM_STATE as PRICE_RANDOM_STATE  # noqa: E402
from train_price import build_model as build_price_model  # noqa: E402
from train_suspicious import EXCLUDED_COLUMNS as SUSPICIOUS_EXCLUDED  # noqa: E402
from train_suspicious import RANDOM_STATE as SUSPICIOUS_RANDOM_STATE  # noqa: E402
from train_suspicious import build_model as build_suspicious_model  # noqa: E402


def test_price_model_beats_mean_baseline_and_r2_is_at_most_099():
    data = pd.read_csv(PROJECT_ROOT / "data" / "listings.csv", encoding="utf-8-sig")
    feature_columns = [
        column for column in data.columns
        if column not in ["price", *PRICE_EXCLUDED]
    ]
    train_indices, test_indices = train_test_split(
        data.index, test_size=0.2, random_state=PRICE_RANDOM_STATE
    )
    model = build_price_model(feature_columns)
    model.fit(data.loc[train_indices, feature_columns], data.loc[train_indices, "price"])
    actual = data.loc[test_indices, "price"]
    prediction = model.predict(data.loc[test_indices, feature_columns])
    baseline = [data.loc[train_indices, "price"].mean()] * len(actual)
    mae = mean_absolute_error(actual, prediction)
    baseline_mae = mean_absolute_error(actual, baseline)
    r2 = r2_score(actual, prediction)

    assert mae < baseline_mae, (
        f"가격 모델 MAE({mae:,.2f})가 기준선 MAE({baseline_mae:,.2f})보다 작지 않습니다."
    )
    assert r2 <= 0.99, f"가격 모델 R²({r2:.4f})가 0.99보다 큽니다."


def test_suspicious_model_recall_at_threshold_02_is_at_least_05():
    data = pd.read_csv(
        PROJECT_ROOT / "data" / "listings_reported.csv", encoding="utf-8-sig"
    )
    feature_columns = [
        column for column in data.columns
        if column not in ["is_suspicious", *SUSPICIOUS_EXCLUDED]
    ]
    X_train, X_test, y_train, y_test = train_test_split(
        data[feature_columns],
        data["is_suspicious"],
        test_size=0.2,
        random_state=SUSPICIOUS_RANDOM_STATE,
        stratify=data["is_suspicious"],
    )
    model = build_suspicious_model(data, feature_columns)
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.2).astype(int)
    recall = recall_score(y_test, prediction)

    assert recall >= 0.5, (
        f"이상 매물 재현율({recall:.4f})이 임계값 0.5보다 낮습니다."
    )
