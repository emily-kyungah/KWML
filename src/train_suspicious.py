from pathlib import Path

import math
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
TARGET = "is_suspicious"
EXCLUDED_COLUMNS = ["listing_id", "title"]


def load_data() -> pd.DataFrame:
    project_root = Path(__file__).resolve().parents[1]
    return pd.read_csv(
        project_root / "data" / "listings_reported.csv",
        encoding="utf-8-sig",
    )


def build_model(
    data: pd.DataFrame,
    feature_columns: list[str],
    class_weight: str | None = None,
) -> Pipeline:
    numeric_columns = [
        column for column in feature_columns
        if pd.api.types.is_numeric_dtype(data[column])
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

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def main() -> None:
    data = load_data()
    feature_columns = [
        column for column in data.columns
        if column not in [TARGET, *EXCLUDED_COLUMNS]
    ]
    X = data[feature_columns]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_model(data, feature_columns)
    model.fit(X_train, y_train)
    model_prediction = model.predict(X_test)
    balanced_model = build_model(data, feature_columns, class_weight="balanced")
    balanced_model.fit(X_train, y_train)
    balanced_prediction = balanced_model.predict(X_test)
    baseline_prediction = [0] * len(y_test)
    prediction_series = pd.Series(model_prediction, index=y_test.index)
    model_matrix = confusion_matrix(
        y_test,
        model_prediction,
        labels=[0, 1],
    )
    balanced_matrix = confusion_matrix(
        y_test,
        balanced_prediction,
        labels=[0, 1],
    )

    print(f"train rows: {len(X_train)}")
    print(f"test rows: {len(X_test)}")
    print(f"features: {', '.join(feature_columns)}")
    print("\nTest accuracy:")
    accuracy_comparison = pd.DataFrame(
        {
            "기존 모델": [accuracy_score(y_test, model_prediction)],
            "balanced 모델": [accuracy_score(y_test, balanced_prediction)],
        },
        index=["정확도"],
    )
    print(accuracy_comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"baseline (all normal): {accuracy_score(y_test, baseline_prediction):.4f}")
    print("\nConfusion matrix comparison (rows: actual, columns: predicted):")
    matrix_comparison = pd.DataFrame(
        {
            "기존 정상": [model_matrix[0, 0], model_matrix[1, 0]],
            "기존 의심": [model_matrix[0, 1], model_matrix[1, 1]],
            "balanced 정상": [balanced_matrix[0, 0], balanced_matrix[1, 0]],
            "balanced 의심": [balanced_matrix[0, 1], balanced_matrix[1, 1]],
        },
        index=["실제 정상", "실제 의심"],
    )
    print(matrix_comparison.to_string())
    true_negative, false_positive, false_negative, true_positive = model_matrix.ravel()
    balanced_true_negative, balanced_false_positive, balanced_false_negative, balanced_true_positive = balanced_matrix.ravel()

    metric_rows = []
    for name, prediction, matrix in [
        ("기존 모델", model_prediction, model_matrix),
        ("balanced 모델", balanced_prediction, balanced_matrix),
    ]:
        tn, fp, fn, tp = matrix.ravel()
        precision = precision_score(y_test, prediction, zero_division=0)
        recall = recall_score(y_test, prediction, zero_division=0)
        f1 = f1_score(y_test, prediction, zero_division=0)
        direct_precision = tp / (tp + fp) if tp + fp else 0.0
        direct_recall = tp / (tp + fn) if tp + fn else 0.0
        direct_f1 = (
            2 * direct_precision * direct_recall / (direct_precision + direct_recall)
            if direct_precision + direct_recall
            else 0.0
        )
        metric_rows.append({
            "모델": name,
            "정밀도": precision,
            "재현율": recall,
            "F1": f1,
            "혼동 행렬 직접 계산과 일치": all(
                math.isclose(actual, direct, rel_tol=1e-12, abs_tol=1e-12)
                for actual, direct in [
                    (precision, direct_precision),
                    (recall, direct_recall),
                    (f1, direct_f1),
                ]
            ),
        })

    print("\n의심 매물(1) 기준 지표:")
    print(pd.DataFrame(metric_rows).to_string(index=False, formatters={
        "정밀도": "{:.4f}".format,
        "재현율": "{:.4f}".format,
        "F1": "{:.4f}".format,
    }))
    print("- 정밀도: 의심으로 예측한 매물 중 실제 의심 매물이 몇 건인지 나타냅니다.")
    print(f"- 기존 모델 정밀도 {metric_rows[0]['정밀도']:.4f}: 의심으로 예측한 {true_positive + false_positive}건 중 {true_positive}건이 실제 의심입니다.")
    print(f"- balanced 모델 정밀도 {metric_rows[1]['정밀도']:.4f}: 의심으로 예측한 {balanced_true_positive + balanced_false_positive}건 중 {balanced_true_positive}건이 실제 의심입니다.")
    print("- 재현율: 실제 의심 매물 중 모델이 찾아낸 비율입니다.")
    print(f"- 기존 모델 재현율 {metric_rows[0]['재현율']:.4f}: 의심 매물 {int(y_test.sum())}건 중 {true_positive}건을 찾았습니다.")
    print(f"- balanced 모델 재현율 {metric_rows[1]['재현율']:.4f}: 의심 매물 {int(y_test.sum())}건 중 {balanced_true_positive}건을 찾았습니다.")
    print("- F1: 정밀도와 재현율을 함께 고려한 점수입니다.")
    print(f"- 기존 모델 F1 {metric_rows[0]['F1']:.4f}: 정밀도 {metric_rows[0]['정밀도']:.4f}와 재현율 {metric_rows[0]['재현율']:.4f}를 함께 나타냅니다.")
    print(f"- balanced 모델 F1 {metric_rows[1]['F1']:.4f}: 정밀도 {metric_rows[1]['정밀도']:.4f}와 재현율 {metric_rows[1]['재현율']:.4f}를 함께 나타냅니다.")
    print("- 두 모델 모두 혼동 행렬 숫자로 직접 계산한 지표와 일치합니다.")
    print("\n각 칸의 의미:")
    print(f"- 실제 정상이고 정상으로 예측(TN): {true_negative}건")
    print(f"- 실제 정상인데 의심으로 예측(FP): {false_positive}건")
    print(f"- 실제 의심인데 정상으로 예측(FN): {false_negative}건")
    print(f"- 실제 의심이고 의심으로 예측(TP): {true_positive}건")
    print(f"실제 의심 매물 {int(y_test.sum())}건 중 {true_positive}건을 찾았습니다.")

    detail_columns = [
        "listing_id",
        "category",
        "model",
        "price",
        "original_price",
        "photo_count",
        "desc_len",
        "seller_rating",
    ]
    test_details = data.loc[X_test.index, detail_columns].copy()
    test_details["actual"] = y_test
    test_details["predicted"] = prediction_series
    false_negatives = test_details[
        (test_details["actual"] == 1) & (test_details["predicted"] == 0)
    ]
    true_positives = test_details[
        (test_details["actual"] == 1) & (test_details["predicted"] == 1)
    ]
    normal_listings = test_details[test_details["actual"] == 0]
    comparison_columns = [
        "price",
        "original_price",
        "photo_count",
        "desc_len",
        "seller_rating",
    ]

    print("\n놓친 의심 매물 (FN):")
    print(false_negatives[detail_columns].to_string(index=False))
    print("\n찾아낸 의심 매물 (TP):")
    print(true_positives[detail_columns].to_string(index=False))
    print("\nFN·TP·정상 매물 평균 비교:")
    averages = pd.DataFrame(
        {
            "FN (놓친 의심)": false_negatives[comparison_columns].mean(),
            "TP (찾아낸 의심)": true_positives[comparison_columns].mean(),
            "정상 매물": normal_listings[comparison_columns].mean(),
        }
    )
    print(averages.to_string(float_format=lambda value: f"{value:,.2f}"))

    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = pd.Series(
        model.named_steps["classifier"].feature_importances_,
        index=feature_names,
    )
    source_importances = importances.rename(
        index=lambda name: (
            name.split("__", 1)[1].split("_", 1)[0]
            if name.startswith("categorical__")
            else name.split("__", 1)[1]
        )
    )
    print("\n특성 중요도 상위 10개:")
    print(
        source_importances.groupby(level=0)
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .to_string(float_format=lambda value: f"{value:.6f}")
    )


if __name__ == "__main__":
    main()
