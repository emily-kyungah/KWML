from hashlib import sha256
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASHES = {
    "data/listings.csv": "1F48E027C4D09C76E3DCA7ECFFCF9DD7B1488DA35E4719C3288B3D9031387B04",
    "data/listings_reported.csv": "A47669BC690776CE303CE85EF71D161CD9EDC0A2EC9B28818C4E6009CDD42ACA",
}


def _feature_names(model_path: Path) -> list[str]:
    model = joblib.load(model_path)
    return list(model.named_steps["preprocessor"].get_feature_names_out())


def test_price_model_does_not_use_similar_avg_price():
    features = _feature_names(PROJECT_ROOT / "models" / "price_model.pkl")
    assert not any("similar_avg_price" in feature for feature in features), (
        "가격 모델 Pipeline의 특성에 누수 컬럼 similar_avg_price가 포함되어 있습니다."
    )


def test_suspicious_model_does_not_use_similar_avg_price():
    features = _feature_names(PROJECT_ROOT / "models" / "suspicious_model.pkl")
    assert not any("similar_avg_price" in feature for feature in features), (
        "이상 매물 모델 Pipeline의 특성에 누수 컬럼 similar_avg_price가 포함되어 있습니다."
    )


def test_original_csv_files_are_unchanged():
    for relative_path, expected_hash in EXPECTED_HASHES.items():
        path = PROJECT_ROOT / relative_path
        actual_hash = sha256(path.read_bytes()).hexdigest().upper()
        assert actual_hash == expected_hash, (
            f"원본 CSV가 변경되었습니다: {relative_path} "
            f"(expected={expected_hash}, actual={actual_hash})"
        )
