from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


PROJECT_ROOT = Path(__file__).resolve().parent
PRICE_MODEL_PATH = PROJECT_ROOT / "models" / "price_model.pkl"
PHOTO_MODEL_PATH = PROJECT_ROOT / "models" / "photo_model.pt"
SUSPICIOUS_MODEL_PATH = PROJECT_ROOT / "models" / "suspicious_model.pkl"
CONFIG_PATH = PROJECT_ROOT / "models" / "config.json"

CONDITIONS = ["상", "새상품급", "중", "하"]
REGIONS = ["경기", "광주", "기타", "대구", "대전", "부산", "서울", "인천"]
SUSPICIOUS_FEATURES = [
    "category",
    "model",
    "original_price",
    "months_used",
    "condition",
    "has_box",
    "has_receipt",
    "region",
    "seller_rating",
    "photo_count",
    "desc_len",
    "price",
]


@st.cache_data
def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_models(category_names: tuple[str, ...]):
    price_model = joblib.load(PRICE_MODEL_PATH)
    suspicious_model = joblib.load(SUSPICIOUS_MODEL_PATH)
    weights = MobileNet_V3_Small_Weights.DEFAULT
    photo_model = mobilenet_v3_small(weights=None)
    last_layer = photo_model.classifier[-1]
    photo_model.classifier[-1] = torch.nn.Linear(last_layer.in_features, len(category_names))
    checkpoint = torch.load(PHOTO_MODEL_PATH, map_location="cpu")
    photo_model.load_state_dict(checkpoint["model_state_dict"])
    photo_model.eval()
    return price_model, suspicious_model, photo_model, weights.transforms()


def classify_photo(uploaded_file, model, transform, category_names: tuple[str, ...]):
    image = Image.open(uploaded_file).convert("RGB")
    with torch.no_grad():
        probabilities = torch.softmax(model(transform(image).unsqueeze(0)), dim=1)[0]
    values, indices = torch.topk(probabilities, k=2)
    return image, [
        (category_names[int(index)], float(value))
        for value, index in zip(values, indices)
    ]


def seller_tab(config) -> None:
    category_names = tuple(config["photo_classification"]["category_order"])
    category_mae = config["category_mae"]
    price_model, _, photo_model, photo_transform = load_models(category_names)
    photo_threshold = config["photo_classification"]["auto_input_threshold"]

    uploaded_file = st.file_uploader("사진 업로드", type=["jpg", "jpeg", "png"])
    category = None
    if uploaded_file is not None:
        image, top_categories = classify_photo(
            uploaded_file, photo_model, photo_transform, category_names
        )
        st.image(image, caption="업로드한 사진", width=300)
        if top_categories[0][1] >= photo_threshold:
            category = top_categories[0][0]
            st.success(
                f"사진 카테고리: {category} "
                f"(확률 {top_categories[0][1]:.1%})"
            )
        else:
            st.info("사진 분류 확률이 낮습니다. 상위 두 카테고리 중에서 선택해 주세요.")
            category = st.selectbox(
                "카테고리 선택",
                [name for name, _ in top_categories],
            )
    else:
        category = st.selectbox("카테고리", category_names)

    model_name = st.text_input("모델명", placeholder="예: S24, 맥북프로14")
    condition = st.selectbox("상태", CONDITIONS)
    region_choice = st.selectbox("지역(선택)", ["선택 안 함", *REGIONS])
    original_price = st.number_input(
        "새 제품 가격(원)", min_value=0, value=100_000, step=10_000
    )
    months_used = st.number_input(
        "사용 개월", min_value=-1, max_value=121, value=0, step=1
    )

    if st.button("가격 추천", type="primary"):
        if not model_name.strip():
            st.error("모델명을 입력해 주세요.")
            return
        if not 0 <= months_used <= 120:
            st.error("사용 개월은 0~120 범위로 입력해 주세요.")
            return
        if original_price < 10_000:
            st.error("새 제품 가격은 10,000원 이상으로 입력해 주세요.")
            return

        input_data = pd.DataFrame(
            [
                {
                    "category": category,
                    "model": model_name.strip(),
                    "original_price": original_price,
                    "months_used": months_used,
                    "condition": condition,
                    "has_box": 0,
                    "has_receipt": 0,
                    "region": "기타" if region_choice == "선택 안 함" else region_choice,
                    "seller_rating": 4.5,
                    "photo_count": 3,
                    "desc_len": 80,
                }
            ]
        )
        prediction = float(price_model.predict(input_data)[0])
        mae = category_mae[category]
        lower = max(0, prediction - mae)
        upper = prediction + mae

        st.subheader("추천 결과")
        st.metric("예측 가격", f"{prediction:,.0f}원")
        st.info(
            f"추천 가격 범위: **{lower:,.0f}원 ~ {upper:,.0f}원**\n\n"
            f"카테고리별 MAE {mae:,.0f}원을 적용했습니다."
        )


def operator_tab(config) -> None:
    uploaded_file = st.file_uploader("매물 목록 CSV 파일", type=["csv"], key="listings_csv")
    if uploaded_file is None:
        return

    listings = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    missing_columns = [column for column in SUSPICIOUS_FEATURES if column not in listings.columns]
    if missing_columns:
        st.error(f"필요한 컬럼이 없습니다: {', '.join(missing_columns)}")
        return

    category_names = tuple(config["photo_classification"]["category_order"])
    _, model, _, _ = load_models(category_names)
    probabilities = model.predict_proba(listings[SUSPICIOUS_FEATURES])[:, 1]
    warning_threshold = config["suspicious_listing_thresholds"]["warning"]
    review_min = config["suspicious_listing_thresholds"]["review_min"]
    results = listings.drop(columns=["is_suspicious"], errors="ignore").copy()
    results["의심 확률"] = probabilities
    results["판정"] = "정상"
    results.loc[probabilities >= review_min, "판정"] = "검토 필요"
    results.loc[probabilities >= warning_threshold, "판정"] = "경고"

    warning_rows = results[results["판정"] == "경고"]
    review_rows = results[results["판정"] == "검토 필요"]
    normal_rows = results[results["판정"] == "정상"]

    st.subheader("판정 요약")
    warning_metric, review_metric, normal_metric = st.columns(3)
    warning_metric.metric("경고", len(warning_rows))
    review_metric.metric("검토 필요", len(review_rows))
    normal_metric.metric("정상", len(normal_rows))

    st.subheader("경고")
    st.dataframe(warning_rows, use_container_width=True)
    st.subheader("검토 필요")
    st.dataframe(review_rows, use_container_width=True)
    st.subheader("정상")
    st.dataframe(normal_rows, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="중고거래 등록 도우미", page_icon="💰")
    st.title("중고거래 통합 화면")
    config = load_config()
    seller, operator = st.tabs(["판매자 : 등록 도우미", "운영자 : 매물 검토"])

    with seller:
        seller_tab(config)

    with operator:
        st.header("운영자 : 매물 검토")
        operator_tab(config)


if __name__ == "__main__":
    main()
