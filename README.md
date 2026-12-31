# 중고거래 등록 도우미

중고거래 등록 정보를 바탕으로 판매 가격을 추천하고, 사진 카테고리와 이상 매물을 분류하는 프로젝트입니다.

## 실행 방법

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
streamlit run app.py
```

테스트 실행:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

## 주요 기능

- 판매자 화면: 사진 카테고리 분류와 가격 추천
- 운영자 화면: CSV 매물의 의심 확률 계산 및 검토 단계 분류
- 실험 코드와 결과: `src/`, `notebooks/`, `docs/`

## 데이터 출처

- `data/listings.csv`, `data/listings_reported.csv`: 프로젝트에 제공된 중고거래 매물 데이터
- `images/`: 카테고리 사진 데이터. 상세 출처와 파일별 정보는 `images/attribution.csv`에 기록되어 있으며, Open Images Dataset V7(Google)에서 제공된 이미지가 포함되어 있습니다.
- 큰 원본 이미지 폴더(`images/`, `photos_real/`)는 GitHub 업로드에서 제외합니다.
