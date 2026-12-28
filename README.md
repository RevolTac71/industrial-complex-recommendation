# 여기찍조 | 산업단지 입지 추천

부산·울산·경남의 산업단지를 대상으로 기업의 입지 조건에 맞는 후보지를 비교하는 Streamlit 서비스입니다. 공개 공간 데이터와 정규화된 지표를 활용하고, 사용자의 요구사항을 평가 가중치로 반영합니다.

## 주요 기능

- 지역여건, 물류, 산업혁신, 생활정주, 근로자 이동의 다섯 기준으로 후보지 평가
- 자연어 요구사항에 따른 Gemini 가중치 추천 및 사용자 직접 조정
- 상위 후보지의 Folium 지도 표시와 점수 비교
- 산업단지별 생산성 예측 자료와 상세 정보 표시

## 분석 흐름

```mermaid
flowchart LR
    A[공공·공간 데이터] --> B[전처리 및 지표 정규화]
    C[기업 요구사항] --> D[가중치 추천 및 조정]
    B --> E[후보지 점수 계산]
    D --> E
    E --> F[순위와 지도 시각화]
```

입지 추천 결과는 입력 데이터와 가중치에 따라 달라집니다. 실제 입주 가능 여부나 사업 성과를 보장하지 않습니다.

## 기술 구성

| 영역 | 기술 |
| --- | --- |
| 분석 | pandas, GeoPandas, NumPy, Shapely |
| 지도 및 화면 | Streamlit, Folium |
| 데이터 저장 | PostgreSQL, SQLAlchemy |
| 자연어 처리 | Gemini API |

## 저장소 구조

- [app.py](app.py): 웹 화면 및 데이터 연결
- [analysis/](analysis/): 공간 분석 인터페이스와 평가 파이프라인
- [llm/](llm/): 자연어 입력 및 상세 정보 처리
- [data/](data/): 분석용 데이터
- [eda.ipynb](eda.ipynb): 탐색적 데이터 분석
- [docs/blueprint.md](docs/blueprint.md): 설계 및 데이터 흐름

## 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

일부 기능은 `DATABASE_URL`(또는 Streamlit 설정) 및 `GEMINI_API_KEY` 설정이 필요합니다. 실제 데이터와 실행 환경의 현재 유효성은 별도로 확인해야 합니다.
