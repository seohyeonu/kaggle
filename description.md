# 과제 설명서: Hull Tactical Market Prediction

## 1. 개요
본 과제는 Hull Tactical Market Prediction 경진대회의 데이터를 활용하여 시장 수익률을 예측하는 모델을 개발하는 것을 목표로 합니다. 수업 시간에 배운 데이터 마이닝 기법과 최신 딥러닝 아키텍처를 결합하여 적절한 머신러닝 워크플로를 수행하였습니다.

## 2. 방법론 (Methodology)

### 2.1 데이터 전처리 및 피처 엔지니어링 (Feature Engineering)
제공된 데이터는 익명화된 피처 그룹(D, E, I, M, P, S, V)으로 구성되어 있습니다. 각 그룹이 특정 시장 요인을 나타낸다고 가정하고, 다음과 같은 파생 변수를 생성하여 정보량을 늘렸습니다.
- **그룹별 통계량**: 각 그룹(예: D1~D9)에 속한 변수들의 **평균(Mean), 표준편차(Std), 최소(Min), 최대(Max), 중앙값(Median)**을 계산하여, 해당 그룹의 전반적인 수준과 변동성을 요약하는 피처를 추가하였습니다.
- **결측치 처리**: 금융 시계열 데이터의 특성을 고려하여 결측치를 0으로 대체하였습니다.
- **스케일링**: 딥러닝 모델의 학습 안정성을 위해 `StandardScaler`를 사용하여 모든 피처를 정규화하였습니다.

### 2.2 모델링 (Modeling)
단일 모델의 한계를 극복하기 위해, 서로 다른 특성을 가진 두 가지 모델을 앙상블(Ensemble)하여 사용하였습니다. 또한, 시계열 데이터의 특성을 고려하여 **5-Fold TimeSeriesSplit 교차 검증**을 수행하였습니다.

#### A. LightGBM (Gradient Boosting Machine)
- **선정 이유**: 정형 데이터(Tabular Data)에서 가장 우수한 성능을 보이는 알고리즘 중 하나로, 빠른 학습 속도와 높은 정확도를 가집니다.
- **설정**: 과적합 방지를 위해 `num_leaves`, `bagging_fraction` 등의 하이퍼파라미터를 조정하였으며, `early_stopping`을 적용하였습니다.
- **교차 검증**: 5개의 Fold에서 각각 학습된 모델들의 예측값을 평균하여 사용함으로써 일반화 성능을 극대화했습니다.

#### B. Hybrid Model (1D-CNN + Transformer)
- **구조**:
    1.  **1D-CNN (Convolutional Neural Network)**: 피처 벡터를 1차원 시퀀스로 간주하여 국소적인(Local) 패턴과 특징을 추출합니다.
    2.  **Encoder-only Transformer**: CNN이 추출한 특징들 간의 전역적인(Global) 상호작용과 의존성을 학습합니다. Self-Attention 메커니즘을 통해 중요한 피처에 가중치를 부여합니다.
    3.  **MLP (Multi-Layer Perceptron)**: 최종적으로 추출된 특징을 결합하여 수익률을 예측합니다.
- **선정 이유**: 단순한 수치 데이터에서도 딥러닝의 표현 학습(Representation Learning) 능력을 활용하여 비선형적인 관계를 포착하고자 했습니다.
- **교차 검증**: LightGBM과 마찬가지로 5-Fold 교차 검증을 통해 학습된 5개 모델의 앙상블을 사용했습니다.

### 2.3 앙상블 (Ensemble)
- **Fold Ensemble**: 각 모델(LGBM, Hybrid) 내에서 5개의 Fold 모델 예측값을 평균 냅니다.
- **Model Ensemble**: 최종적으로 LightGBM 앙상블 결과와 Hybrid Model 앙상블 결과를 **단순 평균(Simple Average)**하여 최종 예측값을 산출하였습니다. 이는 개별 모델의 편향(Bias)을 상쇄하고 일반화 성능을 높이는 효과가 있습니다.

## 3. 워크플로 (Workflow)
1.  **데이터 로드**: `train.csv` 로드 (Polars 활용).
2.  **전처리**: 결측치 처리 및 피처 엔지니어링 수행 (Mean, Std, Min, Max, Median).
3.  **데이터 분할**: `TimeSeriesSplit`을 사용하여 데이터를 5개의 Fold로 분할.
4.  **모델 학습**:
    - 각 Fold마다 LightGBM 학습.
    - 각 Fold마다 Hybrid Model (PyTorch) 학습.
    - 총 10개의 모델(5 LGBM + 5 Hybrid) 생성.
5.  **추론 (Inference)**:
    - Kaggle의 `inference_server` API를 통해 테스트 데이터에 대한 예측 수행.
    - 모든 모델의 예측값을 종합하여 평균 후 제출.

## 4. 결론
본 프로젝트를 통해 정형 데이터에 대한 부스팅 모델과 딥러닝 모델의 결합 가능성을 확인하였으며, 적절한 피처 엔지니어링과 워크플로 관리가 예측 성능에 중요한 영향을 미침을 학습하였습니다.
