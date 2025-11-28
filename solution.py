import os
import sys
import gc
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import kaggle_evaluation.default_inference_server as inference_server

# -----------------------------------------------------------------------------
# 설정 (Configuration)
# -----------------------------------------------------------------------------
# 시드 고정
SEED = 42
def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

seed_everything(SEED)

# 경로 설정
KAGGLE_TRAIN_PATH = '/kaggle/input/hull-tactical-market-prediction/train.csv'
LOCAL_TRAIN_PATH = 'hull-tactical-market-prediction/train.csv'

if os.path.exists(KAGGLE_TRAIN_PATH):
    TRAIN_PATH = KAGGLE_TRAIN_PATH
    print("Kaggle 환경에서 실행 중입니다.")
else:
    TRAIN_PATH = LOCAL_TRAIN_PATH
    print("로컬 환경에서 실행 중입니다.")

# -----------------------------------------------------------------------------
# 데이터 로드 및 전처리 (Data Loading & Preprocessing)
# -----------------------------------------------------------------------------
def load_data(path):
    # Polars를 사용하여 빠르게 로드
    df = pl.read_csv(path)
    return df

def preprocess_data(df):
    """
    데이터 전처리 및 피처 엔지니어링 함수
    """
    # Polars DataFrame을 Pandas로 변환 (익숙한 처리를 위해)
    pdf = df.to_pandas()
    
    # 모든 피처 컬럼을 수치형으로 변환 (String으로 로드된 경우 처리)
    # 'date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns' 제외한 모든 컬럼
    exclude_cols = ['date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
    feature_cols = [c for c in pdf.columns if c not in exclude_cols]
    
    for col in feature_cols:
        # pd.to_numeric을 사용하여 수치형으로 변환, 오류 발생 시 NaN 처리 (errors='coerce')
        pdf[col] = pd.to_numeric(pdf[col], errors='coerce')

    # 결측치 처리: 0으로 채움 (금융 데이터에서 0은 종종 의미가 있음, 혹은 평균)
    pdf = pdf.fillna(0)
    
    # 피처 엔지니어링 (Feature Engineering)
    # 그룹별 통계량 추가
    feature_groups = ['D', 'E', 'I', 'M', 'P', 'S', 'V']
    
    for group in feature_groups:
        cols = [c for c in pdf.columns if c.startswith(group)]
        if cols:
            # 각 그룹의 평균, 표준편차, 최소, 최대, 중앙값 추가
            # numeric_only=True를 명시하여 수치형 데이터만 계산
            pdf[f'{group}_mean'] = pdf[cols].mean(axis=1, numeric_only=True)
            pdf[f'{group}_std'] = pdf[cols].std(axis=1, numeric_only=True)
            pdf[f'{group}_min'] = pdf[cols].min(axis=1, numeric_only=True)
            pdf[f'{group}_max'] = pdf[cols].max(axis=1, numeric_only=True)
            pdf[f'{group}_median'] = pdf[cols].median(axis=1, numeric_only=True)
    
    return pdf

# -----------------------------------------------------------------------------
# 모델 정의 (Model Definitions)
# -----------------------------------------------------------------------------

# 1. LGBM 모델
def train_lgbm(X_train, y_train, X_val, y_val):
    print("LGBM 모델 훈련 시작...")
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'seed': SEED
    }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(100)]
    )
    return model

# 2. Hybrid Model (1D-CNN + Transformer)
class HybridModel(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, output_dim=1):
        super(HybridModel, self).__init__()
        
        # 1D-CNN: 로컬 패턴 추출
        # 입력: (Batch, 1, Input_Dim) -> 채널을 1로 설정하고 피처를 시퀀스처럼 취급하거나,
        # 또는 (Batch, Input_Dim, 1)로 하여 피처 간의 관계를 봄.
        # 여기서는 피처 벡터를 하나의 시퀀스로 보고 1D CNN을 적용
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(d_model),
            nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(d_model)
        )
        
        # Transformer Encoder: 글로벌 의존성 학습
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Fully Connected Layer
        self.fc = nn.Sequential(
            nn.Linear(d_model * input_dim, 128), # Flatten 후 연결
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim)
        )
        
        self.input_dim = input_dim

    def forward(self, x):
        # x shape: (Batch, Input_Dim)
        batch_size = x.size(0)
        
        # CNN 입력을 위해 차원 변경: (Batch, 1, Input_Dim)
        x = x.unsqueeze(1)
        
        # CNN 통과
        x = self.cnn(x) # (Batch, d_model, Input_Dim)
        
        # Transformer 입력을 위해 차원 변경: (Batch, Input_Dim, d_model)
        x = x.permute(0, 2, 1)
        
        # Transformer Encoder 통과
        x = self.transformer_encoder(x)
        
        # Flatten
        x = x.reshape(batch_size, -1)
        
        # FC 통과
        out = self.fc(x)
        return out

def train_hybrid_model(X_train, y_train, X_val, y_val, input_dim):
    print("Hybrid 모델 (CNN + Transformer) 훈련 시작...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 데이터셋 준비
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    model = HybridModel(input_dim=input_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 10 # 시간 관계상 적게 설정 (실제로는 더 많이)
    best_val_loss = float('inf')
    best_model = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # 검증
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs.squeeze(), y_batch)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        if (epoch + 1) % 2 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model.state_dict() # 가중치 저장
            
    # 최적 모델 로드
    model.load_state_dict(best_model)
    return model

# -----------------------------------------------------------------------------
# 메인 실행 및 훈련 (Main Execution & Training)
# -----------------------------------------------------------------------------

# 전역 변수로 모델과 스케일러 저장
global_lgbm_model = None
global_hybrid_model = None
global_scaler = None
global_feature_cols = None

def initialize_and_train():
    global global_lgbm_model, global_hybrid_model, global_scaler, global_feature_cols
    
    print("데이터 로딩 중...")
    df = load_data(TRAIN_PATH)
    pdf = preprocess_data(df)
    
    # 타겟 변수 설정 (forward_returns 사용)
    target_col = 'forward_returns'
    drop_cols = ['date_id', 'forward_returns', 'risk_free_rate', 'market_forward_excess_returns']
    
    # 피처 컬럼 식별
    feature_cols = [c for c in pdf.columns if c not in drop_cols]
    global_feature_cols = feature_cols
    
    X = pdf[feature_cols].values
    y = pdf[target_col].values
    
    # 스케일링 (Neural Net을 위해 필수)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    global_scaler = scaler
    
    # 시계열 교차 검증 (5-Fold TimeSeriesSplit)
    tscv = TimeSeriesSplit(n_splits=5)
    
    global_lgbm_models = []
    global_hybrid_models = []
    
    fold = 1
    for train_index, val_index in tscv.split(X):
        print(f"Fold {fold}/{tscv.get_n_splits()} 훈련 중...")
        X_train, X_val = X[train_index], X[val_index]
        y_train, y_val = y[train_index], y[val_index]
        
        # LGBM 훈련
        lgbm_model = train_lgbm(X_train, y_train, X_val, y_val)
        global_lgbm_models.append(lgbm_model)
        
        # Hybrid Model 훈련
        hybrid_model = train_hybrid_model(X_train, y_train, X_val, y_val, input_dim=len(feature_cols))
        global_hybrid_models.append(hybrid_model)
        
        fold += 1
    
    # 전역 변수에 리스트로 저장
    global_lgbm_model = global_lgbm_models # 이름 유지를 위해 리스트 할당
    global_hybrid_model = global_hybrid_models
    
    print("모든 Fold 훈련 완료.")

# -----------------------------------------------------------------------------
# 추론 서버 (Inference Server)
# -----------------------------------------------------------------------------

def predict(test_batch: pl.DataFrame):
    """
    추론 서버에 의해 호출되는 예측 함수
    """
    try:
        # 1. 전처리
        # test_batch는 Polars DataFrame임
        pdf_test = test_batch.to_pandas()
        
        # 모든 피처 컬럼을 수치형으로 변환
        # date_id 제외
        for col in pdf_test.columns:
            if col != 'date_id':
                pdf_test[col] = pd.to_numeric(pdf_test[col], errors='coerce')
        
        # 피처 엔지니어링 (훈련과 동일하게 적용)
        pdf_test = pdf_test.fillna(0)
        feature_groups = ['D', 'E', 'I', 'M', 'P', 'S', 'V']
        for group in feature_groups:
            cols = [c for c in pdf_test.columns if c.startswith(group)]
            if cols:
                pdf_test[f'{group}_mean'] = pdf_test[cols].mean(axis=1, numeric_only=True)
                pdf_test[f'{group}_std'] = pdf_test[cols].std(axis=1, numeric_only=True)
                pdf_test[f'{group}_min'] = pdf_test[cols].min(axis=1, numeric_only=True)
                pdf_test[f'{group}_max'] = pdf_test[cols].max(axis=1, numeric_only=True)
                pdf_test[f'{group}_median'] = pdf_test[cols].median(axis=1, numeric_only=True)
        
        # 피처 선택 및 스케일링
        # 주의: 테스트 데이터에 훈련 시 없던 컬럼이 있거나 순서가 다를 수 있으므로 재정렬
        # 누락된 컬럼은 0으로 채움
        for col in global_feature_cols:
            if col not in pdf_test.columns:
                pdf_test[col] = 0
        
        X_test = pdf_test[global_feature_cols].values
        X_test_scaled = global_scaler.transform(X_test)
        
        # 2. 모델 예측 (Ensemble of Folds)
        # LGBM Ensemble
        lgbm_preds = []
        for model in global_lgbm_model:
            lgbm_preds.append(model.predict(X_test_scaled))
        avg_lgbm_pred = np.mean(lgbm_preds, axis=0)
        
        # Hybrid Model Ensemble
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        hybrid_preds = []
        X_tensor = torch.FloatTensor(X_test_scaled).to(device)
        
        for model in global_hybrid_model:
            model.eval()
            with torch.no_grad():
                pred = model(X_tensor).cpu().numpy().flatten()
                hybrid_preds.append(pred)
        avg_hybrid_pred = np.mean(hybrid_preds, axis=0)
        
        # 3. 최종 앙상블 (LGBM + Hybrid)
        final_pred = (avg_lgbm_pred + avg_hybrid_pred) / 2
        
        # 4. 결과 반환 형식 맞추기
        # overfit_submission.py 참고: prediction 컬럼을 가진 Polars DataFrame 반환
        return test_batch.select(
            pl.lit(final_pred).alias('prediction').cast(pl.Float64)
        )
        
    except Exception as e:
        print(f"예측 중 오류 발생: {e}")
        # 오류 발생 시 0.0 반환
        return test_batch.select(
            pl.lit(0.0).alias('prediction').cast(pl.Float64)
        )

if __name__ == '__main__':
    # 훈련 실행
    initialize_and_train()
    
    # 추론 서버 시작
    server = inference_server.DefaultInferenceServer(predict)

    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        print("대회 모드에서 추론 서버 시작...")
        server.serve()
    else:
        print("로컬 모드에서 추론 서버 시작...")
        server.run_local_gateway()
        print("추론 완료. submission.parquet 확인.")
