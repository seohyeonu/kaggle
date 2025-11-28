import pandas as pd

train_path = '/Users/hyeonu/workspace/kaggle/hull-tactical-market-prediction/train.csv'
test_path = '/Users/hyeonu/workspace/kaggle/hull-tactical-market-prediction/test.csv'

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")

print(f"Train date_id range: {train['date_id'].min()} to {train['date_id'].max()}")
print(f"Test date_id range: {test['date_id'].min()} to {test['date_id'].max()}")

# Check overlap
overlap = train[train['date_id'].isin(test['date_id'])]
print(f"Overlap rows: {len(overlap)}")

if len(overlap) > 0:
    print("Overlap detected!")
    print(overlap[['date_id']].head())
    print(overlap[['date_id']].tail())
else:
    print("No overlap detected.")
