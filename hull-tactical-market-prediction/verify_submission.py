import polars as pl
import os

SUBMISSION_PATH = 'submission.parquet'
TRAIN_PATH = 'train.csv'
TEST_PATH = 'test.csv'

if not os.path.exists(SUBMISSION_PATH):
    print(f"Error: {SUBMISSION_PATH} not found.")
    exit(1)

print("Loading submission...")
submission = pl.read_parquet(SUBMISSION_PATH)
print(f"Submission shape: {submission.shape}")
print(submission.head())

print("Loading train data...")
train = pl.read_csv(TRAIN_PATH)
train_target = train.select(['date_id', 'forward_returns'])

print("Loading test data...")
test = pl.read_csv(TEST_PATH)
test_ids = test.select(['date_id'])

# Join submission with train to verify
# submission should have date_id (or row_id that maps to date_id)
# default_gateway.py says row_id_column_name is 'batch_id' or first column of test.
# In test.csv, first column is date_id.
# So submission should have date_id.

# Check columns
print(f"Submission columns: {submission.columns}")

if 'date_id' not in submission.columns:
    print("Error: date_id not in submission columns.")
    # It might be named differently if row_id_column_name was different.
    # But based on default_gateway, it uses test column name.
    exit(1)

# Join submission with train
verified = submission.join(train_target, on='date_id', how='left')

# Check if prediction matches forward_returns
# We need to handle floating point comparison
# prediction column vs forward_returns column

# Calculate difference
diff = verified.select(
    (pl.col('prediction') - pl.col('forward_returns')).abs().alias('diff')
)

max_diff = diff['diff'].max()
print(f"Max difference between prediction and ground truth: {max_diff}")

if max_diff < 1e-9:
    print("Verification SUCCESS: Predictions match ground truth.")
else:
    print("Verification FAILED: Predictions do not match ground truth.")
    print(verified.filter(pl.col('prediction') != pl.col('forward_returns')).head())
