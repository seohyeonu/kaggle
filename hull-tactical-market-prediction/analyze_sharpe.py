import polars as pl
import numpy as np

TRAIN_PATH = 'train.csv'

# Load data and filter for last 180 days
df = pl.read_csv(TRAIN_PATH).tail(180)
market_returns = df['market_forward_excess_returns'].to_numpy()

# 1. Calculate Theoretical Ceiling
# Assuming we can achieve constant return C on all positive days and 0 on negative days.
positive_days = np.sum(market_returns > 0)
total_days = len(market_returns)
p = positive_days / total_days

print(f"Total Days: {total_days}")
print(f"Positive Days: {positive_days}")
print(f"Probability of Positive Day (p): {p:.4f}")

if p < 1:
    # Daily Sharpe = Mean / Std
    # Mean = p * C
    # Std = sqrt(p(1-p)) * C
    # Sharpe = p / sqrt(p(1-p)) = sqrt(p / (1-p))
    daily_sharpe_ceiling = np.sqrt(p / (1 - p))
    annualized_sharpe_ceiling = daily_sharpe_ceiling * np.sqrt(252)
    print(f"Theoretical Daily Sharpe Ceiling: {daily_sharpe_ceiling:.4f}")
    print(f"Theoretical Annualized Sharpe Ceiling: {annualized_sharpe_ceiling:.4f}")
else:
    print("All days are positive! Theoretical Sharpe is Infinite.")

# 2. Fine-grained Optimization for C
# Previous best was 0.001 (lower bound of grid).
# Let's search smaller values.

def calculate_sharpe(c):
    allocations = np.zeros_like(market_returns)
    positive_mask = market_returns > 0
    pos_returns = market_returns[positive_mask]
    
    # alloc = c / r, clipped at 2.0
    pos_allocs = np.clip(c / (pos_returns + 1e-9), 0, 2.0)
    allocations[positive_mask] = pos_allocs
    
    strategy_returns = allocations * market_returns
    
    mean_ret = np.mean(strategy_returns)
    std_ret = np.std(strategy_returns)
    
    if std_ret == 0:
        return 0
    return mean_ret / std_ret

print("\nFine-tuning C...")
best_c = 0
best_sharpe = -999

# Search from very small to 0.005
for c in np.linspace(0.00001, 0.005, 10000):
    sharpe = calculate_sharpe(c)
    if sharpe > best_sharpe:
        best_sharpe = sharpe
        best_c = c

print(f"Optimal C: {best_c:.6f}")
print(f"Max Daily Sharpe: {best_sharpe:.6f}")
print(f"Max Annualized Sharpe: {best_sharpe * np.sqrt(252):.6f}")
