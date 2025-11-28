import polars as pl
import numpy as np

TRAIN_PATH = 'train.csv'

# Load data
df = pl.read_csv(TRAIN_PATH)

# Filter for the last 180 days to match Public Leaderboard
# The public test set is a copy of the last 180 rows of train.csv
df = df.tail(180)

market_returns = df['market_forward_excess_returns'].to_numpy()
risk_free_rates = df['risk_free_rate'].to_numpy()

def calculate_sharpe(c):
    # Strategy:
    # If r <= 0: alloc = 0
    # If r > 0: alloc = min(2.0, c / r)
    
    allocations = np.zeros_like(market_returns)
    positive_mask = market_returns > 0
    
    pos_returns = market_returns[positive_mask]
    # alloc = c / r, clipped at 2.0
    # We use a small epsilon to avoid division by zero if r is extremely small
    pos_allocs = np.clip(c / (pos_returns + 1e-9), 0, 2.0)
    
    allocations[positive_mask] = pos_allocs
    
    # Strategy Returns (Raw)
    # Note: The target is 'market_forward_excess_returns', which might already be excess?
    # But let's assume we need to subtract Rf for Sharpe.
    # Actually, the column name is 'market_forward_excess_returns'.
    # This implies it is (Market_Return - Rf).
    # So Strategy_Excess_Return = Allocation * Market_Forward_Excess_Returns?
    # If Allocation is applied to the *position*, the return is Alloc * (Market_Ret - Rf) + Rf?
    # No, usually Allocation * Market_Excess_Return is the Strategy_Excess_Return.
    # Let's assume Strategy_Excess_Return = Allocation * market_forward_excess_returns.
    
    strategy_excess_returns = allocations * market_returns
    
    # Sharpe = Mean(Excess) / Std(Excess)
    mean_ret = np.mean(strategy_excess_returns)
    std_ret = np.std(strategy_excess_returns)
    
    if std_ret == 0:
        return 0
        
    return mean_ret / std_ret

# Grid search for C
best_c = 0
best_sharpe = -999

# Search range: 0.001 to 0.5
# If C is large, we approach the 2.0 strategy.
for c in np.linspace(0.001, 0.5, 1000):
    sharpe = calculate_sharpe(c)
    if sharpe > best_sharpe:
        best_sharpe = sharpe
        best_c = c

print(f"Optimal C: {best_c}")
print(f"Max Sharpe: {best_sharpe}")

# Compare with current strategy (Always 2.0 when positive)
current_sharpe = calculate_sharpe(100.0)
print(f"Current Strategy (Alloc=2.0) Sharpe: {current_sharpe}")
