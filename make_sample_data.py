"""Generates a realistic messy sales dataset for demo/testing."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 2000
df = pd.DataFrame({
    "order_id": [f"ORD{i:05d}" for i in range(n)],
    "order_date": pd.date_range("2024-01-01", periods=n, freq="6h").astype(str),
    "category": rng.choice(["Electronics", "Clothing", "Home", "Beauty", "Sports"], n, p=[.3, .3, .2, .1, .1]),
    "region": rng.choice(["North", "South", "East", "West"], n),
    "quantity": rng.integers(1, 8, n),
    "unit_price": rng.gamma(2.5, 40, n).round(2),
    "discount_pct": rng.choice([0, 5, 10, 20], n, p=[.5, .2, .2, .1]),
    "returned": rng.choice(["Yes", "No"], n, p=[.08, .92]),
})
df["revenue"] = (df.quantity * df.unit_price * (1 - df.discount_pct / 100)).round(2)
df.loc[rng.choice(n, 120, replace=False), "unit_price"] = np.nan   # missing values
df.loc[rng.choice(n, 40, replace=False), "region"] = np.nan
df.loc[rng.choice(n, 8, replace=False), "revenue"] *= 15            # outliers
df = pd.concat([df, df.sample(15, random_state=1)])                 # duplicates
df.to_csv("sample_data/sample_sales.csv", index=False)
print("Saved", df.shape)
