"""Creates data/sample_sales.csv and data/sample_sales.xlsx (with missing values + duplicates on purpose)."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 300
regions = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.25, 0.25, 0.2])
cats = rng.choice(["Electronics", "Clothing", "Home", "Sports"], n)
price_base = {"Electronics": 300, "Clothing": 45, "Home": 90, "Sports": 70}
region_mult = {"North": 1.15, "South": 0.95, "East": 1.0, "West": 0.9}
dates = pd.date_range("2024-01-01", periods=n, freq="2D")
qty = rng.integers(1, 8, n)
unit = np.array([price_base[c] for c in cats]) * rng.uniform(0.85, 1.15, n).round(2)
growth = np.linspace(1.0, 1.6, n)  # upward trend over time
discount = rng.choice([0, 0.05, 0.1, 0.2], n)
revenue = (qty * unit * (1 - discount) * np.array([region_mult[r] for r in regions]) * growth).round(2)
df = pd.DataFrame({
    "order_id": np.arange(1001, 1001 + n), "order_date": dates.strftime("%Y-%m-%d"), "region": regions,
    "category": cats, "quantity": qty, "unit_price": unit.round(2), "discount": discount,
    "revenue": revenue, "customer_age": rng.integers(18, 70, n).astype(float),
    "rating": rng.choice([1, 2, 3, 4, 5], n, p=[0.05, 0.1, 0.2, 0.35, 0.3]).astype(float),
})
for col, k in [("discount", 12), ("customer_age", 18), ("rating", 25)]:
    df.loc[rng.choice(n, k, replace=False), col] = np.nan
df = pd.concat([df, df.sample(10, random_state=1)], ignore_index=True)  # 10 duplicate rows

out = Path(__file__).resolve().parent.parent / "data"
out.mkdir(exist_ok=True)
df.to_csv(out / "sample_sales.csv", index=False)
df.to_excel(out / "sample_sales.xlsx", index=False)
print("Wrote", df.shape, "to", out)


# ---- second dataset: customer churn (classification target = "churn")
m = 500
age = rng.integers(18, 75, m)
tenure = rng.integers(1, 72, m)
monthly = rng.normal(70, 25, m).clip(20, 140).round(2)
contract = rng.choice(["Month-to-month", "One year", "Two year"], m, p=[0.55, 0.25, 0.2])
calls = rng.poisson(2, m)
logit = (-1.2 + 0.025 * (monthly - 70) - 0.045 * tenure + 0.35 * calls
         + np.where(contract == "Month-to-month", 1.1, np.where(contract == "One year", -0.2, -0.9)))
churn = np.where(rng.random(m) < 1 / (1 + np.exp(-logit)), "Yes", "No")
cust = pd.DataFrame({"customer_id": np.arange(5001, 5001 + m), "age": age, "tenure_months": tenure,
                     "monthly_charges": monthly, "contract_type": contract, "support_calls": calls, "churn": churn})
cust.loc[rng.choice(m, 15, replace=False), "monthly_charges"] = np.nan
cust.to_csv(out / "sample_customers.csv", index=False)
print("Wrote customers", cust.shape, "churn rate", (cust.churn == "Yes").mean().round(3))
