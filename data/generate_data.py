"""
Generates a realistic synthetic customer dataset for clustering.
Simulates 3 natural customer segments (budget, mid-tier, premium)
with deliberately different feature scales so scaling's effect is visible.
"""
import numpy as np
import pandas as pd

np.random.seed(42)

def make_segment(n, age_mu, age_sd, income_mu, income_sd, spend_mu, spend_sd, visits_mu, visits_sd):
    return pd.DataFrame({
        "Age": np.random.normal(age_mu, age_sd, n).clip(18, 75),
        "AnnualIncome_INR": np.random.normal(income_mu, income_sd, n).clip(80000, 3000000),
        "SpendingScore": np.random.normal(spend_mu, spend_sd, n).clip(1, 100),
        "VisitsPerMonth": np.random.normal(visits_mu, visits_sd, n).clip(0, 30),
    })

# Three latent segments (unknown to the "analyst" — that's what clustering should recover)
budget   = make_segment(180, 28, 6,  350000, 60000,  25, 10,  2, 1)
mid_tier = make_segment(220, 38, 8,  900000, 150000, 55, 12,  6, 2)
premium  = make_segment(100, 45, 9, 2200000, 400000, 82, 8,  12, 3)

df = pd.concat([budget, mid_tier, premium], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
df.insert(0, "CustomerID", [f"CUST{i:04d}" for i in range(1, len(df) + 1)])

# A couple of realistic messy touches: mild noise column + a few missing values
df["LoyaltyPoints_noise"] = np.random.randint(0, 5000, size=len(df))  # irrelevant/noisy feature
mask = np.random.rand(len(df)) < 0.02
df.loc[mask, "SpendingScore"] = np.nan

df.to_csv("/home/claude/task14-cluster-prep/data/customers.csv", index=False)
print(df.shape)
print(df.head())
