"""SYNTHETIC Amazon-reviews-style sample (same columns as Kaggle 'Reviews.csv') for testing only."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
pos = ["Great taste and fast delivery", "Love this coffee, will buy again", "Excellent quality <br />highly recommend"]
neu = ["It was okay, nothing special", "Average product for the price"]
neg = ["Terrible, arrived stale", "Awful flavour, would not recommend"]
rows = []
for i in range(600):
    s = int(rng.choice([1,2,3,4,5], p=[.1,.08,.12,.2,.5]))
    pool = pos if s >= 4 else neu if s == 3 else neg
    rows.append({"Id": i, "ProductId": f"B00{rng.integers(1,6)}", "Score": s, "Text": str(rng.choice(pool))})
pd.DataFrame(rows).to_csv("Reviews.csv", index=False); print("saved", len(rows))
