"""Step 1: Trim the dataset to 51% genuine / 49% fraud.

Input:  card_transdata.csv
Output: card_transdata_balanced.csv
"""
import pandas as pd

df = pd.read_csv("card_transdata.csv")
print("Original rows:", len(df), "| fraud share:", round(df["fraud"].mean() * 100, 2), "%")

# Drop the column we decided not to use, then remove exact duplicate rows
# (so the same row can never end up in both train and test).
df = df.drop(columns=["distance_from_last_transaction"])
df = df.drop_duplicates()
df["fraud"] = df["fraud"].astype(int)

# Keep every fraud row; randomly pick genuine rows so genuine = 51%, fraud = 49%.
fraud = df[df["fraud"] == 1]
n_genuine = round(len(fraud) * 51 / 49)
genuine = df[df["fraud"] == 0].sample(n=n_genuine, random_state=42)

# Join and shuffle.
balanced = pd.concat([fraud, genuine]).sample(frac=1, random_state=42)
balanced.to_csv("card_transdata_balanced.csv", index=False)

print("Balanced rows:", len(balanced), "| fraud:", len(fraud), "| genuine:", n_genuine)
print("Saved card_transdata_balanced.csv")