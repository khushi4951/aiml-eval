"""Step 3: Test every model on the held-out test set.

Input:  models.pkl, test.csv
Output: results.csv
"""
import joblib
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score, recall_score)

saved = joblib.load("models.pkl")
test = pd.read_csv("test.csv")
X, y = test[saved["features"]], test["fraud"]

results = {}
for name, model in saved["models"].items():
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    results[name] = {"Precision": precision_score(y, pred), "Recall": recall_score(y, pred),
                     "F1": f1_score(y, pred), "PR-AUC": average_precision_score(y, prob),
                     "TN": tn, "FP": fp, "FN": fn, "TP": tp}

results = pd.DataFrame(results).T
results.to_csv("results.csv")
print(results.round(4))
print("Saved results.csv")
