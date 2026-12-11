"""Step 2: Split 80/20 and train 5 models.

Input:  card_transdata_balanced.csv
Output: train.csv, test.csv, models.pkl
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

FEATURES = ["distance_from_home", "ratio_to_median_purchase_price", "repeat_retailer",
            "used_chip", "used_pin_number", "online_order"]

df = pd.read_csv("card_transdata_balanced.csv")

# 80/20 split, keeping the same fraud share in both parts.
train, test = train_test_split(df, test_size=0.2, stratify=df["fraud"], random_state=42)
train.to_csv("train.csv", index=False)
test.to_csv("test.csv", index=False)
print("Train rows:", len(train), "| Test rows:", len(test))


def pipeline(model):
    # log1p shrinks the skewed distance/ratio values, StandardScaler puts all features on one scale.
    # Both are fitted on the training rows only (inside .fit), so nothing leaks from the test set.
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), model)


# 5 models that learn weights, distances or distributions: no trees, no if/else threshold splits.
models = {
    "Logistic Regression": pipeline(LogisticRegression(max_iter=1000)),
    "Naive Bayes": pipeline(GaussianNB()),
    "LDA": pipeline(LinearDiscriminantAnalysis()),
    "KNN": pipeline(KNeighborsClassifier(n_neighbors=15)),
    "Linear SVM": pipeline(CalibratedClassifierCV(LinearSVC(), cv=3)),  # calibrated to give probabilities
}

for name, model in models.items():
    model.fit(train[FEATURES], train["fraud"])
    print("Trained", name)

joblib.dump({"features": FEATURES, "models": models}, "models.pkl")
print("Saved models.pkl")