"""Step 4: Dashboard. It only loads saved files and never trains.

Run:  python -m streamlit run app.py
Needs: models.pkl, test.csv, results.csv (run trim_dataset.py, train.py, evaluate.py first)
"""
import os

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

st.set_page_config(page_title="Fraud Detection", layout="wide")
st.title("Credit Card Fraud Detection")
st.caption("5 correlation-based models: no decision trees, no if/else threshold splits.")

for f in ["models.pkl", "test.csv", "results.csv"]:
    if not os.path.exists(f):
        st.error(f"{f} not found. Run trim_dataset.py, train.py and evaluate.py first.")
        st.stop()


@st.cache_resource
def load():
    return joblib.load("models.pkl"), pd.read_csv("test.csv"), pd.read_csv("results.csv", index_col=0)


saved, test, results = load()
FEATURES, models = saved["features"], saved["models"]
model_name = st.sidebar.selectbox("Model for range / upload tests", list(models))
model = models[model_name]


def show_matrix(tn, fp, fn, tp):
    st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual genuine", "Actual fraud"],
                              columns=["Predicted genuine", "Predicted fraud"]))


def predict_rows(rows):
    """Run the chosen model on many rows; show scores if the true 'fraud' label is there."""
    out = rows.copy()
    out["fraud_probability"] = model.predict_proba(rows[FEATURES])[:, 1].round(3)
    out["prediction"] = model.predict(rows[FEATURES])
    if "fraud" in rows:
        y, p = rows["fraud"], out["prediction"]
        st.write(f"**{(y == p).mean():.2%} correct** on {len(out):,} rows")
        st.write(f"Precision {precision_score(y, p, zero_division=0):.4f} | "
                 f"Recall {recall_score(y, p, zero_division=0):.4f} | F1 {f1_score(y, p, zero_division=0):.4f}")
        show_matrix(*confusion_matrix(y, p, labels=[0, 1]).ravel())
    else:
        st.write(f"**{out['prediction'].sum():,} of {len(out):,} rows flagged as fraud**")
    st.dataframe(out, height=350)


tab1, tab2, tab3, tab4 = st.tabs(["Results", "Row range", "Custom input", "Upload CSV"])

with tab1:
    st.subheader("Test-set results")
    st.info("The whole file was trimmed to 51/49 before splitting, so the test set is ~49% fraud. "
            "Real-world fraud is rarer, so precision would be lower in practice.")
    st.dataframe(results[["Precision", "Recall", "F1", "PR-AUC"]].round(4))
    st.bar_chart(results["F1"])
    for col, (name, r) in zip(st.columns(len(results)), results.iterrows()):
        with col:
            st.write(f"**{name}**")
            show_matrix(*r[["TN", "FP", "FN", "TP"]].astype(int))

with tab2:
    st.write(f"Pick rows from **test.csv** ({len(test):,} rows the models never trained on).")
    c1, c2 = st.columns(2)
    start = c1.number_input("From row", 0, len(test) - 1, 0)
    end = c2.number_input("To row", 0, len(test) - 1, 999)
    if start <= end:
        predict_rows(test.iloc[start:end + 1])
    else:
        st.warning("'From row' must be smaller than 'To row'.")

with tab3:
    with st.form("custom"):
        c1, c2 = st.columns(2)
        values = {"distance_from_home": c1.number_input("Distance from home", 0.0, value=10.0),
                  "ratio_to_median_purchase_price": c2.number_input("Ratio to median purchase price", 0.0, value=1.0)}
        for col, f in zip(st.columns(4), FEATURES[2:]):
            values[f] = col.selectbox(f, [0, 1])
        submitted = st.form_submit_button("Is it fraud?")
    if submitted:
        row = pd.DataFrame([values])[FEATURES]
        st.dataframe(pd.DataFrame({name: {"Prediction": "FRAUD" if m.predict(row)[0] else "Genuine",
                                          "Fraud probability": f"{m.predict_proba(row)[0, 1]:.1%}"}
                                   for name, m in models.items()}).T)

with tab4:
    st.write(f"CSV needs these columns: `{', '.join(FEATURES)}`. Add a `fraud` column to also get scores.")
    file = st.file_uploader("Upload CSV", type="csv")
    if file:
        up = pd.read_csv(file)
        missing = [f for f in FEATURES if f not in up.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            predict_rows(up)