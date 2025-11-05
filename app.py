import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Diabetes Readmission Risk", layout="wide")

ART_DIR = Path("artifacts")

# ------------- Helper functions -------------

@st.cache_resource
def load_artifacts():
    with open(ART_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(ART_DIR / "columns.json") as f:
        columns = json.load(f)
    bg = pd.read_parquet(ART_DIR / "background.parquet")
    examples = pd.read_parquet(ART_DIR / "examples.parquet")
    metrics = None
    try:
        with open(ART_DIR / "metrics.json") as f:
            metrics = json.load(f)
    except Exception:
        pass
    return model, columns, bg, examples, metrics

model, columns, bg, examples, metrics = load_artifacts()

# ensure numeric float32 with exact column order for model input
def coerce_and_align(df_in: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for c in columns:
        if c not in df_in.columns:
            df_in[c] = 0.0
    df_out = df_in[columns].copy()
    df_out = df_out.astype(np.float32)
    return df_out


# ------------- Streamlit app -------------

st.title("🏥 Diabetes 30-Day Readmission Risk")

# ---------- Sidebar controls ----------
with st.sidebar:
    st.header("Patient Input")
    mode = st.radio("Choose input source", ["Pick example", "Upload encoded CSV (same columns)"])

    threshold = st.slider("Flag threshold (probability)", 0.05, 0.95, 0.30, 0.01,
                          help="Patients with predicted risk ≥ threshold are flagged for follow-up.")

    st.markdown("---")
    st.subheader("About")
    st.write(
        "- **Model**: XGBoost classifier\n"
        "- **Explainability**: SHAP TreeExplainer\n"
        "- **Data**: UCI Diabetes 130-US Hospitals (preprocessed & encoded)"
    )


# ---------- Select / upload patient rows ----------
if mode == "Pick example":
    example_ids = list(range(1, len(examples) + 1))
    idx = st.selectbox("Select Patient", example_ids, index=len(examples)//2)
    row_display = examples.iloc[[idx - 1]].copy()
    # strip helper cols for feeding the model
    cols_clean = [c for c in examples.columns if not c.startswith("__")]
    x_row_num = row_display[cols_clean].astype(np.float32)
    X_num = x_row_num
    y_true = row_display["__y_true__"].iloc[0] if "__y_true__" in row_display.columns else None
else:
    up = st.file_uploader("Upload encoded CSV (columns must match training columns.json)", type=["csv"])
    if up is not None:
        df_up = pd.read_csv(up)
        X_num = coerce_and_align(df_up, columns).astype(np.float32)
        y_true = None
        st.success(f"Loaded {len(X_num)} rows.")
    else:
        st.info("Upload an encoded CSV to continue (or switch to 'Pick example').")
        st.stop()

# ---------- Model prediction ----------
probas = model.predict_proba(X_num)[:, 1]
preds = (probas >= threshold).astype(int)

# ---------- Layout ----------
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("Prediction")
    if len(X_num) == 1:
        p = float(probas[0])
        pred = int(preds[0])
        tag = "⚠️ **Flag for follow-up**" if p >= threshold else "✅ Not flagged"

        # --- side-by-side metrics: prediction and ground truth ---
        m_pred, m_gt = st.columns([1, 1])
        m_pred.metric("Predicted 30-day readmission risk", f"{p:.1%}",
                      help="Model probability for this patient")

        if y_true is not None:
            gt_label = "1 (Readmitted)" if int(y_true) == 1 else "0 (Not readmitted)"
            gt_icon  = "🔴" if int(y_true) == 1 else "🟢"
            m_gt.metric("Ground truth", f"{gt_icon} {gt_label}")
        else:
            m_gt.metric("Ground truth", "—")

        st.markdown(tag)
    else:
        st.write("Batch predictions:")
        df_out = pd.DataFrame({"prob_readmit_30d": probas, "flag": preds})
        st.dataframe(df_out.head(50), use_container_width=True)

    # Headline metrics
    if metrics:
        st.markdown("### Model headline metrics")
        st.write(f"**AUC**: {metrics['auc']:.3f}")
        st.caption("Confusion matrix:")
        cm = np.array(metrics["confusion_matrix"])
        st.write(pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))

with col_right:
    st.subheader("Patient-level explanation (SHAP)")

    # Build a small explainer only once (cache via session_state)
    if "shap_explainer" not in st.session_state:
        bg_float = bg.astype(np.float32)  # small background for speed
        st.session_state["shap_explainer"] = shap.TreeExplainer(
            model, data=bg_float, feature_perturbation="interventional"
        )
    explainer = st.session_state["shap_explainer"]

    # Compute SHAP for the current selection (limit rows for speed)
    X_view = X_num.iloc[[0]].copy() if len(X_num) > 0 else X_num
    if len(X_view) == 1:
        shap_vals = explainer.shap_values(X_view)

        # Waterfall (single patient) — manage figure lifecycle to avoid overlaps
        st.caption("Top drivers for this patient's prediction")
        fig_w = plt.figure(figsize=(8, 5))
        shap.plots._waterfall.waterfall_legacy(
            explainer.expected_value, shap_vals[0], feature_names=X_view.columns, show=False
        )
        st.pyplot(fig_w, bbox_inches="tight", pad_inches=0.2)
        plt.clf(); plt.close(fig_w)
    else:
        st.info("Select a single row to view a per-patient explanation.")

# ---------- Global feature importance + Suggested next steps (side-by-side) ----------
st.markdown("---")
col_global, col_actions = st.columns([2, 1])

with col_global:
    st.subheader("Global feature importance (SHAP summary)")
    st.caption("Across the population: which features push risk higher (right) or lower (left).")
    st.image(str('./global_shap.png'), caption="Global SHAP summary (from notebook)")

with col_actions:
    st.markdown("### Suggested next steps")
    if len(X_num) >= 1:
        row = X_num.iloc[0]
        suggestions = []

        # These rely on your encoded columns; adjust names to your encoding if needed
        if any(c.startswith("A1Cresult_>") for c in row.index if row[c] == 1):
            suggestions.append("A1C elevated → schedule endocrinology follow-up within 2–4 weeks.")
        if "number_inpatient" in row and row["number_inpatient"] >= 2:
            suggestions.append("Multiple recent inpatient visits → care-management call within 48 hours.")
        if any(c.startswith("discharge_disposition_id_") and row[c] == 1 for c in row.index):
            suggestions.append("Non-home discharge disposition → consider home-health check.")

        if suggestions:
            for s in suggestions:
                st.write(f"- {s}")
        else:
            st.write("_No specific suggestions fired for this example row._")
