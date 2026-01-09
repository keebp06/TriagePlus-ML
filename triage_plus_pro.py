import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

import plotly.express as px
import shap
import matplotlib.pyplot as plt
from io import StringIO
import os


# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="Triage+ PRO Diagnosis System",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Triage+ PRO — AI-Driven Diagnosis & Triage")
st.caption("Balanced • Calibrated-ish • Explainable • NOT a medical device.")


# -------------------------------------------------
# Helper: fix comma CSVs saved wrong (one-column)
# -------------------------------------------------
def fix_comma_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    If file was saved such that the entire CSV is in a single column
    (e.g., header 'Disease,Description'), split it into proper columns.
    """
    if df.shape[1] == 1:
        header = df.columns[0]
        cols = [c.strip() for c in header.split(",")]
        split = df.iloc[:, 0].astype(str).str.split(",", n=len(cols) - 1, expand=True)
        split.columns = cols
        return split
    return df


# -------------------------------------------------
# Data loading functions
# -------------------------------------------------
@st.cache_data(show_spinner=False)
def load_main_data():
    if not os.path.exists("Training.csv") or not os.path.exists("Testing.csv"):
        return None, None, None, None

    train = pd.read_csv("Training.csv")
    test = pd.read_csv("Testing.csv")

    if "prognosis" not in train.columns or "prognosis" not in test.columns:
        return None, None, None, None

    train["prognosis"] = train["prognosis"].astype(str).str.strip()
    test["prognosis"] = test["prognosis"].astype(str).str.strip()

    full = pd.concat([train, test], ignore_index=True).drop_duplicates()

    # Split features / target
    X = full.drop(columns=["prognosis"])
    y = full["prognosis"].astype(str)

    # Clean column names: non-empty and unique
    clean_cols = []
    seen = {}
    for i, c in enumerate(X.columns):
        name = str(c).strip()

        # Fix unnamed / blank columns
        if name == "" or name.lower().startswith("unnamed"):
            name = f"feature_{i}"

        # Ensure uniqueness
        if name in seen:
            seen[name] += 1
            name = f"{name}__dup{seen[name]}"
        else:
            seen[name] = 0

        clean_cols.append(name)

    X.columns = clean_cols

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    return X, y_enc, y, le


@st.cache_data(show_spinner=False)
def load_symptom_precaution():
    if not os.path.exists("symptom_precaution.csv"):
        return None
    df = pd.read_csv("symptom_precaution.csv")
    df = fix_comma_csv(df)
    df["Disease"] = df["Disease"].astype(str).str.strip()
    return df


@st.cache_data(show_spinner=False)
def load_disease_description():
    if not os.path.exists("disease_description.csv"):
        return None
    df = pd.read_csv("disease_description.csv")
    df = fix_comma_csv(df)
    df["Disease"] = df["Disease"].astype(str).str.strip()
    return df


@st.cache_data(show_spinner=False)
def load_symptom_severity():
    if not os.path.exists("symptom_severity.csv"):
        return None
    df = pd.read_csv("symptom_severity.csv")
    df = fix_comma_csv(df)
    df["Symptom"] = df["Symptom"].astype(str).str.strip()
    return df


@st.cache_data(show_spinner=False)
def load_triage_knowledge():
    if not os.path.exists("triage_knowledge.csv"):
        return None
    df = pd.read_csv("triage_knowledge.csv")
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip()
    return df


# ============================================================
# FIXED — Load & Clean Main Dataset
# ============================================================

@st.cache_data(show_spinner=False)
def load_main_data():
    train = pd.read_csv("Training.csv")
    test  = pd.read_csv("Testing.csv")

    # Clean prognosis text
    train["prognosis"] = train["prognosis"].astype(str).str.strip()
    test["prognosis"] = test["prognosis"].astype(str).str.strip()

    # Merge & drop duplicates
    full = pd.concat([train, test], ignore_index=True).drop_duplicates()

    # Split features/labels
    X = full.drop(columns=["prognosis"])
    y = full["prognosis"].astype(str)

    # Fix column names
    clean_cols = []
    seen = {}
    for i, c in enumerate(X.columns):
        name = str(c).strip()

        # Fix blank or unnamed
        if name == "" or name.lower().startswith("unnamed"):
            name = f"feature_{i}"

        # Ensure uniqueness
        if name in seen:
            seen[name] += 1
            name = f"{name}__dup{seen[name]}"
        else:
            seen[name] = 0

        clean_cols.append(name)

    X.columns = clean_cols

    # Encode prognosis labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    return X, y_enc, y, le


# ============================================================
# FIXED — Convert ALL symptoms to binary 0/1
# ============================================================

def clean_binary(df):
    df = df.copy()
    for col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.lower()
            .str.strip()
            .replace({
                "yes": 1, "y": 1, "true": 1, "1": 1,
                "no": 0, "n": 0, "false": 0, "0": 0
            })
        )
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


# ============================================================
# LOAD + CLEAN (only once)
# ============================================================

X, y_enc, y_raw, label_encoder = load_main_data()

# Clean symptoms to NUMERIC 0/1
X = clean_binary(X)

# Remove duplicated columns
X = X.loc[:, ~X.columns.duplicated()]

# NO severity weighting here — it broke the model earlier


precaution_df = load_symptom_precaution()
disease_desc_df = load_disease_description()
severity_df = load_symptom_severity()     
triage_df = load_triage_knowledge()


# ============================================================
# Train/Validation Split (AFTER cleaning, correct order!)
# ============================================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y_enc, stratify=y_enc, test_size=0.2, random_state=42
)


# ============================================================
# Train LightGBM model
# ============================================================

@st.cache_resource(show_spinner=False)
def train_model(X_tr, y_tr):
    model = lgb.LGBMClassifier(
        n_estimators=700,
        learning_rate=0.03,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_tr, y_tr)
    return model


model = train_model(X_train, y_train)


# Validation metrics
y_val_pred = model.predict(X_valid)
val_acc = accuracy_score(y_valid, y_val_pred)
val_f1 = f1_score(y_valid, y_val_pred, average="macro")

st.sidebar.header("📊 Model Performance")
st.sidebar.metric("Accuracy", f"{val_acc:.3f}")
st.sidebar.metric("Macro F1-Score", f"{val_f1:.3f}")
st.sidebar.write("Model: **LightGBM (balanced)**")
st.sidebar.write(f"Classes: {len(label_encoder.classes_)} diseases")


# -------------------------------------------------
# Utility: triage recommendation
# -------------------------------------------------
def get_triage_for_disease(disease_name: str):
    if triage_df is None or "Disease" not in triage_df.columns:
        return None

    row = triage_df[triage_df["Disease"].str.lower() == disease_name.lower()]
    if row.empty:
        return None

    urgency = row.iloc[0].get("Urgency", "")
    specialist = row.iloc[0].get("Specialist", "")
    advice = row.iloc[0].get("Advice", "")

    # colour coding urgency level
    color_map = {
        "Urgent": "🔴 Emergency (Red Level)",
        "See doctor": "🟡 Moderate (Yellow Level)",
        "Self-healing": "🟢 Mild (Green Level)"
    }
    triage_color = color_map.get(urgency, "⚪ Unknown Urgency Level")

    return triage_color, urgency, specialist, advice


# -------------------------------------------------
# Tabs
# -------------------------------------------------
tab_diag, tab_symptoms, tab_diseases, tab_severity, tab_explain = st.tabs(
    ["🩺 Diagnosis", "🧾 Symptoms Info", "📚 Disease Info", "📊 Severity Map", "🧠 Explainability"]
)


# -------------------------------------------------
# TAB 1 — Diagnosis
# -------------------------------------------------
with tab_diag:
    st.subheader("🩺 Symptom-based Diagnosis")

    st.write("Enter your symptoms separated by commas. Example:")
    st.code("fever, headache, nausea, vomiting")

    symptom_input = st.text_input("Your symptoms:", "")

    if symptom_input.strip():
        user_syms = [
            s.strip().replace(" ", "_").lower()
            for s in symptom_input.split(",")
            if s.strip()
        ]

        # Build feature vector
        input_vec = np.zeros(len(X.columns), dtype=int)
        col_map = {c.lower(): i for i, c in enumerate(X.columns)}

        for s in user_syms:
            if s in col_map:
                input_vec[col_map[s]] = 1

        input_df = pd.DataFrame([input_vec], columns=X.columns)

        # Predict
        probs = model.predict_proba(input_df)[0]
        classes = label_encoder.classes_
        top_idx = np.argsort(probs)[::-1][:5]
        top_diseases = [classes[i] for i in top_idx]
        top_probs = [float(probs[i] * 100) for i in top_idx]

        # Bar colors based on triage if available
        bar_colors = []
        urgency_color_map = {
            "Urgent": "#e74c3c",
            "See doctor": "#f1c40f",
            "Self-healing": "#2ecc71"
        }
        for dis in top_diseases:
            triage_info = get_triage_for_disease(dis)
            if triage_info:
                triage_color, urgency, specialist, advice = triage_info
                bar_colors.append(urgency_color_map.get(urgency, "#95a5a6"))
            else:
                bar_colors.append("#95a5a6")

        st.markdown("### 📊 Top 5 Predicted Diseases")
        fig = px.bar(
            x=top_diseases,
            y=top_probs,
            text=[f"{p:.1f}%" for p in top_probs],
            labels={"x": "Disease", "y": "Confidence (%)"},
            title="Prediction Confidence"
        )
        fig.update_traces(textposition="outside", marker_color=bar_colors)
        fig.update_layout(yaxis_range=[0, 100], showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        main_disease = top_diseases[0]
        main_conf = top_probs[0] / 100.0

        st.markdown(f"### 🩺 Most Likely Diagnosis: **{main_disease}**")
        st.write(f"**Confidence:** {main_conf:.2%}")

        if main_conf < 0.30:
            st.warning("⚠️ Low confidence: treat this only as a tentative suggestion.")
        elif main_conf < 0.70:
            st.info("🟡 Moderate confidence: likely match, but a doctor visit is recommended.")
        else:
            st.success("✅ High confidence: strong symptom match (still confirm with a doctor).")

        # Disease description
        if disease_desc_df is not None:
            row = disease_desc_df[disease_desc_df["Disease"].str.lower() == main_disease.lower()]
            if not row.empty:
                st.markdown("#### 🧾 Disease Description")
                st.write(row.iloc[0]["Description"])

        # Precautions
        if precaution_df is not None:
            prow = precaution_df[precaution_df["Disease"].str.lower() == main_disease.lower()]
            if not prow.empty:
                st.markdown("#### 🛡️ Recommended Precautions")
                pr = prow.iloc[0]
                precos = [pr.get(c, "") for c in ["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]]
                precos = [p for p in precos if isinstance(p, str) and p.strip()]
                if precos:
                    for i, p in enumerate(precos, 1):
                        st.write(f"**{i}.** {p}")
                else:
                    st.write("No precautions listed.")

        # Triage recommendation
        triage_info = get_triage_for_disease(main_disease)
        if triage_info:
            triage_color, urgency, specialist, advice = triage_info
            st.markdown("#### 🧭 Triage Recommendation")
            st.info(
                f"{triage_color}\n\n"
                f"**Urgency:** {urgency}\n\n"
                f"**Specialist:** {specialist}\n\n"
                f"**Advice:** {advice}"
            )
        else:
            st.caption("No triage metadata found for this disease. You can add it in triage_knowledge.csv.")


# -------------------------------------------------
# TAB 2 — Symptoms Info
# -------------------------------------------------
with tab_symptoms:
    st.subheader("🧾 Symptom Information")

    all_symptoms = sorted(list(X.columns))
    selected_symptom = st.selectbox("Select a symptom:", all_symptoms)

    st.markdown(f"### Symptom: `{selected_symptom}`")

    if severity_df is not None:
        row = severity_df[severity_df["Symptom"].str.lower() == selected_symptom.lower()]
        if not row.empty:
            sev = int(row.iloc[0]["Severity"])
            st.write(f"**Severity Score:** {sev} (higher = more severe)")
            st.progress(min(sev / 7.0, 1.0))
        else:
            st.write("No severity score found for this symptom.")
    else:
        st.write("Severity file (symptom_severity.csv) not loaded.")

    st.caption("You can enrich this tab later with a symptom_description.csv if you create one.")


# -------------------------------------------------
# TAB 3 — Disease Info
# -------------------------------------------------
with tab_diseases:
    st.subheader("📚 Disease Information")

    disease_list = sorted(list(label_encoder.classes_))
    sel_disease = st.selectbox("Select a disease:", disease_list, index=0)

    st.markdown(f"### 🩺 {sel_disease}")

    # Description
    if disease_desc_df is not None:
        row = disease_desc_df[disease_desc_df["Disease"].str.lower() == sel_disease.lower()]
        if not row.empty:
            st.markdown("#### 🧾 Description")
            st.write(row.iloc[0]["Description"])
        else:
            st.write("No description found for this disease.")
    else:
        st.write("disease_description.csv not loaded.")

    # Triage
    triage_info = get_triage_for_disease(sel_disease)
    if triage_info:
        triage_color, urgency, specialist, advice = triage_info
        st.markdown("#### 🧭 Triage")
        st.info(
            f"{triage_color}\n\n"
            f"**Urgency:** {urgency}\n\n"
            f"**Specialist:** {specialist}\n\n"
            f"**Advice:** {advice}"
        )

    # Precautions
    if precaution_df is not None:
        prow = precaution_df[precaution_df["Disease"].str.lower() == sel_disease.lower()]
        if not prow.empty:
            st.markdown("#### 🛡️ Precautions")
            pr = prow.iloc[0]
            precos = [pr.get(c, "") for c in ["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]]
            precos = [p for p in precos if isinstance(p, str) and p.strip()]
            if precos:
                for i, p in enumerate(precos, 1):
                    st.write(f"**{i}.** {p}")
            else:
                st.write("No precautions listed.")
    else:
        st.caption("symptom_precaution.csv not loaded.")


# -------------------------------------------------
# TAB 4 — Symptom Severity Map
# -------------------------------------------------
with tab_severity:
    st.subheader("📊 Symptom Severity Map")

    if severity_df is not None:
        st.write("Each symptom has a severity score (1–7).")
        st.dataframe(severity_df.sort_values("Severity", ascending=False), use_container_width=True)

        fig2 = px.histogram(
            severity_df,
            x="Severity",
            nbins=7,
            title="Distribution of Symptom Severity Scores",
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.write("symptom_severity.csv not found or could not be loaded.")


# -------------------------------------------------
# TAB 5 — Explainability
# -------------------------------------------------
with tab_explain:
    st.subheader("🧠 Model Explainability (SHAP)")

    st.write(
        "This shows which symptoms generally contribute most to predictions. "
        "We use a subset of training data for speed."
    )

    if st.button("Compute Global SHAP Summary (may take ~10–30 seconds)"):
        with st.spinner("Calculating SHAP values..."):
            try:
                sample_size = min(400, len(X_train))
                X_shap = X_train.sample(n=sample_size, random_state=42)

                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_shap)

                # SHAP summary plot
                plt.figure(figsize=(10, 6))
                shap.summary_plot(shap_values, X_shap, show=False)
                st.pyplot(plt.gcf())
                plt.clf()
            except Exception as e:
                st.error(f"SHAP could not be computed: {e}")

    st.caption("Note: This is for educational purposes only. Always consult a doctor for medical decisions.")
