"""
app.py  —  Heart Disease Prediction Dashboard
Run with:  streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import streamlit as st
import shap

from modules.preprocessor import load_data, clean_data, encode_and_split
from modules.trainer import get_models, train_all, get_summary_df, predict_patient

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f1923 0%, #1a2d40 100%);
    border-right: 1px solid #1e3a5f;
}
section[data-testid="stSidebar"] * { color: #c8dff0 !important; }
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] .stSelectbox label { color: #7fb3d3 !important; font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; }

/* Main background */
.main { background: #f0f4f8; }

/* Metric cards */
.metric-card {
    background: white;
    border-radius: 14px;
    padding: 22px 18px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    border-top: 4px solid #1e6fa5;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-card .value { font-size: 2rem; font-weight: 700; color: #1e3a5f; font-family: 'DM Serif Display', serif; }
.metric-card .label { font-size: 0.75rem; color: #7a8fa0; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 4px; }

/* Section headers */
.section-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    color: #1e3a5f;
    border-bottom: 3px solid #1e6fa5;
    padding-bottom: 8px;
    margin: 28px 0 18px 0;
}

/* Prediction result cards */
.pred-positive {
    background: linear-gradient(135deg, #ff6b6b, #ee5a24);
    border-radius: 16px; padding: 28px; text-align: center; color: white;
    box-shadow: 0 8px 24px rgba(238,90,36,0.35);
}
.pred-negative {
    background: linear-gradient(135deg, #26de81, #20bf6b);
    border-radius: 16px; padding: 28px; text-align: center; color: white;
    box-shadow: 0 8px 24px rgba(32,191,107,0.35);
}
.pred-title { font-family: 'DM Serif Display', serif; font-size: 1.5rem; margin-bottom: 6px; }
.pred-prob  { font-size: 2.8rem; font-weight: 700; }
.pred-label { font-size: 0.85rem; opacity: 0.9; margin-top: 4px; }

/* Table styling */
.dataframe { font-size: 0.85rem !important; }

/* Pill badges */
.badge { display:inline-block; padding: 3px 12px; border-radius: 999px; font-size: 0.72rem;
         font-weight: 600; letter-spacing: 0.05em; }
.badge-blue   { background:#dbeafe; color:#1e40af; }
.badge-green  { background:#d1fae5; color:#065f46; }
.badge-red    { background:#fee2e2; color:#991b1b; }
</style>
""", unsafe_allow_html=True)


# ── Data & Model Loading (cached) ─────────────────────────────────────────────
@st.cache_data
def load_pipeline():
    df   = load_data("heart.csv")
    data = clean_data(df)
    X, y, X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler = encode_and_split(data)
    return df, data, X, y, X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler


@st.cache_resource
def load_models(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc):
    models  = get_models()
    results = train_all(models, X_train, X_test, y_train, y_test, X_train_sc, X_test_sc)
    summary = get_summary_df(results)
    return models, results, summary


df, data, X, y, X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler = load_pipeline()
models, results, summary = load_models(X_train, X_test, y_train, y_test, X_train_sc, X_test_sc)
COLORS = [cm.Set1(i / 8) for i in range(8)]

# ── Sidebar Navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫀 Heart Disease\nPrediction Dashboard")
    st.markdown("---")
    page = st.radio("Navigate", [
        "📊 Overview",
        "🔍 EDA",
        "🤖 Model Comparison",
        "🎯 Prediction",
    ])
    st.markdown("---")
    st.markdown("**Dataset:** fedesoriano — Heart Failure Prediction")
    st.markdown("**Rows:** 918 &nbsp;|&nbsp; **Features:** 11")
    st.markdown("**Models:** 8 ML Algorithms")
    st.markdown("---")
    st.caption("Built for CV Portfolio · 2025")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)

    # KPI Row
    best_model = summary.iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        (c1, "918",  "Total Patients"),
        (c2, "11",   "Features"),
        (c3, "55.3%","Heart Disease Rate"),
        (c4, f"{best_model['Accuracy']:.1%}", "Best Accuracy"),
        (c5, f"{best_model['ROC-AUC']:.3f}",  "Best ROC-AUC"),
    ]
    for col, val, label in kpis:
        col.markdown(f"""
        <div class="metric-card">
            <div class="value">{val}</div>
            <div class="label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Raw data preview + target distribution side by side
    col_left, col_right = st.columns([1.6, 1])

    with col_left:
        st.markdown("#### 📋 Raw Data Sample")
        st.dataframe(df.head(10), use_container_width=True)

    with col_right:
        st.markdown("#### 🎯 Target Distribution")
        fig, ax = plt.subplots(figsize=(4.5, 4))
        counts = df["HeartDisease"].value_counts()
        wedges, texts, autotexts = ax.pie(
            counts, labels=["Heart Disease", "No Disease"],
            autopct="%1.1f%%", colors=["#e74c3c", "#2ecc71"],
            startangle=90, wedgeprops=dict(width=0.55),
        )
        for t in autotexts: t.set_fontsize(11); t.set_fontweight("bold")
        ax.set_title("HeartDisease Split", fontsize=12, fontweight="bold")
        fig.patch.set_facecolor("white")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # Feature summary table
    st.markdown("#### 📐 Feature Summary")
    feat_info = pd.DataFrame({
        "Feature":     ["Age","Sex","ChestPainType","RestingBP","Cholesterol",
                        "FastingBS","RestingECG","MaxHR","ExerciseAngina","Oldpeak","ST_Slope"],
        "Type":        ["Numeric","Categorical","Categorical","Numeric","Numeric",
                        "Binary","Categorical","Numeric","Categorical","Numeric","Categorical"],
        "Description": [
            "Age of the patient (years)",
            "Sex (M = Male, F = Female)",
            "Chest pain type: ATA, NAP, ASY, TA",
            "Resting blood pressure (mm Hg)",
            "Serum cholesterol (mm/dl)",
            "Fasting blood sugar > 120 mg/dl (1 = True)",
            "Resting ECG results: Normal, ST, LVH",
            "Maximum heart rate achieved",
            "Exercise-induced angina (Y/N)",
            "ST depression induced by exercise",
            "Slope of peak exercise ST segment: Up, Flat, Down",
        ]
    })
    st.dataframe(feat_info, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 EDA":
    st.markdown('<div class="section-header">🔍 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Distributions", "🗂️ Categorical", "📦 Box Plots", "🔥 Correlations"
    ])

    with tab1:
        st.markdown("#### Age Distribution by Heart Disease")
        fig, ax = plt.subplots(figsize=(10, 4))
        for val, color, label in [(0,"#2ecc71","No Disease"),(1,"#e74c3c","Heart Disease")]:
            subset = df[df["HeartDisease"] == val]["Age"]
            ax.hist(subset, bins=25, alpha=0.65, color=color, label=label, edgecolor="white")
        ax.set_xlabel("Age"); ax.set_ylabel("Count")
        ax.set_title("Age Distribution by Heart Disease Status", fontsize=13, fontweight="bold")
        ax.legend(); fig.patch.set_facecolor("white")
        st.pyplot(fig, use_container_width=True); plt.close()

        st.markdown("#### MaxHR vs Oldpeak Scatter")
        fig, ax = plt.subplots(figsize=(10, 4))
        for val, color, label in [(0,"#2ecc71","No Disease"),(1,"#e74c3c","Heart Disease")]:
            sub = df[df["HeartDisease"] == val]
            ax.scatter(sub["MaxHR"], sub["Oldpeak"], c=color, label=label, alpha=0.55, s=30)
        ax.set_xlabel("Max Heart Rate"); ax.set_ylabel("Oldpeak (ST Depression)")
        ax.set_title("MaxHR vs Oldpeak", fontsize=13, fontweight="bold")
        ax.legend(); fig.patch.set_facecolor("white")
        st.pyplot(fig, use_container_width=True); plt.close()

    with tab2:
        cat_cols_raw = ["Sex","ChestPainType","RestingECG","ExerciseAngina","ST_Slope"]
        selected_cat = st.selectbox("Select Categorical Feature", cat_cols_raw)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        # Count
        order = df[selected_cat].value_counts().index
        sns.countplot(data=df, x=selected_cat, hue="HeartDisease", order=order,
                      palette=["#2ecc71","#e74c3c"], ax=axes[0])
        axes[0].set_title(f"Count by {selected_cat}", fontweight="bold")
        axes[0].legend(["No Disease","Heart Disease"])
        # Rate
        rate = df.groupby(selected_cat)["HeartDisease"].mean().sort_values(ascending=False)
        axes[1].bar(rate.index, rate.values, color="#1e6fa5", edgecolor="white", width=0.5)
        axes[1].set_title(f"Heart Disease Rate by {selected_cat}", fontweight="bold")
        axes[1].set_ylabel("Rate"); axes[1].set_ylim(0, 1)
        for i, v in enumerate(rate.values):
            axes[1].text(i, v + 0.02, f"{v:.1%}", ha="center", fontsize=10, fontweight="bold")
        fig.patch.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with tab3:
        num_cols = ["Age","RestingBP","Cholesterol","MaxHR","Oldpeak"]
        selected_num = st.selectbox("Select Numerical Feature", num_cols)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        # Boxplot
        no_dis = df[df["HeartDisease"] == 0][selected_num]
        has_dis = df[df["HeartDisease"] == 1][selected_num]
        axes[0].boxplot([no_dis, has_dis], labels=["No Disease","Heart Disease"],
                        patch_artist=True,
                        boxprops=dict(facecolor="#dbeafe"),
                        medianprops=dict(color="#1e6fa5", linewidth=2))
        axes[0].set_title(f"{selected_num} — Boxplot", fontweight="bold")
        # KDE
        axes[1].fill_between(sorted(no_dis),
                             [0]*len(no_dis), alpha=0.3, color="#2ecc71")
        axes[1].fill_between(sorted(has_dis),
                             [0]*len(has_dis), alpha=0.3, color="#e74c3c")
        no_dis.plot(kind="kde", ax=axes[1], color="#2ecc71", linewidth=2, label="No Disease")
        has_dis.plot(kind="kde", ax=axes[1], color="#e74c3c", linewidth=2, label="Heart Disease")
        axes[1].set_title(f"{selected_num} — Density", fontweight="bold")
        axes[1].legend()
        fig.patch.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with tab4:
        st.markdown("#### Correlation Heatmap (Encoded Features)")
        fig, ax = plt.subplots(figsize=(12, 8))
        corr = data.select_dtypes(include=[np.number]).corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
                    center=0, mask=mask, linewidths=0.4,
                    annot_kws={"size": 7}, ax=ax)
        ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
        fig.patch.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

        st.markdown("#### Top Feature Correlations with Heart Disease")
        num_data = data.copy()
        for col in ["Sex","ChestPainType","RestingECG","ExerciseAngina","ST_Slope"]:
            if col in num_data.columns:
                num_data[col] = pd.factorize(num_data[col])[0]
        target_corr = num_data.corr()["HeartDisease"].drop("HeartDisease").sort_values()
        fig, ax = plt.subplots(figsize=(10, 5))
        colors_bar = ["#e74c3c" if v > 0 else "#2ecc71" for v in target_corr]
        ax.barh(target_corr.index, target_corr.values, color=colors_bar, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title("Correlation with HeartDisease Target", fontsize=13, fontweight="bold")
        ax.set_xlabel("Correlation Coefficient")
        fig.patch.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Comparison":
    st.markdown('<div class="section-header">🤖 Model Training & Comparison</div>', unsafe_allow_html=True)

    # Summary leaderboard
    st.markdown("#### 🏆 Leaderboard")
    def highlight_best(s):
        is_max = s == s.max()
        return ["background-color: #d1fae5; font-weight:bold" if v else "" for v in is_max]

    styled = summary.style.apply(highlight_best, subset=["Accuracy","ROC-AUC","Precision","Recall","F1-Score"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Bar chart comparison
    tab_bar, tab_roc, tab_cm, tab_feat = st.tabs([
        "📊 Metric Bars", "📈 ROC Curves", "🔲 Confusion Matrix", "🌟 Feature Importance"
    ])

    with tab_bar:
        metric = st.selectbox("Select Metric", ["Accuracy","ROC-AUC","Precision","Recall","F1-Score"])
        col_map = {"Accuracy":"accuracy","ROC-AUC":"roc_auc",
                   "Precision":"precision","Recall":"recall","F1-Score":"f1"}
        vals = {n: results[n][col_map[metric]] for n in results}
        sorted_vals = dict(sorted(vals.items(), key=lambda x: x[1], reverse=True))

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(list(sorted_vals.keys()), list(sorted_vals.values()),
                       color=COLORS, edgecolor="white", height=0.55)
        for bar, val in zip(bars, sorted_vals.values()):
            ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va="center", fontsize=10, fontweight="bold")
        ax.set_xlim(min(sorted_vals.values()) - 0.05, 1.02)
        ax.set_title(f"Model Comparison — {metric}", fontsize=13, fontweight="bold")
        ax.set_xlabel(metric)
        fig.patch.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with tab_roc:
        fig, ax = plt.subplots(figsize=(10, 7))
        for (name, res), color in zip(results.items(), COLORS):
            ax.plot(res["fpr"], res["tpr"],
                    label=f"{name} (AUC = {res['roc_auc']:.3f})",
                    color=color, linewidth=2)
        ax.plot([0,1],[0,1],"k--", linewidth=1.5, label="Random Guess")
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=9)
        fig.patch.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with tab_cm:
        selected_model = st.selectbox("Select Model", list(results.keys()))
        cm_data = results[selected_model]["cm"]
        report = results[selected_model]["report"]

        col1, col2 = st.columns([1, 1.2])
        with col1:
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm_data, annot=True, fmt="d", cmap="Blues", ax=ax,
                        xticklabels=["No Disease","Heart Disease"],
                        yticklabels=["No Disease","Heart Disease"],
                        annot_kws={"size": 14, "fontweight": "bold"})
            ax.set_title(f"Confusion Matrix\n{selected_model}", fontweight="bold")
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            fig.patch.set_facecolor("white")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True); plt.close()

        with col2:
            st.markdown("##### Classification Report")
            rep_df = pd.DataFrame(report).T.round(3)
            st.dataframe(rep_df, use_container_width=True)

            tn, fp, fn, tp = cm_data.ravel()
            st.markdown(f"""
            ##### Key Metrics
            - ✅ **True Positives** (Correctly caught disease): **{tp}**
            - ✅ **True Negatives** (Correctly cleared): **{tn}**
            - ⚠️ **False Positives** (Wrongly flagged): **{fp}**
            - 🚨 **False Negatives** (Missed disease): **{fn}**
            """)

    with tab_feat:
        rf_model = models["Random Forest"]
        imp_df = pd.DataFrame({
            "Feature":    X.columns,
            "Importance": rf_model.feature_importances_
        }).sort_values("Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 7))
        bars = ax.barh(imp_df["Feature"], imp_df["Importance"],
                       color="#1e6fa5", edgecolor="white")
        for bar, val in zip(bars, imp_df["Importance"]):
            ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=9)
        ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        fig.patch.set_facecolor("white")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

        # SHAP
        st.markdown("#### 🔍 SHAP Summary (Why does the model decide?)")
        with st.spinner("Computing SHAP values..."):
            explainer   = shap.TreeExplainer(rf_model)
            shap_values = explainer.shap_values(X_test)
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(shap_values[:, :, 1], X_test,
                              feature_names=X.columns.tolist(),
                              show=False, plot_size=None)
            fig.patch.set_facecolor("white")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Prediction":
    st.markdown('<div class="section-header">🎯 Patient Risk Prediction</div>', unsafe_allow_html=True)
    st.markdown("Enter a patient's clinical data below. Select any trained model to get a heart disease prediction.")

    # Model selector at top
    selected_model = st.selectbox(
        "🤖 Choose Prediction Model",
        list(results.keys()),
        index=list(results.keys()).index("SVM"),
        help="SVM achieved the highest ROC-AUC (0.942) in this project"
    )
    model_auc = results[selected_model]["roc_auc"]
    model_acc = results[selected_model]["accuracy"]
    st.markdown(
        f'<span class="badge badge-blue">ROC-AUC: {model_auc:.3f}</span>&nbsp;'
        f'<span class="badge badge-green">Accuracy: {model_acc:.1%}</span>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 📝 Patient Information")

    # Input form
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**👤 Demographics**")
        age     = st.slider("Age", 20, 80, 55)
        sex     = st.radio("Sex", ["M", "F"], horizontal=True)
        fasting = st.radio("Fasting Blood Sugar > 120 mg/dl", [0, 1],
                           format_func=lambda x: "Yes" if x else "No", horizontal=True)

    with col2:
        st.markdown("**💊 Clinical Measurements**")
        resting_bp  = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 130)
        cholesterol = st.slider("Cholesterol (mm/dl)", 100, 600, 240)
        max_hr      = st.slider("Max Heart Rate Achieved", 60, 210, 140)
        oldpeak     = st.slider("Oldpeak (ST Depression)", 0.0, 7.0, 1.0, step=0.1)

    with col3:
        st.markdown("**🩺 Diagnostic Results**")
        chest_pain   = st.selectbox("Chest Pain Type", ["ATA","NAP","ASY","TA"],
                                    help="ATA=Atypical Angina, NAP=Non-Anginal, ASY=Asymptomatic, TA=Typical Angina")
        resting_ecg  = st.selectbox("Resting ECG", ["Normal","ST","LVH"])
        exercise_ang = st.radio("Exercise Induced Angina", ["N","Y"], horizontal=True)
        st_slope     = st.selectbox("ST Slope", ["Up","Flat","Down"])

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 Run Prediction", use_container_width=True, type="primary"):
        patient = {
            "Age": age, "RestingBP": resting_bp, "Cholesterol": cholesterol,
            "FastingBS": fasting, "MaxHR": max_hr, "Oldpeak": oldpeak,
            "Sex": sex, "ChestPainType": chest_pain, "RestingECG": resting_ecg,
            "ExerciseAngina": exercise_ang, "ST_Slope": st_slope,
        }

        pred, prob = predict_patient(patient, models, X.columns, scaler, selected_model)

        st.markdown("<br>", unsafe_allow_html=True)
        col_res, col_gauge = st.columns([1, 1])

        with col_res:
            if pred == 1:
                st.markdown(f"""
                <div class="pred-positive">
                    <div class="pred-title">❤️‍🩹 Heart Disease Detected</div>
                    <div class="pred-prob">{prob:.1%}</div>
                    <div class="pred-label">Probability of Heart Disease</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="pred-negative">
                    <div class="pred-title">✅ No Heart Disease Detected</div>
                    <div class="pred-prob">{prob:.1%}</div>
                    <div class="pred-label">Probability of Heart Disease</div>
                </div>""", unsafe_allow_html=True)

        with col_gauge:
            # Probability gauge bar
            fig, ax = plt.subplots(figsize=(5, 3))
            bar_color = "#e74c3c" if prob > 0.5 else "#2ecc71"
            ax.barh(["Risk"], [prob], color=bar_color, height=0.4)
            ax.barh(["Risk"], [1 - prob], left=[prob], color="#ecf0f1", height=0.4)
            ax.axvline(0.5, color="#7f8c8d", linestyle="--", linewidth=1.5)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probability")
            ax.set_title(f"Risk Score: {prob:.1%} using {selected_model}", fontweight="bold")
            ax.text(prob / 2, 0, f"{prob:.1%}", ha="center", va="center",
                    color="white", fontweight="bold", fontsize=13)
            fig.patch.set_facecolor("white")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True); plt.close()

        # Risk factor summary
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 🧾 Patient Summary")
        summary_data = {
            "Feature": ["Age","Sex","Chest Pain","RestingBP","Cholesterol",
                        "FastingBS","RestingECG","MaxHR","ExerciseAngina","Oldpeak","ST_Slope"],
            "Value":   [age, sex, chest_pain, resting_bp, cholesterol,
                        "Yes" if fasting else "No", resting_ecg, max_hr,
                        exercise_ang, oldpeak, st_slope],
            "Risk Signal": [
                "⚠️ Higher risk" if age > 55 else "✅ Normal",
                "⚠️ Higher risk" if sex == "M" else "✅ Lower risk",
                "🚨 High risk" if chest_pain == "ASY" else "✅ Lower risk",
                "⚠️ Elevated" if resting_bp > 130 else "✅ Normal",
                "⚠️ High" if cholesterol > 240 else "✅ Normal",
                "⚠️ Yes" if fasting else "✅ No",
                "⚠️ Abnormal" if resting_ecg != "Normal" else "✅ Normal",
                "⚠️ Low" if max_hr < 120 else "✅ Normal",
                "🚨 Yes" if exercise_ang == "Y" else "✅ No",
                "🚨 High" if oldpeak > 2 else "⚠️ Mild" if oldpeak > 0 else "✅ None",
                "🚨 High risk" if st_slope == "Flat" else "⚠️ Moderate" if st_slope == "Down" else "✅ Good",
            ]
        }
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

        st.info(
            "⚕️ **Medical Disclaimer:** This tool is for educational purposes only. "
            "Always consult a qualified medical professional for actual diagnosis and treatment."
        )
