# 🫀 Heart Disease Prediction Dashboard

A full end-to-end machine learning project built for CV/portfolio purposes.
Predicts heart disease risk using 8 ML models with an interactive Streamlit dashboard.

## 📁 Project Structure

```
heart_disease_dashboard/
│
├── app.py                  ← Main Streamlit dashboard (run this)
├── heart.csv               ← Dataset (fedesoriano — Kaggle)
├── requirements.txt        ← Python dependencies
│
└── modules/
    ├── __init__.py
    ├── preprocessor.py     ← Data loading, cleaning, encoding, scaling
    └── trainer.py          ← Model definitions, training, evaluation, prediction
```

## 🚀 How to Run

### Option 1 — Local
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Option 2 — Google Colab
```python
!pip install -r requirements.txt
!streamlit run app.py &
# Then use localtunnel or ngrok to expose the port
```

### Option 3 — Deploy Free on Streamlit Cloud
1. Push this folder to a GitHub repository
2. Go to https://share.streamlit.io
3. Connect your repo → set `app.py` as the entry point
4. Click Deploy — get a public URL for your CV!

## 📊 Dashboard Pages

| Page | Content |
|---|---|
| 📊 Overview | Dataset stats, KPI cards, feature descriptions |
| 🔍 EDA | Interactive charts — distributions, categoricals, correlations |
| 🤖 Model Comparison | Leaderboard, ROC curves, confusion matrices, SHAP |
| 🎯 Prediction | Enter patient data → get real-time risk prediction |

## 🤖 Models Trained

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest ⭐ (used for feature importance + SHAP)
- Support Vector Machine ⭐ (best ROC-AUC: 0.942)
- Gradient Boosting
- XGBoost
- Neural Network (MLP)

## 📦 Dataset

**Source:** [fedesoriano — Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)

- 918 rows × 12 columns
- Combined from 5 hospital datasets
- Target: `HeartDisease` (0 = No, 1 = Yes)

## 🛠️ Tech Stack

`Python` · `Streamlit` · `scikit-learn` · `XGBoost` · `SHAP` · `pandas` · `matplotlib` · `seaborn`

---

*Built as a Data Science portfolio project — 2025*
