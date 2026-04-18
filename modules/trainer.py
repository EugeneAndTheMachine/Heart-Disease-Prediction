"""
modules/trainer.py
Defines, trains, and evaluates all ML models.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_score, recall_score, f1_score,
)
from xgboost import XGBClassifier

TREE_MODELS = {"Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost"}


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN":                 KNeighborsClassifier(),
        "Decision Tree":       DecisionTreeClassifier(random_state=42),
        "Random Forest":       RandomForestClassifier(random_state=42),
        "SVM":                 SVC(probability=True, random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
        "XGBoost":             XGBClassifier(eval_metric="logloss", random_state=42),
        "Neural Network":      MLPClassifier(max_iter=1000, random_state=42),
    }


def train_all(models, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled):
    results = {}
    for name, model in models.items():
        if name in TREE_MODELS:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        results[name] = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "roc_auc":   roc_auc_score(y_test, y_prob),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "cm":        confusion_matrix(y_test, y_pred),
            "report":    classification_report(y_test, y_pred, output_dict=True),
            "fpr":       fpr,
            "tpr":       tpr,
            "y_pred":    y_pred,
            "y_prob":    y_prob,
        }
    return results


def get_summary_df(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        rows.append({
            "Model":     name,
            "Accuracy":  round(r["accuracy"],  4),
            "ROC-AUC":   round(r["roc_auc"],   4),
            "Precision": round(r["precision"],  4),
            "Recall":    round(r["recall"],     4),
            "F1-Score":  round(r["f1"],         4),
        })
    return pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)


def predict_patient(patient_dict: dict, models: dict, X_columns, scaler, model_name: str):
    import pandas as pd
    input_df = pd.DataFrame([patient_dict])
    input_encoded = pd.get_dummies(input_df)
    for col in X_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    input_encoded = input_encoded[X_columns]

    if model_name in TREE_MODELS:
        pred = models[model_name].predict(input_encoded)[0]
        prob = models[model_name].predict_proba(input_encoded)[0][1]
    else:
        scaled = scaler.transform(input_encoded)
        pred = models[model_name].predict(scaled)[0]
        prob = models[model_name].predict_proba(scaled)[0][1]

    return int(pred), float(prob)
