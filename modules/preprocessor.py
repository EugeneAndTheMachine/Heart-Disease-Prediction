"""
modules/preprocessor.py
Handles all data loading, cleaning, and preprocessing.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path: str = "heart.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    for col in ["Cholesterol", "RestingBP"]:
        median_val = data[data[col] != 0][col].median()
        data[col] = data[col].replace(0, median_val)
    return data


def encode_and_split(data: pd.DataFrame):
    cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
    encoded = pd.get_dummies(data, columns=cat_cols, drop_first=True)

    X = encoded.drop("HeartDisease", axis=1)
    y = encoded["HeartDisease"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X, y, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler
