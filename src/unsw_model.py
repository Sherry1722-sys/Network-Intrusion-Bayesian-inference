"""UNSW-NB15 binary intrusion classifier.

Downloads the documented train/test CSV partitions, verifies their SHA-256
checksums, validates their row counts, then trains/evaluates a held-out model.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TRAIN_URL = "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv"
TEST_URL = "https://huggingface.co/datasets/Mouwiya/UNSW-NB15-small/resolve/main/UNSW_NB15_testing-set.csv"
TRAIN_SHA256 = "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"
TEST_SHA256 = "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"
EXPECTED_TRAIN_ROWS = 175341
EXPECTED_TEST_ROWS = 82332


def _download_verified(url: str, expected_sha: str, filename: str) -> pd.DataFrame:
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    if digest != expected_sha:
        raise ValueError(
            f"Dataset integrity check failed for {filename}. "
            f"Expected SHA-256 {expected_sha}, received {digest}."
        )
    return pd.read_csv(io.BytesIO(response.content), low_memory=False)


@st.cache_data(show_spinner=False)
def load_dataset_partitions():
    train = _download_verified(TRAIN_URL, TRAIN_SHA256, "training partition")
    test = _download_verified(TEST_URL, TEST_SHA256, "testing partition")
    if len(train) != EXPECTED_TRAIN_ROWS or len(test) != EXPECTED_TEST_ROWS:
        raise ValueError(
            "Dataset partition row counts do not match the documented split. "
            f"Received train={len(train):,}, test={len(test):,}; expected "
            f"train={EXPECTED_TRAIN_ROWS:,}, test={EXPECTED_TEST_ROWS:,}. "
            "Training stopped to prevent accidental split reversal."
        )
    for name, frame in (("training", train), ("testing", test)):
        if "label" not in frame.columns:
            raise ValueError(f"The {name} CSV has no 'label' target column.")
        if frame["label"].isna().any():
            raise ValueError(f"The {name} CSV contains missing target labels.")
    return train, test


@st.cache_resource(show_spinner=False)
def train_and_evaluate():
    train, test = load_dataset_partitions()
    excluded = {"label", "attack_cat", "id"}
    feature_columns = [c for c in train.columns if c not in excluded and c in test.columns]
    if not feature_columns:
        raise ValueError("No shared feature columns were found.")

    X_train = train[feature_columns].copy()
    X_test = test[feature_columns].copy()
    y_train = pd.to_numeric(train["label"], errors="raise").astype(int)
    y_test = pd.to_numeric(test["label"], errors="raise").astype(int)

    categorical = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in feature_columns if c not in categorical]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", cat_pipe, categorical))

    preprocessing = ColumnTransformer(transformers=transformers, remainder="drop")
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", ExtraTreesClassifier(
            n_estimators=160,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(y_test, probabilities),
    }
    report = pd.DataFrame(classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )).transpose()
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    metadata = {
        "train_rows": len(train),
        "test_rows": len(test),
        "feature_count": len(feature_columns),
        "categorical_count": len(categorical),
        "numeric_count": len(numeric),
        "train_class_balance": y_train.value_counts().sort_index().to_dict(),
        "test_class_balance": y_test.value_counts().sort_index().to_dict(),
        "feature_columns": feature_columns,
    }
    return model, metrics, report, matrix, metadata
