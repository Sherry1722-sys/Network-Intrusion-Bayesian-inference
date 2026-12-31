"""Optional dataset-backed Naive Bayes experiment for uploaded CSV files."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.preprocessing import FunctionTransformer

def train_dataset_model(frame, target_column, test_size=0.25, random_state=42, max_rows=100000):
    """Train/evaluate a Naive Bayes baseline on a user-provided labeled CSV."""
    if target_column not in frame.columns:
        raise ValueError("Selected target column was not found.")
    data = frame.copy()
    data = data.dropna(subset=[target_column])
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=random_state)
    y = data[target_column].astype(str)
    X = data.drop(columns=[target_column])
    # Remove constant and empty columns; identifiers can cause leakage and are best excluded by user.
    X = X.loc[:, X.nunique(dropna=False) > 1]
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after removing constant columns.")
    if y.nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", MinMaxScaler()),
        ])
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipe, categorical))
    prep = ColumnTransformer(transformers=transformers, remainder="drop")
    model = Pipeline([("preprocessing", prep), ("classifier", MultinomialNB())])
    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision_weighted": precision_score(y_test, pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
        "classes": sorted(y.unique().tolist()),
        "rows_used": len(data),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "features_used": X.shape[1],
        "target": target_column,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=sorted(y.unique().tolist())).tolist(),
        "classification_report": classification_report(y_test, pred, zero_division=0, output_dict=True),
    }
    return model, metrics
