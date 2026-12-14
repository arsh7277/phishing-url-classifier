# Phishing & Malicious URL Classifier — Training & EDA Notebook

This notebook walks through the end-to-end machine learning workflow used to train, evaluate, tune, and serialize the URL classification model (`malicious_url_classifier.pkl`).

---

## Notebook Workflow Overview

1. **Data Ingestion & Cleaning**
   * Loaded `malicious_phish.csv` (**651,191** raw rows across `benign`, `defacement`, `phishing`, and `malware`).
   * Verified zero null values and dropped **10,066** exact duplicates, leaving **641,125** clean records.
   * Standardized class names (`type`) via whitespace stripping and lowercasing.
2. **URL Normalization & Lexical Feature Engineering**
   * Stripped `http://` and `https://` schemes and ensured a trailing `/` path separator (`normalize_url`).
   * Extracted 14 structural, character-level, and security-indicator features (`extract_features`) without making external network requests:
     * Length metrics: `url_length`, `hostname_length`, `path_length`, `query_length`
     * Character & domain counts: `num_dots`, `num_hyphens`, `num_digits`, `num_special_chars`, `num_subdomains`
     * Security & phishing indicators: `has_https`, `has_ip`, `num_suspicious_words`, `has_at_symbol`, `has_double_slash`
3. **Train / Test Splitting**
   * Encoded string target labels with `LabelEncoder`.
   * Applied an 80/20 stratified split (`random_state=42`), producing **512,900** training rows and **128,225** test rows.
4. **Model Benchmarking**
   * Trained three scikit-learn `Pipeline` classifiers with median imputation (`SimpleImputer`):
     * **Logistic Regression** (with `StandardScaler`): `73.12%` accuracy (`0.673` weighted F1)
     * **Decision Tree Classifier**: `84.85%` accuracy (`0.843` weighted F1)
     * **Random Forest Classifier** (`n_estimators=200, max_depth=15`): `84.97%` accuracy (`0.839` weighted F1)
5. **Hyperparameter Optimization**
   * Ran `RandomizedSearchCV` (`n_iter=20`, `cv=3`) across `max_depth`, `max_features`, `min_samples_split`, `min_samples_leaf`, and `criterion`, boosting test accuracy to **92.53%** (`0.92` weighted F1).
6. **Artifact Serialization**
   * Bundled the fitted scikit-learn pipeline, `LabelEncoder`, and ordered `feature_columns` list into a single `joblib` dictionary (`malicious_url_classifier.pkl`) for FastAPI and Gradio inference.

---

## Complete Training Code

```python
import re
import ipaddress
from urllib.parse import urlparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# 1. Load & Clean Dataset
df = pd.read_csv("/mnt/d/malicious_phish.csv")
df = df.drop_duplicates()
df["type"] = df["type"].str.strip().str.lower()

# 2. URL Normalization & Feature Extraction
def normalize_url(url):
    url = str(url).strip()
    url = re.sub(r"^https?://", "", url)
    if "/" not in url:
        url += "/"
    return url

def extract_features(url):
    url = str(url).strip()
    if not url or url.lower() == "nan":
        url = ""

    try:
        parsed = urlparse(url if "://" in url else "//" + url)
        hostname = parsed.hostname or ""
        path = parsed.path or ""
        query = parsed.query or ""
        scheme = parsed.scheme or ""
    except (ValueError, TypeError):
        hostname = path = query = scheme = ""

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    suspicious_words = [
        "login", "verify", "account", "secure", "update",
        "password", "bank", "confirm", "signin", "download"
    ]

    return {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_special_chars": len(re.findall(r"[^a-zA-Z0-9]", url)),
        "num_subdomains": max(len(hostname.split(".")) - 2, 0),
        "has_https": int(scheme.lower() == "https"),
        "has_ip": has_ip,
        "num_suspicious_words": sum(w in url.lower() for w in suspicious_words),
        "has_at_symbol": int("@" in url),
        "has_double_slash": int("//" in url[7:] if url.startswith("http") else "//" in url),
        "query_length": len(query),
    }

df["url_clean"] = df["url"].apply(normalize_url)
X = pd.DataFrame(df["url_clean"].apply(extract_features).tolist())
y = df["type"]

# 3. Encode Labels & Stratified Split
le = LabelEncoder()
y_encoded = le.fit_transform(y)

x_train, x_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# 4. Baseline Model Comparison
models = {
    "logistic regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("Scaler", StandardScaler()),
        ("model", LogisticRegression()),
    ]),
    "decision tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(random_state=42)),
    ]),
    "random forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            random_state=42,
        )),
    ]),
}

results = {}
for name, model in models.items():
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    results[name] = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "f1-score": f1_score(y_test, predictions, average="weighted", zero_division=0),
    }

print(pd.DataFrame(results).T)

# 5. Hyperparameter Tuning
best_model = models["decision tree"]
param_grid = {
    "model__max_depth": [10, 15, 20, None],
    "model__max_features": ["sqrt", "log2", 0.5],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__criterion": ["gini", "entropy"],
}

random_search = RandomizedSearchCV(
    best_model,
    param_distributions=param_grid,
    n_iter=20,
    cv=3,
    random_state=42,
)
random_search.fit(x_train, y_train)
tuned_model = random_search.best_estimator_

print("Best Params:", random_search.best_params_)
print("Test Accuracy:", accuracy_score(y_test, tuned_model.predict(x_test)))
print(classification_report(y_test, tuned_model.predict(x_test), target_names=le.classes_))

# 6. Export Production Model Artifact
final_model = models["random forest"]
artifact = {
    "model": final_model,
    "label_encoder": le,
    "feature_columns": X.columns.tolist(),
}
joblib.dump(artifact, "malicious_url_classifier.pkl")