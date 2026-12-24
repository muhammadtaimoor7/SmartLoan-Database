"""
SmartLoan - ML training module
Creates a reproducible demonstration dataset and trains a scikit-learn pipeline.
This is an academic demo, not a real bank underwriting model.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

MODEL_PATH = Path(__file__).with_name("loan_model.joblib")
RANDOM_STATE = 42

def create_demo_dataset(n=2500, random_state=RANDOM_STATE):
    """Generate fictional records so the project runs without a downloaded dataset."""
    rng = np.random.default_rng(random_state)
    income = rng.integers(1500, 18000, n)
    co_income = rng.integers(0, 9000, n)
    loan_amount = rng.integers(30, 700, n)  # thousands
    loan_term = rng.choice([120, 180, 240, 300, 360], n)
    credit = rng.choice([0, 1], n, p=[0.22, 0.78])
    education = rng.choice(["Graduate", "Not Graduate"], n, p=[0.72, 0.28])
    self_employed = rng.choice(["Yes", "No"], n, p=[0.18, 0.82])
    dependents = rng.choice(["0", "1", "2", "3+"], n, p=[0.48, 0.20, 0.18, 0.14])
    area = rng.choice(["Urban", "Semiurban", "Rural"], n)

    # Fictional scoring relationship for educational demonstration.
    repayment_capacity = (income + 0.55 * co_income) / np.maximum(loan_amount, 1)
    score = (
        1.35 * credit
        + 0.55 * (repayment_capacity > 22)
        + 0.30 * (education == "Graduate")
        + 0.15 * (self_employed == "No")
        + 0.18 * (area == "Semiurban")
        - 0.20 * (dependents == "3+")
        - 0.25 * (loan_amount > 450)
        + rng.normal(0, 0.55, n)
    )
    approved = (score > 0.72).astype(int)

    return pd.DataFrame({
        "ApplicantIncome": income,
        "CoapplicantIncome": co_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit,
        "Education": education,
        "Self_Employed": self_employed,
        "Dependents": dependents,
        "Property_Area": area,
        "Loan_Status": approved
    })

def train_model():
    df = create_demo_dataset()
    X = df.drop(columns=["Loan_Status"])
    y = df["Loan_Status"]

    numeric = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
               "Loan_Amount_Term", "Credit_History"]
    categorical = ["Education", "Self_Employed", "Dependents", "Property_Area"]

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=180, max_depth=9, min_samples_leaf=3,
            random_state=RANDOM_STATE, class_weight="balanced"
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Demo test accuracy: {accuracy:.3f}")
    print(classification_report(y_test, predictions, zero_division=0))
    return model

def ensure_model():
    if not MODEL_PATH.exists():
        return train_model()
    return joblib.load(MODEL_PATH)

if __name__ == "__main__":
    train_model()
