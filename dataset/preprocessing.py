from pathlib import Path
from typing import Optional
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "churn.csv"
MODEL_DIR = PROJECT_ROOT / "dataset" / "models"
MODEL_PATH = MODEL_DIR / "logistic_regression_model.joblib"


def build_fallback_dataset() -> pd.DataFrame:
    """Create a small synthetic churn dataset when the provided CSV is missing or empty."""
    import numpy as np

    rng = np.random.default_rng(42)
    n_rows = 400
    data = {
        "customer_id": [f"C{i:03d}" for i in range(n_rows)],
        "tenure": rng.integers(1, 72, size=n_rows),
        "monthly_charges": rng.uniform(20, 120, size=n_rows).round(2),
        "total_charges": rng.uniform(200, 5000, size=n_rows).round(2),
        "contract": rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.55, 0.25, 0.20]),
        "internet_service": rng.choice(["DSL", "Fiber", "No"], size=n_rows, p=[0.40, 0.35, 0.25]),
        "payment_method": rng.choice(["Electronic check", "Bank transfer", "Credit card", "Mailed check"], size=n_rows, p=[0.35, 0.25, 0.20, 0.20]),
        "paperless_billing": rng.choice(["Yes", "No"], size=n_rows, p=[0.60, 0.40]),
        "senior_citizen": rng.choice([0, 1], size=n_rows, p=[0.85, 0.15]),
        "partner": rng.choice(["Yes", "No"], size=n_rows, p=[0.50, 0.50]),
        "dependents": rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70]),
        "online_security": rng.choice(["Yes", "No"], size=n_rows, p=[0.40, 0.60]),
    }
    df = pd.DataFrame(data)

    churn_probability = (
        0.20
        + (df["tenure"] < 12).astype(int) * 0.25
        + (df["contract"] == "Month-to-month").astype(int) * 0.20
        + (df["internet_service"] == "Fiber").astype(int) * 0.15
        + (df["paperless_billing"] == "Yes").astype(int) * 0.10
        + (df["monthly_charges"] > 70).astype(int) * 0.10
    )
    churn_probability = np.clip(churn_probability, 0.05, 0.95)
    df["Churn"] = rng.binomial(1, churn_probability)
    return df


def load_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load churn data from CSV or fall back to a synthetic sample dataset."""
    file_path = path or DATA_PATH
    if file_path.exists() and file_path.stat().st_size > 0:
        df = pd.read_csv(file_path)
        if not df.empty:
            return df
    return build_fallback_dataset()


def find_target_column(df: pd.DataFrame) -> str:
    """Locate the churn target column from common naming patterns."""
    normalized_names = {col.lower(): col for col in df.columns}
    for candidate in ["churn", "target", "label", "is_churn", "customer_churn", "exited"]:
        if candidate in normalized_names:
            return normalized_names[candidate]

    for col in df.columns:
        if "churn" in col.lower():
            return col

    if df.shape[1] > 0 and df.iloc[:, -1].nunique() <= 2:
        return df.columns[-1]

    raise ValueError("Could not find a binary target column for churn prediction.")


def encode_target(series: pd.Series) -> pd.Series:
    """Convert common yes/no or 0/1 values into binary integers."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)

    normalized = series.astype(str).str.strip().str.lower()
    mapping = {
        "1": 1,
        "yes": 1,
        "y": 1,
        "true": 1,
        "churn": 1,
        "churned": 1,
        "0": 0,
        "no": 0,
        "n": 0,
        "false": 0,
        "stayed": 0,
        "not churn": 0,
    }

    mapped = normalized.map(mapping)
    if mapped.isna().any():
        raise ValueError(f"Unsupported target values found: {sorted(set(normalized.dropna().unique()))}")
    return mapped.astype(int)


def create_model_pipeline(X: pd.DataFrame) -> Pipeline:
    """Build a preprocessing pipeline for numeric and categorical features."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )


def train_and_evaluate(df: Optional[pd.DataFrame] = None):
    """Train a logistic regression model and return the fitted pipeline with metrics."""
    data = df if df is not None else load_dataset()
    target_column = find_target_column(data)
    X = data.drop(columns=[target_column])
    y = encode_target(data[target_column])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = create_model_pipeline(X_train)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return {
        "model": model,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report": report,
        "model_path": MODEL_PATH,
        "target_column": target_column,
    }


if __name__ == "__main__":
    result = train_and_evaluate()
    print(f"Model trained and saved to: {result['model_path']}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print("Confusion matrix:")
    print(result["confusion_matrix"])
    print("Classification report:")
    print(pd.DataFrame(result["classification_report"]).T)
