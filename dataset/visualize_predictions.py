import os
from pathlib import Path

import joblib
import pandas as pd
import matplotlib

if os.environ.get("DISPLAY") is None and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "logistic_regression_model.joblib"
OUTPUT_PATH = PROJECT_DIR / "plots" / "churn_prediction.png"


def main():
    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame([{
        'customerID': 'C9999',
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 12,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'Yes',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 75.0,
        'TotalCharges': 900.0,
    }])

    prediction = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0][1])

    labels = ['No Churn', 'Churn']
    values = [1 - probability, probability]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=['#4CAF50', '#F44336'])
    plt.title('Churn Probability')
    plt.ylabel('Probability')
    plt.ylim(0, 1)
    plt.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if matplotlib.get_backend().lower() == "agg":
        plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
        print(f"Saved plot to: {OUTPUT_PATH}")
    else:
        plt.show()

    print(f'Prediction: {labels[prediction]}')
    print(f'Churn probability: {probability:.4f}')


if __name__ == '__main__':
    main()
