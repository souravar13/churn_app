import joblib
import pandas as pd
import matplotlib.pyplot as plt


def main():
    model = joblib.load('dataset/models/logistic_regression_model.joblib')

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
    plt.show()

    print(f'Prediction: {labels[prediction]}')
    print(f'Churn probability: {probability:.4f}')


if __name__ == '__main__':
    main()
