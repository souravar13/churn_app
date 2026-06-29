# Customer Churn Prediction

This project builds a machine learning model to predict whether a customer is likely to churn. It uses logistic regression, which is a simple and popular classification algorithm for binary outcomes such as "churn" or "not churn".

## What this project does

1. Reads customer data from a CSV file.
2. Prepares the data for machine learning.
3. Trains a logistic regression model.
4. Evaluates the model using accuracy and classification metrics.
5. Saves the trained model so it can be reused later.
6. Shows a sample prediction graph for one customer.

## Why logistic regression is used

Logistic regression is used because churn prediction is a binary classification problem:
- Output 1 means the customer is likely to churn.
- Output 0 means the customer is likely to stay.

It works well as a starting model because it is easy to understand, fast to train, and gives probability scores for predictions.

## Project files and what each one does

### 1. dataset/churn.csv
This is the main dataset file.
- It contains customer information such as tenure, monthly charges, contract type, payment method, and whether the customer churned.
- The dataset must include a target column such as Churn, Target, or Label.
- If this file is missing or empty, the project can still run by creating a fallback example dataset.

### 2. dataset/preprocessing.py
This is the main logic file for the project. It contains the full pipeline for loading data, preparing it, training the model, and evaluating it.

#### Functions inside this file

- build_fallback_dataset()
  - Creates a synthetic dataset when the real CSV is missing or empty.
  - This is useful for testing the project even without real data.

- load_dataset(path)
  - Reads the CSV file if it exists and has data.
  - If not, it uses the fallback dataset instead.

- find_target_column(df)
  - Searches for the column that contains the churn label.
  - It tries common names such as Churn, Target, Label, and similar variations.

- encode_target(series)
  - Converts the target values into binary values.
  - For example, Yes/No becomes 1/0.

- create_model_pipeline(X)
  - Builds the preprocessing pipeline.
  - Numeric columns are filled and scaled.
  - Categorical columns are filled and converted into numeric form using one-hot encoding.
  - The logistic regression model is added at the end of the pipeline.

- train_and_evaluate(df)
  - Splits the data into training and testing sets.
  - Trains the model.
  - Measures performance using accuracy, confusion matrix, and classification report.
  - Saves the trained model to the models folder.

### 3. dataset/train_model.py
This is the script used to start the training process.
- It loads the dataset.
- It calls the training function from preprocessing.py.
- It prints the training results to the terminal.

### 4. dataset/visualize_predictions.py
This script shows the prediction as a simple graph.
- It loads the trained model.
- It creates a sample customer record.
- It predicts whether that customer will churn.
- It displays a bar chart showing the probability of churn versus not churn.

### 5. dataset/models/logistic_regression_model.joblib
This file contains the trained model.
- It stores the complete preprocessing pipeline and the logistic regression classifier.
- The visualization script uses this file to make predictions.

### 6. dataset/requirements.txt
This file lists the Python packages needed to run the project.
- pandas is used to read and manage the dataset.
- scikit-learn is used for preprocessing and logistic regression.
- joblib is used to save and load the trained model.
- matplotlib is used to display the prediction chart.

## Step-by-step workflow

### Step 1: Load the data
The project reads the customer CSV file. The data contains rows of customers and columns of features.

### Step 2: Prepare the data
Machine learning models cannot directly use text values like Yes/No or Month-to-month. The preprocessing step converts these values into a format the model can understand.

### Step 3: Train the model
The logistic regression model learns patterns from the training data. It tries to find which features are associated with churn.

### Step 4: Evaluate the model
The model is tested on unseen data to check how well it performs. The output includes accuracy and a report showing precision and recall.

### Step 5: Save the trained model
The trained pipeline is saved so it can be reused later without retraining.

### Step 6: Make predictions
The saved model can predict whether a new customer is likely to churn.

## How to run the project

From the project root directory, run:

```bash
python3 dataset/train_model.py
```

This will train the model and save it to:

```bash
dataset/models/logistic_regression_model.joblib
```

To see a sample prediction chart, run:

```bash
python3 dataset/visualize_predictions.py
```

## What the output means

- Accuracy: shows how often the model was correct overall.
- Confusion matrix: shows how many predictions were correct and how many were wrong.
- Classification report: gives more detailed results for each class.
- Prediction probability: shows how confident the model is that a customer will churn.

## Notes

- The project can still run even if the CSV file is empty or missing.
- The local Python virtual environment is stored in `dataset/venv` and is excluded from version control.
- If you want to use your own real dataset, replace the current CSV with one that includes a churn label column.
- The project is a beginner-friendly introduction to classification and churn prediction.
