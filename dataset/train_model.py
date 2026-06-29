from pathlib import Path

try:
    from preprocessing import load_dataset, train_and_evaluate
except ImportError:
    from dataset.preprocessing import load_dataset, train_and_evaluate


def main():
    print("Loading churn dataset...")
    df = load_dataset()
    print(f"Loaded {len(df)} rows with columns: {list(df.columns)}")

    print("Training logistic regression model...")
    result = train_and_evaluate(df)

    print(f"Target column used: {result['target_column']}")
    print(f"Model saved to: {result['model_path']}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print("Classification report:")
    print(result["classification_report"])


if __name__ == "__main__":
    main()