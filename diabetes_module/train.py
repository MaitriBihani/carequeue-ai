import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Set project directory

BASE_DIR = Path(__file__).resolve().parent

# 2. Load dataset

df = pd.read_csv(BASE_DIR / "diabetes_synthetic.csv")

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)

# 3. Separate input features and target

X = df.drop(columns=[
    "patient_id",
    "medicine",
    "diabetes_type"
])

y = df["diabetes_type"]

print("\nInput features:", X.shape[1])
print("\nTarget distribution:")
print(y.value_counts())

# 4. Identify numerical and categorical columns

numeric_cols = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_cols = X.select_dtypes(
    exclude="number"
).columns.tolist()

# 5. Numerical preprocessing

numeric_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            add_indicator=True
        )
    ),
    (
        "scaler",
        StandardScaler()
    )
])

# 6. Categorical preprocessing

categorical_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])

# 7. Combine preprocessing

preprocessor = ColumnTransformer([
    (
        "num",
        numeric_transformer,
        numeric_cols
    ),
    (
        "cat",
        categorical_transformer,
        categorical_cols
    )
])

# 8. Split dataset into 80% training and 20% testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 9. Define machine learning algorithms

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}

# 10. Create storage for results

trained_models = {}
results = []
confusion_matrices = {}

# 11. Train and evaluate all three models

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)
    print("=" * 50)

    # Create pipeline

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", model)
    ])

    # Train model

    pipeline.fit(X_train, y_train)

    # Make predictions

    y_pred = pipeline.predict(X_test)
    train_pred = pipeline.predict(X_train)

    # Calculate evaluation metrics

    train_accuracy = accuracy_score(
        y_train, train_pred
    )

    test_accuracy = accuracy_score(
        y_test, y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    # Store trained model

    trained_models[name] = pipeline

    # Store evaluation results

    results.append({
        "Algorithm": name,
        "Training Accuracy": train_accuracy,
        "Testing Accuracy": test_accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Macro F1": macro_f1
    })

    # Store confusion matrix

    confusion_matrices[name] = confusion_matrix(
        y_test,
        y_pred,
        labels=pipeline.classes_
    )

    # Display evaluation results

    print("Training Accuracy:", round(train_accuracy, 4))
    print("Testing Accuracy:", round(test_accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

# 12. Compare all three models

results_df = pd.DataFrame(results)

print("\n" + "=" * 50)
print("FINAL MODEL COMPARISON")
print("=" * 50)

print(results_df.to_string(index=False))

# 13. Background data for Logistic Regression SHAP

background = X_train.sample(
    n=min(100, len(X_train)),
    random_state=42
)

# 14. Bundle models and supporting information

bundle = {
    "models": trained_models,
    "results": results_df,
    "feature_columns": X.columns.tolist(),
    "background": background,
    "confusion_matrices": confusion_matrices
}

# 15. Save trained models

joblib.dump(
    bundle,
    BASE_DIR / "diabetes_models.pkl"
)

print("\nAll three models trained successfully!")

print("Models saved at:")

print(BASE_DIR / "diabetes_models.pkl")