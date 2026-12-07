import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load dataset

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "medication_dataset.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Dataset shape:", df.shape)

# 2. Data cleaning

df = df.drop_duplicates()
df = df.dropna(subset=["medicine"])

# Remove unnecessary spaces

for column in df.select_dtypes(exclude="number").columns:
    df[column] = df[column].str.strip()

# Standardize sex values

df["sex"] = df["sex"].replace({
    "Male": "M",
    "Female": "F"
})

# 3. Define input features and target

X = df.drop(columns=["patient_id", "medicine"])

y = df["medicine"]

print("\nNumber of input features:", X.shape[1])
print("Number of medication classes:", y.nunique())

# 4. Encode target labels

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nMedication classes:")

for index, medicine in enumerate(label_encoder.classes_):
    print(index, ":", medicine)

# 5. Identify numerical and categorical columns

numeric_cols = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_cols = X.select_dtypes(
    exclude="number"
).columns.tolist()

print("\nNumerical columns:")
print(numeric_cols)

print("\nCategorical columns:")
print(categorical_cols)

# 6. Numerical preprocessing

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Categorical preprocessing

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 8. Combine preprocessing

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# 9. Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 10. Handle class imbalance

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# 11. Define models

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )
}

# 12. Store results

trained_models = {}
results = []
confusion_matrices = {}

all_labels = np.arange(len(label_encoder.classes_))

# 13. Train and evaluate models

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("=" * 60)

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", model)
    ])

    # Apply sample weights for XGBoost

    if model_name == "XGBoost":

        pipeline.fit(
            X_train,
            y_train,
            classifier__sample_weight=sample_weights
        )

    else:

        pipeline.fit(X_train, y_train)

    # Predictions

    train_predictions = pipeline.predict(X_train)

    test_predictions = pipeline.predict(X_test)

    # Evaluation metrics

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    test_accuracy = accuracy_score(
        y_test, test_predictions
    )

    precision = precision_score(
        y_test,
        test_predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        test_predictions,
        average="weighted",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        test_predictions,
        labels=all_labels,
        average="macro",
        zero_division=0
    )

    # Save evaluation results

    results.append({
        "Model": model_name,
        "Training Accuracy": train_accuracy,
        "Testing Accuracy": test_accuracy,
        "Precision": precision,
        "Recall": recall,
        "Weighted F1": weighted_f1,
        "Macro F1": macro_f1
    })

    trained_models[model_name] = pipeline

    confusion_matrices[model_name] = confusion_matrix(
        y_test,
        test_predictions,
        labels=all_labels
    )

    # Display evaluation

    print("Training Accuracy:", round(train_accuracy, 4))
    print("Testing Accuracy:", round(test_accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Weighted F1:", round(weighted_f1, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        test_predictions,
        labels=all_labels,
        target_names=label_encoder.classes_,
        zero_division=0
    ))

# 14. Compare models

results_df = pd.DataFrame(results)

print("\n===== MODEL COMPARISON =====")

print(results_df.round(4).to_string(index=False))

# 15. Identify highest-scoring model

best_model = results_df.loc[
    results_df["Macro F1"].idxmax(),
    "Model"
]

print("\nHighest Macro F1 Model:", best_model)

# 16. Background data for SHAP

background = X_train.sample(
    n=min(100, len(X_train)),
    random_state=42
)

# 17. Save models and required information

bundle = {
    "models": trained_models,
    "results": results_df,
    "feature_columns": X.columns.tolist(),
    "label_encoder": label_encoder,
    "background": background,
    "confusion_matrices": confusion_matrices,
    "best_model": best_model
}

joblib.dump(
    bundle,
    BASE_DIR / "medication_models.pkl"
)

print("\nMedication models saved successfully!")

print("File: medication_models.pkl")