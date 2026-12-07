import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "medication_dataset.csv",
    keep_default_na=False,
    na_values=[""]
)

# 1. Dataset overview

print("\n===== DATASET OVERVIEW =====")

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

# 2. Data types

print("\n===== DATA TYPES =====")
print(df.dtypes)

# 3. Missing values

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# 4. Duplicate records

print("\n===== DUPLICATES =====")
print("Duplicate rows:", df.duplicated().sum())

print("Duplicate patient IDs:",
      df["patient_id"].duplicated().sum())

# 5. Diabetes type distribution

print("\n===== DIABETES DISTRIBUTION =====")
print(df["diabetes_type"].value_counts())

# 6. Medication distribution

print("\n===== MEDICATION DISTRIBUTION =====")

print(df["medicine"].value_counts(dropna=False))

print("\nTotal unique medication classes:",
      df["medicine"].nunique())

# 7. Diabetes type vs medication

print("\n===== DIABETES TYPE VS MEDICATION =====")

print(pd.crosstab(
    df["diabetes_type"],
    df["medicine"].fillna("Missing")
).to_string())

# 8. Additional features

new_features = [
    "egfr",
    "liver_disease",
    "heart_disease",
    "drug_allergies",
    "hypoglycemia_history",
    "current_medication",
    "diabetes_duration",
    "previous_treatment_response"
]

print("\n===== ADDITIONAL FEATURES =====")

for column in new_features:

    print(f"\nColumn: {column}")

    if column not in df.columns:
        print("Column is missing!")
        continue

    print("Missing values:", df[column].isnull().sum())

    if pd.api.types.is_numeric_dtype(df[column]):
        print(df[column].describe())
    else:
        print(df[column].value_counts(dropna=False))

# 9. BMI consistency

print("\n===== BMI VALIDATION =====")

height = pd.to_numeric(df["height_cm"], errors="coerce")
weight = pd.to_numeric(df["weight_kg"], errors="coerce")
bmi = pd.to_numeric(df["bmi"], errors="coerce")

valid = (height > 0) & (weight > 0) & bmi.notna()

calculated_bmi = weight[valid] / (height[valid] / 100) ** 2

incorrect_bmi = (
    abs(calculated_bmi - bmi[valid]) > 0.5
).sum()

print("Inconsistent BMI records:", incorrect_bmi)
print("Invalid or missing BMI inputs:", (~valid).sum())

# 10. Pregnancy consistency

print("\n===== PREGNANCY VALIDATION =====")

pregnant = pd.to_numeric(df["pregnant"], errors="coerce")

invalid_pregnancy = df[
    (df["sex"].str.upper() == "M") &
    (pregnant == 1)
]

print("Inconsistent pregnancy records:",
      len(invalid_pregnancy))

# 11. Potential target leakage

print("\n===== MEDICATION LEAKAGE CHECK =====")

current = df["current_medication"].fillna("").astype(str)
target = df["medicine"].fillna("").astype(str)

valid_labels = (current != "") & (target != "")

same_medication = (
    current[valid_labels] == target[valid_labels]
).sum()

print("Current and target medication match:",
      same_medication)

print("Records with both labels:", valid_labels.sum())

# 12. Rare medication classes

print("\n===== RARE MEDICATION CLASSES =====")

medicine_counts = df["medicine"].value_counts()

print(medicine_counts[medicine_counts < 10])

print("\n===== ANALYSIS COMPLETED =====")