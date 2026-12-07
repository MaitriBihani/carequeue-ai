import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# 1. Load trained medication models

bundle = joblib.load(
    BASE_DIR / "medication_models.pkl"
)

models = bundle["models"]
label_encoder = bundle["label_encoder"]
feature_columns = bundle["feature_columns"]
background = bundle["background"]

# 2. Select model

model_name = "XGBoost"

pipeline = models[model_name]

print("Selected Model:", model_name)

# 3. Fictional patient details

patient = {
    "age": 52,
    "sex": "M",
    "height_cm": 170,
    "weight_kg": 88,
    "bmi": round(88 / (1.70 ** 2), 2),

    "pregnant": 0,
    "pregnancy_weeks": 0,
    "family_history": 1,
    "prev_gestational_diabetes": 0,

    "frequent_urination": 1,
    "excessive_thirst": 1,
    "excessive_hunger": 0,
    "weight_loss": 0,
    "fatigue": 1,
    "blurred_vision": 0,
    "slow_healing": 1,
    "slow_onset": 1,

    "fasting_glucose": 160,
    "random_glucose": 230,
    "hba1c": 8.2,
    "ogtt_2h": 220,
    "urine_ketones": 0,
    "systolic_bp": 135,
    "diastolic_bp": 85,

    "egfr": 95.0,
    "liver_disease": 0,
    "heart_disease": 0,
    "drug_allergies": "None",
    "hypoglycemia_history": 0,
    "current_medication": "Metformin",
    "diabetes_duration": 4,
    "previous_treatment_response": "Partial",

    "diabetes_type": "Type 2"
}

# 4. Convert patient details into DataFrame

patient_df = pd.DataFrame([patient])

patient_df = patient_df[feature_columns]

# 5. Predict medication label

prediction = pipeline.predict(patient_df)[0]

predicted_medicine = label_encoder.inverse_transform(
    [int(prediction)]
)[0]

probabilities = pipeline.predict_proba(patient_df)[0]

class_index = list(pipeline.classes_).index(prediction)

confidence = probabilities[class_index]

print("\n===== MEDICATION PREDICTION =====")

print("Diabetes Type:", patient["diabetes_type"])
print("Predicted Treatment Label:", predicted_medicine)
print("Model Probability:", round(confidence * 100, 2), "%")

# 6. Display all medication probabilities

probability_df = pd.DataFrame({
    "Medication": label_encoder.inverse_transform(
        pipeline.classes_.astype(int)
    ),
    "Probability": probabilities * 100
})

probability_df = probability_df.sort_values(
    "Probability",
    ascending=False
)

print("\n===== MEDICATION PROBABILITIES =====")

print(probability_df.round(2).to_string(index=False))

# 7. Extract preprocessing and classifier

preprocessor = pipeline.named_steps["preprocessor"]

classifier = pipeline.named_steps["classifier"]

patient_transformed = preprocessor.transform(patient_df)

background_transformed = preprocessor.transform(background)

# Convert sparse matrices into dense arrays

if hasattr(patient_transformed, "toarray"):
    patient_transformed = patient_transformed.toarray()

if hasattr(background_transformed, "toarray"):
    background_transformed = background_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

# 8. SHAP explainability

print("\nGenerating SHAP explanation...")

if model_name in ["Random Forest", "XGBoost"]:

    explainer = shap.TreeExplainer(
        classifier,
        data=background_transformed,
        feature_perturbation="interventional",
        model_output="raw",
        feature_names=list(feature_names)
    )

    shap_result = explainer(patient_transformed)

    shap_method = "Tree SHAP"

else:

    explainer = shap.Explainer(
        classifier.predict_proba,
        background_transformed,
        algorithm="permutation",
        feature_names=list(feature_names),
        seed=42
    )

    shap_result = explainer(
        patient_transformed,
        max_evals=10 * len(feature_names) + 10
    )

    shap_method = "Permutation SHAP"

print("SHAP Method:", shap_method)

# 9. Extract SHAP values for predicted medication

patient_values = shap_result.values[0, :, class_index]

base_value = shap_result.base_values[0, class_index]

# Clean feature names

clean_names = [
    name.split("__", 1)[-1]
    for name in feature_names
]

# 10. Create SHAP results table

explanation_df = pd.DataFrame({
    "Feature": clean_names,
    "SHAP Value": patient_values
})

explanation_df["Absolute Impact"] = (
    explanation_df["SHAP Value"].abs()
)

explanation_df = explanation_df.sort_values(
    "Absolute Impact",
    ascending=False
)

# 11. Supporting features

supporting = explanation_df[
    explanation_df["SHAP Value"] > 0
].nlargest(5, "SHAP Value")

print("\n===== SUPPORTING FEATURES =====")

print(supporting.to_string(index=False))

# 12. Opposing features

opposing = explanation_df[
    explanation_df["SHAP Value"] < 0
].nsmallest(5, "SHAP Value")

print("\n===== OPPOSING FEATURES =====")

print(opposing.to_string(index=False))

# 13. SHAP waterfall plot

explanation = shap.Explanation(
    values=patient_values,
    base_values=float(base_value),
    feature_names=clean_names
)

shap.plots.waterfall(
    explanation,
    max_display=12,
    show=False
)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "medication_waterfall.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# 14. Feature contribution bar chart

top_features = explanation_df.head(10)

colors = [
    "red" if value > 0 else "blue"
    for value in top_features["SHAP Value"]
]

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["SHAP Value"],
    color=colors
)

plt.axvline(0, color="black")

plt.gca().invert_yaxis()

plt.xlabel("SHAP Contribution")

plt.title(
    f"Feature Contributions: {predicted_medicine}"
)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "medication_shap_bar.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nTesting completed successfully!")

print("Academic prototype only.")
print("Treatment labels require clinician validation.")