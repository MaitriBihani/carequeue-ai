import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# Page configuration

st.set_page_config(
    page_title="Diabetes Intelligence System",
    page_icon="🩺",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# Load trained models

@st.cache_resource
def load_models():
    return joblib.load(BASE_DIR / "diabetes_models.pkl")


try:
    bundle = load_models()
except FileNotFoundError:
    st.error("Model file not found. Run python train.py first.")
    st.stop()

models = bundle["models"]
results = bundle["results"]
feature_columns = bundle["feature_columns"]
background = bundle["background"]
confusion_matrices = bundle["confusion_matrices"]

# Sidebar

st.sidebar.title("🩺 Diabetes AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Patient Prediction",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning + Explainable AI"
)

st.sidebar.caption(
    "Educational prototype using synthetic data."
)

# Helper functions

def yes_no(label):
    return int(
        st.radio(
            label,
            ["No", "Yes"],
            horizontal=True
        ) == "Yes"
    )


def dense_array(data):
    if hasattr(data, "toarray"):
        return data.toarray()

    return np.asarray(data)


def clean_name(name):
    name = name.split("__", 1)[-1]

    if name.startswith("missingindicator_"):
        name = name.replace(
            "missingindicator_", ""
        ) + " (missing)"

    return name.replace("_", " ").title()


# SHAP explanation function

def explain_prediction(pipeline, patient_df, prediction):

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    patient_transformed = dense_array(
        preprocessor.transform(patient_df)
    )

    background_transformed = dense_array(
        preprocessor.transform(background)
    )

    feature_names = preprocessor.get_feature_names_out()

    class_index = list(
        classifier.classes_
    ).index(prediction)

    # Explain prediction probabilities using SHAP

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

    patient_values = shap_result.values[
        0, :, class_index
    ]

    base_value = shap_result.base_values[
        0, class_index
    ]

    # Prepare original feature values for display

    display_values = []

    for i, feature in enumerate(feature_names):

        original_name = feature.split("__", 1)[-1]

        if original_name in patient_df.columns:

            value = patient_df.iloc[0][original_name]

            if pd.isna(value):
                value = "Missing / Not applicable"

        else:
            value = patient_transformed[0, i]

        display_values.append(value)

    explanation_df = pd.DataFrame({
        "Feature": [
            clean_name(f) for f in feature_names
        ],
        "Patient Value": display_values,
        "SHAP Value": patient_values
    })

    explanation_df["Absolute Impact"] = (
        explanation_df["SHAP Value"].abs()
    )

    explanation_df = explanation_df.sort_values(
        "Absolute Impact",
        ascending=False
    )

    explanation = shap.Explanation(
        values=patient_values,
        base_values=float(base_value),
        data=np.array(display_values, dtype=object),
        feature_names=[
            clean_name(f) for f in feature_names
        ]
    )

    return explanation_df, explanation


# ==========================================
# PAGE 1: PATIENT PREDICTION
# ==========================================

if page == "Patient Prediction":

    st.title("🩺 Diabetes Intelligence System")

    st.caption(
        "Diabetes Classification and Explainable AI"
    )

    st.warning(
        "Educational prototype trained on synthetic data. "
        "Not a medical diagnostic tool."
    )

    # Model accuracy cards

    cols = st.columns(3)

    for col, (_, row) in zip(
        cols, results.iterrows()
    ):

        col.metric(
            row["Algorithm"],
            f'{row["Testing Accuracy"] * 100:.2f}%'
        )

    st.divider()

    # Personal information

    st.header("1. Personal Information")

    c1, c2, c3 = st.columns(3)

    with c1:

        age = st.number_input(
            "Age",
            min_value=5,
            max_value=90,
            value=30
        )

        sex = st.selectbox(
            "Sex",
            ["F", "M"],
            format_func=lambda x:
                "Female" if x == "F" else "Male"
        )

    with c2:

        height = st.number_input(
            "Height (cm)",
            min_value=50.0,
            max_value=250.0,
            value=165.0
        )

        weight = st.number_input(
            "Weight (kg)",
            min_value=10.0,
            max_value=300.0,
            value=65.0
        )

    with c3:

        bmi = round(
            weight / (height / 100) ** 2,
            2
        )

        st.metric("Calculated BMI", bmi)

    # Medical history

    st.header("2. Medical History")

    c1, c2 = st.columns(2)

    with c1:

        family_history = yes_no(
            "Family history of diabetes"
        )

        pregnant = yes_no(
            "Currently pregnant"
        )

    with c2:

        prev_gestational_diabetes = yes_no(
            "Previous gestational diabetes"
        )

        if pregnant == 1:

            pregnancy_weeks = st.number_input(
                "Pregnancy weeks",
                min_value=1,
                max_value=42,
                value=24
            )

        else:
            pregnancy_weeks = np.nan

    # Symptoms

    st.header("3. Symptoms")

    c1, c2, c3 = st.columns(3)

    with c1:

        frequent_urination = int(
            st.checkbox("Frequent urination")
        )

        excessive_thirst = int(
            st.checkbox("Excessive thirst")
        )

        excessive_hunger = int(
            st.checkbox("Excessive hunger")
        )

    with c2:

        weight_loss = int(
            st.checkbox("Unexplained weight loss")
        )

        fatigue = int(
            st.checkbox("Fatigue")
        )

        blurred_vision = int(
            st.checkbox("Blurred vision")
        )

    with c3:

        slow_healing = int(
            st.checkbox("Slow healing")
        )

        slow_onset = int(
            st.checkbox("Gradual symptom onset")
        )

    # Laboratory tests

    st.header("4. Laboratory Test Results")

    st.caption(
        "Enter available measured laboratory results."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        fasting_glucose = st.number_input(
            "Fasting glucose (mg/dL)",
            min_value=20,
            max_value=800,
            value=None
        )

        random_glucose = st.number_input(
            "Random glucose (mg/dL)",
            min_value=20,
            max_value=1000,
            value=None
        )

    with c2:

        hba1c = st.number_input(
            "HbA1c (%)",
            min_value=2.0,
            max_value=25.0,
            value=None,
            step=0.1
        )

        ogtt_done = st.checkbox(
            "OGTT test performed"
        )

        if ogtt_done:

            ogtt_2h = st.number_input(
                "2-hour OGTT (mg/dL)",
                min_value=20,
                max_value=800,
                value=None
            )

        else:
            ogtt_2h = np.nan

    with c3:

        ketone_result = st.selectbox(
            "Urine ketones",
            [
                "Select result",
                "Negative",
                "Positive"
            ]
        )

        urine_ketones = int(
            ketone_result == "Positive"
        )

    # Blood pressure

    st.header("5. Blood Pressure")

    c1, c2 = st.columns(2)

    with c1:

        systolic_bp = st.number_input(
            "Systolic BP (mmHg)",
            min_value=50,
            max_value=250,
            value=120
        )

    with c2:

        diastolic_bp = st.number_input(
            "Diastolic BP (mmHg)",
            min_value=30,
            max_value=180,
            value=80
        )

    # Select algorithm

    st.header("6. Select Algorithm")

    model_name = st.radio(
        "Machine Learning Algorithm",
        list(models.keys()),
        horizontal=True,
        index=2
    )

    st.divider()

    # Prediction button

    if st.button(
        "Predict Diabetes Type and Explain",
        type="primary",
        use_container_width=True
    ):

        # Validate input

        if (
            fasting_glucose is None
            or random_glucose is None
            or hba1c is None
            or ketone_result == "Select result"
            or (ogtt_done and ogtt_2h is None)
        ):

            st.warning(
                "Please enter all required laboratory results."
            )

            st.stop()

        # Create patient input

        patient = {
            "age": age,
            "sex": sex,
            "height_cm": height,
            "weight_kg": weight,
            "bmi": bmi,
            "pregnant": pregnant,
            "pregnancy_weeks": pregnancy_weeks,
            "family_history": family_history,
            "prev_gestational_diabetes":
                prev_gestational_diabetes,
            "frequent_urination": frequent_urination,
            "excessive_thirst": excessive_thirst,
            "excessive_hunger": excessive_hunger,
            "weight_loss": weight_loss,
            "fatigue": fatigue,
            "blurred_vision": blurred_vision,
            "slow_healing": slow_healing,
            "slow_onset": slow_onset,
            "fasting_glucose": fasting_glucose,
            "random_glucose": random_glucose,
            "hba1c": hba1c,
            "ogtt_2h": ogtt_2h,
            "urine_ketones": urine_ketones,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp
        }

        patient_df = pd.DataFrame([patient])

        patient_df = patient_df[feature_columns]

        # Load selected algorithm

        pipeline = models[model_name]

        # Make prediction

        prediction = pipeline.predict(patient_df)[0]

        probabilities = pipeline.predict_proba(
            patient_df
        )[0]

        classes = pipeline.classes_

        confidence = probabilities[
            list(classes).index(prediction)
        ]

        # Display prediction

        st.divider()

        st.header("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted Diabetes Type",
            prediction
        )

        c2.metric(
            "Model Probability",
            f"{confidence * 100:.2f}%"
        )

        c3.metric(
            "Selected Algorithm",
            model_name
        )

        st.caption(
            "Model probability is not a validated "
            "clinical probability of disease."
        )

        # Probability chart

        st.subheader("Class Probabilities")

        probability_df = pd.DataFrame({
            "Diabetes Type": classes,
            "Probability": probabilities
        })

        for _, row in probability_df.iterrows():

            st.write(
                f'{row["Diabetes Type"]}: '
                f'{row["Probability"] * 100:.2f}%'
            )

            st.progress(float(row["Probability"]))

        # SHAP explanation

        st.divider()

        st.header("Why Did the Model Predict This Type?")

        try:

            with st.spinner(
                "Generating SHAP explanation..."
            ):

                explanation_df, explanation = (
                    explain_prediction(
                        pipeline,
                        patient_df,
                        prediction
                    )
                )

            positive = explanation_df[
                explanation_df["SHAP Value"] > 0
            ].sort_values(
                "SHAP Value",
                ascending=False
            ).head(5)

            negative = explanation_df[
                explanation_df["SHAP Value"] < 0
            ].sort_values(
                "SHAP Value"
            ).head(5)

            # Supporting and opposing features

            c1, c2 = st.columns(2)

            with c1:

                st.subheader("Supporting Factors")

                for _, row in positive.iterrows():

                    st.write(
                        f'🔴 {row["Feature"]} '
                        f'= {row["Patient Value"]} '
                        f'(+{row["SHAP Value"]:.4f})'
                    )

                if positive.empty:
                    st.write("No positive contributions.")

            with c2:

                st.subheader("Opposing Factors")

                for _, row in negative.iterrows():

                    st.write(
                        f'🔵 {row["Feature"]} '
                        f'= {row["Patient Value"]} '
                        f'({row["SHAP Value"]:.4f})'
                    )

                if negative.empty:
                    st.write("No negative contributions.")

            # SHAP bar graph

            st.subheader("SHAP Feature Contributions")

            top_features = explanation_df.head(10)

            top_features = top_features.sort_values(
                "SHAP Value"
            )

            colors = [
                "#e53935" if v > 0 else "#2563eb"
                for v in top_features["SHAP Value"]
            ]

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.barh(
                top_features["Feature"],
                top_features["SHAP Value"],
                color=colors
            )

            ax.axvline(0, color="black")

            ax.set_xlabel("SHAP Contribution")

            ax.set_title(
                f"Feature contributions for {prediction}"
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            # Waterfall plot

            st.subheader("SHAP Waterfall Plot")

            shap.plots.waterfall(
                explanation,
                max_display=12,
                show=False
            )

            fig = plt.gcf()

            st.pyplot(fig)

            plt.close(fig)

            # Personalized textual explanation

            st.subheader("Personalized Explanation")

            st.write(
                f"The **{model_name}** model classified "
                f"this record as **{prediction}**."
            )

            if not positive.empty:

                factors = ", ".join(
                    positive["Feature"].head(3)
                )

                st.write(
                    f"The strongest factors supporting "
                    f"this prediction were **{factors}**."
                )

            if not negative.empty:

                factors = ", ".join(
                    negative["Feature"].head(3)
                )

                st.write(
                    f"The strongest factors opposing "
                    f"this prediction were **{factors}**."
                )

            st.caption(
                "SHAP explains model behavior, "
                "not the medical cause of diabetes."
            )

            with st.expander("View all SHAP values"):

                st.dataframe(
                    explanation_df,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                "Prediction succeeded, but SHAP "
                "explanation encountered an error."
            )

            st.exception(error)

        with st.expander("View Patient Input"):

            st.dataframe(patient_df.T)


# ==========================================
# PAGE 2: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Model Performance Comparison")

    st.caption(
        "80% Training Data | 20% Testing Data"
    )

    cols = st.columns(3)

    for col, (_, row) in zip(
        cols, results.iterrows()
    ):

        col.metric(
            row["Algorithm"],
            f'{row["Testing Accuracy"] * 100:.2f}%'
        )

    st.subheader("Evaluation Metrics")

    st.dataframe(
        results.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Training vs Testing Accuracy")

    accuracy_df = results.set_index(
        "Algorithm"
    )[
        [
            "Training Accuracy",
            "Testing Accuracy"
        ]
    ]

    st.bar_chart(accuracy_df)

    st.subheader("Algorithm Comparison")

    comparison_df = results.set_index(
        "Algorithm"
    )[
        [
            "Testing Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "Macro F1"
        ]
    ]

    st.bar_chart(comparison_df)

    st.subheader("Confusion Matrix")

    selected_model = st.selectbox(
        "Select Algorithm",
        list(models.keys())
    )

    cm = confusion_matrices[selected_model]

    classes = models[selected_model].classes_

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax
    )

    ax.set_xlabel("Predicted")

    ax.set_ylabel("Actual")

    ax.set_title(selected_model)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ==========================================
# PAGE 3: ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About Project")

    st.markdown("""
    ## Diabetes Intelligence System

    ### Machine Learning Algorithms

    - Logistic Regression
    - Decision Tree
    - Random Forest

    ### Dataset

    - 5000 synthetic patient records
    - 27 original columns
    - 24 input features
    - 80% training data
    - 20% testing data

    ### Prediction Classes

    - Type 1 Diabetes
    - Type 2 Diabetes
    - Gestational Diabetes
    - No Diabetes

    ### Explainable AI

    SHAP is used to explain the contribution
    of individual patient features towards
    the predicted diabetes type.

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - SHAP
    - Matplotlib

    ### Future Scope

    Personalized medical test recommendations
    using machine learning and Explainable AI.
    """)

    st.warning(
        "This project uses synthetic data and "
        "is not clinically validated."
    )