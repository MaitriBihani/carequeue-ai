import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

# Page configuration

st.set_page_config(
    page_title="CareQueue AI",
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
feature_columns = bundle["feature_columns"]
background = bundle["background"]

# Sidebar

st.sidebar.title("🩺 Diabetes AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Diabetes Prediction",
        "Medication Recommendation",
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

        # Select SHAP explainer based on ML algorithm

    if classifier.__class__.__name__ in [
        "DecisionTreeClassifier",
        "RandomForestClassifier"
    ]:

        # Tree SHAP

        explainer = shap.TreeExplainer(
            classifier,
            data=background_transformed,
            feature_perturbation="interventional",
            model_output="probability",
            feature_names=list(feature_names)
        )

        shap_result = explainer(patient_transformed)

        shap_method = "Tree SHAP"

    else:

        # Permutation SHAP for Logistic Regression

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

    st.info(f"SHAP Method Used: {shap_method}")

    patient_values = shap_result.values[
        0, :, class_index
    ]

    base_value = shap_result.base_values[
        0, class_index
    ]

    # Prepare original feature values for display

        # Prepare original feature values for display

    display_values = []

    binary_features = [
        "pregnant",
        "family_history",
        "prev_gestational_diabetes",
        "frequent_urination",
        "excessive_thirst",
        "excessive_hunger",
        "weight_loss",
        "fatigue",
        "blurred_vision",
        "slow_healing",
        "slow_onset"
    ]

    for i, feature in enumerate(feature_names):

        original_name = feature.split("__", 1)[-1]

        if original_name.startswith("missingindicator_"):

            column_name = original_name.replace(
                "missingindicator_", "", 1
            )

            value = (
                "Missing"
                if pd.isna(patient_df.iloc[0][column_name])
                else "Available"
            )

        elif original_name in patient_df.columns:

            value = patient_df.iloc[0][original_name]

            if pd.isna(value):
                value = "Not available"

            elif original_name in binary_features:
                value = "Yes" if value == 1 else "No"

            elif original_name == "urine_ketones":
                value = "Positive" if value == 1 else "Negative"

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
        
        feature_names=[
            clean_name(f) for f in feature_names
        ]
    )

    return explanation_df, explanation



@st.cache_resource
def load_medication_models():
    return joblib.load(BASE_DIR / "medication_models.pkl")


def medication_bundle():
    try:
        return load_medication_models()
    except Exception as error:
        st.error("Unable to load medication_models.pkl. Run train_medication.py and check dependencies.")
        st.exception(error)
        st.stop()


def medication_shap(pipeline, frame, prediction, background):
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    x = dense_array(pre.transform(frame))
    bg = dense_array(pre.transform(background))
    names = list(pre.get_feature_names_out())
    idx = list(clf.classes_).index(prediction)
    if clf.__class__.__name__ in ("RandomForestClassifier", "XGBClassifier"):
        explainer = shap.TreeExplainer(clf, data=bg, feature_perturbation="interventional", model_output="raw", feature_names=names)
        result = explainer(x)
        method = "Tree SHAP"
    else:
        explainer = shap.Explainer(clf.predict_proba, bg, algorithm="permutation", feature_names=names, seed=42)
        result = explainer(x, max_evals=10 * len(names) + 10)
        method = "Permutation SHAP"
    values = result.values[0, :, idx]
    base = float(result.base_values[0, idx])
    # Sum one-hot contributions belonging to the same original feature.
    grouped = {}
    for name, value in zip(names, values):
        raw = name.split("__", 1)[-1]
        original = next((c for c in sorted(frame.columns, key=len, reverse=True) if raw == c or raw.startswith(c + "_")), raw)
        grouped[original] = grouped.get(original, 0.0) + float(value)
    table = pd.DataFrame([{"Feature": clean_name(k), "Patient Value": str(frame.iloc[0][k]) if k in frame else "Unknown", "SHAP Value": v} for k, v in grouped.items()])
    table["Absolute Impact"] = table["SHAP Value"].abs()
    table = table.sort_values("Absolute Impact", ascending=False)
    explanation = shap.Explanation(values=table["SHAP Value"].to_numpy(), base_values=base, feature_names=[f"{r['Feature']} = {r['Patient Value']}" for _, r in table.iterrows()])
    st.info(f"SHAP method: {method}")
    st.caption("Contributions are raw class scores for XGBoost and probability contributions for the other models. They explain model behavior, not medical suitability.")
    a, b = st.columns(2)
    with a:
        st.subheader("Supporting factors")
        st.dataframe(table[table["SHAP Value"] > 0].head(5), hide_index=True)
    with b:
        st.subheader("Opposing factors")
        st.dataframe(table[table["SHAP Value"] < 0].nsmallest(5, "SHAP Value"), hide_index=True)
    top = table.head(10).sort_values("SHAP Value")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top["Feature"], top["SHAP Value"], color=["#e53935" if v > 0 else "#2563eb" for v in top["SHAP Value"]])
    ax.axvline(0, color="black")
    ax.set_xlabel("SHAP contribution")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    shap.plots.waterfall(explanation, max_display=12, show=False)
    fig = plt.gcf()
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("All grouped SHAP values"):
        st.dataframe(table, hide_index=True)


# ==========================================
# PAGE 1: PATIENT PREDICTION
# ==========================================

if page == "Diabetes Prediction":

    st.title("🩺 CareQueue AI")

    st.caption(
        "Diabetes Classification and Explainable AI"
    )

    st.warning(
        "Educational prototype trained on synthetic data. "
        "Not a medical diagnostic tool."
    )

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

        if bmi < 10 or bmi > 70:
            st.warning(
                "Unusual BMI value. Please verify "
                "the entered height and weight."
            )
    # Medical history

    st.header("2. Medical History")

    c1, c2 = st.columns(2)

    with c1:

        family_history = yes_no(
            "Family history of diabetes"
        )

        if sex == "F":

            pregnant = yes_no(
                "Currently pregnant"
            )

        else:

            pregnant = 0

            st.radio(
                "Currently pregnant",
                ["No"],
                disabled=True,
                key="pregnancy_disabled"
            )

    with c2:

        if sex == "F":

            prev_gestational_diabetes = yes_no(
                "Previous gestational diabetes"
            )

        else:

            prev_gestational_diabetes = 0

            st.radio(
                "Previous gestational diabetes",
                ["No"],
                disabled=True,
                key="gestational_disabled"
            )

        if pregnant == 1:

            pregnancy_weeks = st.number_input(
                "Pregnancy weeks",
                min_value=1,
                max_value=42,
                value=None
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

        st.session_state.pop("diabetes_case", None)
        st.session_state.pop("med_confirm", None)
        st.session_state.pop("med_ogtt", None)
        # Validate input

        if (
            fasting_glucose is None
            or random_glucose is None
            or hba1c is None
            or ketone_result == "Select result"
            or (ogtt_done and ogtt_2h is None)
            or (pregnant and pregnancy_weeks is None)
            or systolic_bp <= diastolic_bp
        ):

            st.warning(
                "Complete required laboratory results and pregnancy weeks if applicable; systolic BP must exceed diastolic BP."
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

        st.session_state["diabetes_case"] = {"patient": patient.copy(), "prediction": str(prediction), "model": model_name, "confidence": float(confidence)}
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

        st.success("Prediction saved for this session. Open Medication Recommendation in the sidebar to continue.")
        with st.expander("View Patient Input"):

            st.dataframe(patient_df.T)


elif page == "Medication Recommendation":

    st.title("Medication Recommendation — Research Demo")

    st.warning(
        "Synthetic-label experiment only. "
        "Do not use for prescribing or patient care. "
        "Use fictional records."
    )

    case = st.session_state.get("diabetes_case")

    if case is None:
        st.info("First complete Diabetes Prediction in the sidebar.")
        st.stop()

    patient = case["patient"].copy()

    # Define diabetes_type BEFORE using it
    diabetes_type = str(case["prediction"]).strip()

    st.write(
        "Saved diabetes prediction:",
        diabetes_type,
        "| Model:",
        case["model"]
    )

    if diabetes_type.casefold() == "no diabetes":
        st.success("No Diabetes Medication Required")
        st.info("Medication model has not been executed.")
        st.caption("Research demo only. Not a clinical recommendation.")
        st.stop()

    med = medication_bundle()

    st.caption(
        "This is the last submitted patient snapshot, "
        "not unsaved edits on the diabetes page."
    )

    with st.expander("Review saved patient inputs"):
        st.dataframe(pd.DataFrame([patient]).T.astype(str))

    if not st.checkbox(
        "I confirm this is the fictional case I want to test",
        key="med_confirm"
    ):
        st.stop()

    med_models = med["models"]
    ref = med["background"]
    ref = med["background"]

    st.caption(
        "This is the last submitted patient snapshot, "
        "not unsaved edits on the diabetes page. "
        "Prediabetes is not supported by the original "
        "diabetes classifier."
    )

    with st.expander("Review saved patient inputs"):
        st.dataframe(
            pd.DataFrame([patient]).T.astype(str)
        )


    # --------------------------------------------------
    # 4. Retrieve trained categorical options
    # --------------------------------------------------

    first_model = med_models[next(iter(med_models))]

    preprocessor = first_model.named_steps["preprocessor"]

    categories = (
        preprocessor
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )

    if hasattr(categories, "feature_names_in_"):

        options = dict(
            zip(
                categories.feature_names_in_,
                categories.categories_
            )
        )

    else:

        cat_columns = next(
            columns
            for name, transformer, columns
            in preprocessor.transformers_
            if name == "cat"
        )

        options = dict(
            zip(cat_columns, categories.categories_)
        )

    # --------------------------------------------------
    # 5. Match diabetes category
    # --------------------------------------------------

    type_map = {
        str(v).strip().casefold(): str(v)
        for v in options["diabetes_type"]
    }

    dtype = type_map.get(diabetes_type.casefold())

    if dtype is None:

        dtype = type_map.get(
            diabetes_type.casefold().removesuffix(" diabetes")
        )

    if dtype is None:
        st.error(
            "Diabetes category does not match "
            "medication training data."
        )
        st.stop()

    # --------------------------------------------------
    # 6. Handle pregnancy weeks
    # --------------------------------------------------

    if not patient["pregnant"]:

        observed = ref.loc[
            ref["pregnant"] == 0,
            "pregnancy_weeks"
        ].dropna()

        if observed.empty or not (observed == 0).all():

            st.error(
                "Nonpregnant pregnancy-week encoding "
                "could not be verified from the "
                "training background."
            )

            st.stop()

        patient["pregnancy_weeks"] = 0

    # --------------------------------------------------
    # 7. Handle missing OGTT
    # --------------------------------------------------

    if pd.isna(patient["ogtt_2h"]):

        st.warning(
            "Medication dataset has no recorded missing "
            "OGTT values. Enter a measured fictional OGTT "
            "result for this demo."
        )

        patient["ogtt_2h"] = st.number_input(
            "Fictional measured OGTT (mg/dL)",
            min_value=20,
            max_value=800,
            value=None,
            key="med_ogtt"
        )

    # --------------------------------------------------
    # 8. Additional medical information
    # --------------------------------------------------

    st.header("Additional medical information")

    with st.form("medication_form"):

        a, b = st.columns(2)

        with a:

            egfr = st.number_input(
                "eGFR (mL/min/1.73 m²)",
                min_value=0.0,
                max_value=200.0,
                value=None
            )

            liver = st.radio(
                "Liver disease",
                ["No", "Yes"],
                index=None
            )

            heart = st.radio(
                "Heart disease",
                ["No", "Yes"],
                index=None
            )

            allergies = st.selectbox(
                "Drug allergies",
                list(options["drug_allergies"]),
                index=None
            )

        with b:

            hypo = st.radio(
                "Hypoglycemia history",
                ["No", "Yes"],
                index=None
            )

            current = st.multiselect(
                "Current medication",
                [
                    str(medication)
                    for medication in options["current_medication"]
                    if str(medication).strip().casefold() != "none"
                ],
                default=[],
                help="Select all applicable medications. "
                     "Leave empty if no medication is being taken."
            )

            duration = st.number_input(
                "Diabetes duration (years)",
                min_value=0,
                max_value=int(patient["age"]),
                value=None
            )

            response = st.selectbox(
                "Previous treatment response",
                list(options["previous_treatment_response"]),
                index=None
            )

        names = list(med_models)

        model_name = st.selectbox(
            "Medication algorithm",
            names,
            index=names.index("XGBoost")
            if "XGBoost" in names else 0
        )

        submitted = st.form_submit_button(
            "Predict synthetic treatment label and explain",
            type="primary"
        )

    # --------------------------------------------------
    # 9. Validate inputs
    # --------------------------------------------------

    if submitted:

        required_fields = [
            egfr,
            liver,
            heart,
            allergies,
            hypo,
            duration,
            response,
            patient["ogtt_2h"]
        ]

        if any(pd.isna(v) for v in required_fields):

            st.error(
                "Complete all required fields before "
                "running the experiment."
            )

            st.stop()

        # Convert selected medications into a category
        # supported by the existing trained model.

        if len(current) == 0:

            current_medication = "None"

        elif len(current) == 1:

            current_medication = current[0]

        else:

            st.error(
                "Multiple medications have been selected, "
                "but the current trained model does not "
                "support arbitrary medication combinations. "
                "The model must be updated before this "
                "combination can be evaluated."
            )

            st.stop()

        # Verify medication category exists in training.

        medication_map = {
            str(v).strip().casefold(): str(v)
            for v in options["current_medication"]
        }

        current_medication = medication_map.get(
            current_medication.strip().casefold()
        )

        if current_medication is None:

            st.error(
                "Selected medication category is not "
                "supported by the trained model."
            )

            st.stop()

        # Validate previous treatment response.

        no_current_medication = (
            current_medication.strip().casefold() == "none"
        )

        response_not_applicable = (
            str(response).strip().casefold() == "not applicable"
        )

        if no_current_medication != response_not_applicable:

            st.error(
                "Select Not applicable only when "
                "no current medication is selected."
            )

            st.stop()

        # --------------------------------------------------
        # 10. Prepare model input
        # --------------------------------------------------

        patient.update(
            egfr=egfr,
            liver_disease=int(liver == "Yes"),
            heart_disease=int(heart == "Yes"),
            drug_allergies=allergies,
            hypoglycemia_history=int(hypo == "Yes"),
            current_medication=current_medication,
            diabetes_duration=duration,
            previous_treatment_response=response,
            diabetes_type=dtype
        )

        frame = pd.DataFrame([patient])[
            med["feature_columns"]
        ]

        pipeline = med_models[model_name]

        # --------------------------------------------------
        # 11. Medication prediction
        # --------------------------------------------------

        pred = pipeline.predict(frame)[0]

        probs = pipeline.predict_proba(frame)[0]

        labels = med["label_encoder"].inverse_transform(
            pipeline.classes_.astype(int)
        )

        label = med["label_encoder"].inverse_transform(
            [int(pred)]
        )[0]

        confidence = probs[
            list(pipeline.classes_).index(pred)
        ]

        # --------------------------------------------------
        # 12. Display prediction
        # --------------------------------------------------

        st.header("Experimental prediction")

        a, b = st.columns(2)

        a.metric(
            "Synthetic treatment label",
            label
        )

        b.metric(
            "Model probability",
            f"{confidence:.2%}"
        )

        st.caption(
            "Probability is not clinical confidence "
            "or evidence of safety. No medication should "
            "be started, stopped or changed based on "
            "this output."
        )

        prob_df = pd.DataFrame({
            "Treatment": labels,
            "Probability": probs
        }).sort_values(
            "Probability",
            ascending=False
        )

        st.bar_chart(
            prob_df.set_index("Treatment")
        )

        st.dataframe(
            prob_df,
            hide_index=True
        )

        # --------------------------------------------------
        # 13. SHAP explanation
        # --------------------------------------------------

        st.header("Medication SHAP explanation")

        try:

            with st.spinner("Generating explanation..."):

                medication_shap(
                    pipeline,
                    frame,
                    pred,
                    ref
                )

        except Exception as error:

            st.error(
                "Prediction succeeded, but SHAP failed."
            )

            st.exception(error)