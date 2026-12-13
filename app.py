"""
Telco Customer Churn Prediction app.

Run this file to open the Streamlit website:

    python app.py

Run main.py first if model.pkl and scaler.pkl are missing.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_COLUMNS = ["SeniorCitizen"]
INTERNET_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def feature_vector(row, saved, scaler):
    """Same column order used while training: scaled numbers, SeniorCitizen, then 0/1 text columns."""
    raw_numbers = np.array([float(row[col]) for col in NUMERIC_COLUMNS], dtype=np.float64)
    scaled = (raw_numbers - scaler["mean"]) / scaler["scale"]
    binary = np.array([float(row[col]) for col in BINARY_COLUMNS], dtype=np.float64)
    encoded = []
    for column, categories in zip(saved["categorical_columns"], saved["categories"]):
        value = str(row[column])
        encoded.extend(1.0 if value == category else 0.0 for category in categories)
    return np.concatenate([scaled, binary, np.asarray(encoded, dtype=np.float64)])


def tree_probability(tree, values):
    # Training cast each number to 32-bit, then compared it with the original threshold.
    values = np.asarray(values, dtype=np.float32).astype(np.float64)
    node = 0
    left = tree["left"]
    right = tree["right"]
    while int(left[node]) != -1:
        feature = int(tree["feature"][node])
        if values[feature] <= tree["threshold"][node]:
            node = int(left[node])
        else:
            node = int(right[node])
    counts = np.asarray(tree["value"][node], dtype=np.float64).ravel()
    total = float(counts.sum())
    if total == 0:
        return counts
    return counts / total


def churn_probability(saved, scaler, row):
    values = feature_vector(row, saved, scaler)
    class_probabilities = [tree_probability(tree, values) for tree in saved["trees"]]
    average = np.mean(class_probabilities, axis=0)
    churn_index = list(saved["classes"]).index(1)
    return float(average[churn_index])


def apply_service_rules(row):
    """Match the raw CSV when phone or internet service is missing."""
    notes = []
    row = dict(row)

    if row["PhoneService"] == "No" and row["MultipleLines"] != "No phone service":
        row["MultipleLines"] = "No phone service"
        notes.append("Phone service is No, so Multiple Lines was set to 'No phone service'.")

    if row["InternetService"] == "No":
        changed = False
        for col in INTERNET_ADDON_COLUMNS:
            if row[col] != "No internet service":
                row[col] = "No internet service"
                changed = True
        if changed:
            notes.append(
                "Internet service is No, so the internet add-on fields were set to 'No internet service'."
            )

    return row, notes


def default_index(options, preferred):
    if preferred in options:
        return options.index(preferred)
    return 0


def run_app():
    import streamlit as st

    st.set_page_config(page_title="Telco Churn Prediction", layout="wide")

    @st.cache_resource
    def load_artifacts():
        saved = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        if "trees" not in saved or "mean" not in scaler:
            raise RuntimeError(
                "model.pkl is an older scikit-learn file. Upload the new model.pkl and scaler.pkl "
                "created by the latest main.py, then reboot the app."
            )
        return saved, scaler

    st.title("Telco Customer Churn Prediction")
    st.write(
        "Enter customer details from the telco dataset. "
        "The app uses the classification model saved by main.py."
    )

    required_files = [MODEL_PATH, SCALER_PATH]
    missing = [path.name for path in required_files if not path.exists()]
    if missing:
        st.warning("Model files are missing: " + ", ".join(missing))
        st.write("From this folder, run main.py first:")
        st.code("python main.py", language="powershell")
        st.stop()

    saved, scaler = load_artifacts()
    info = saved["info"]
    options = info["category_options"]

    with st.sidebar:
        st.header("Saved files")
        st.write("model.pkl")
        st.write("scaler.pkl")
        st.write(f"Algorithm: {info['model_name']}")
        st.write(f"Train rows: {info['train_rows']}")
        st.write(f"Test rows: {info['test_rows']}")
        if st.button("Reload model files"):
            load_artifacts.clear()
            st.rerun()

    metric_cols = st.columns(4)
    metric_cols[0].metric("Best model", info["model_name"])
    metric_cols[1].metric("Test accuracy", f"{info['test_accuracy']:.3f}")
    metric_cols[2].metric("Test F1", f"{info['test_f1']:.3f}")
    metric_cols[3].metric("Test ROC-AUC", f"{info['test_roc_auc']:.3f}")

    with st.expander("How the models compared"):
        st.write("Scores are from the 20% test set. The top row was saved as model.pkl.")
        score_table = pd.DataFrame(info["comparison"])
        for col in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
            score_table[col] = score_table[col].map(lambda value: f"{value:.4f}")
        st.dataframe(score_table, hide_index=True)

    with st.form("customer_form"):
        st.subheader("Demographics")
        demo_cols = st.columns(4)
        gender = demo_cols[0].selectbox(
            "Gender",
            options["gender"],
            index=default_index(options["gender"], "Female"),
        )
        senior_label = demo_cols[1].selectbox("Senior citizen", ["No", "Yes"], index=0)
        partner = demo_cols[2].selectbox(
            "Partner",
            options["Partner"],
            index=default_index(options["Partner"], "No"),
        )
        dependents = demo_cols[3].selectbox(
            "Dependents",
            options["Dependents"],
            index=default_index(options["Dependents"], "No"),
        )

        st.subheader("Services")
        service_cols = st.columns(3)
        phone = service_cols[0].selectbox(
            "Phone service",
            options["PhoneService"],
            index=default_index(options["PhoneService"], "Yes"),
        )
        multiple_lines = service_cols[1].selectbox(
            "Multiple lines",
            options["MultipleLines"],
            index=default_index(options["MultipleLines"], "No"),
        )
        internet = service_cols[2].selectbox(
            "Internet service",
            options["InternetService"],
            index=default_index(options["InternetService"], "Fiber optic"),
        )
        online_security = service_cols[0].selectbox(
            "Online security",
            options["OnlineSecurity"],
            index=default_index(options["OnlineSecurity"], "No"),
        )
        online_backup = service_cols[1].selectbox(
            "Online backup",
            options["OnlineBackup"],
            index=default_index(options["OnlineBackup"], "No"),
        )
        device_protection = service_cols[2].selectbox(
            "Device protection",
            options["DeviceProtection"],
            index=default_index(options["DeviceProtection"], "No"),
        )
        tech_support = service_cols[0].selectbox(
            "Tech support",
            options["TechSupport"],
            index=default_index(options["TechSupport"], "No"),
        )
        streaming_tv = service_cols[1].selectbox(
            "Streaming TV",
            options["StreamingTV"],
            index=default_index(options["StreamingTV"], "No"),
        )
        streaming_movies = service_cols[2].selectbox(
            "Streaming movies",
            options["StreamingMovies"],
            index=default_index(options["StreamingMovies"], "No"),
        )

        st.subheader("Account")
        account_cols = st.columns(3)
        tenure = account_cols[0].slider("Tenure (months)", min_value=0, max_value=72, value=12)
        contract = account_cols[1].selectbox(
            "Contract",
            options["Contract"],
            index=default_index(options["Contract"], "Month-to-month"),
        )
        paperless = account_cols[2].selectbox(
            "Paperless billing",
            options["PaperlessBilling"],
            index=default_index(options["PaperlessBilling"], "Yes"),
        )
        payment = account_cols[0].selectbox(
            "Payment method",
            options["PaymentMethod"],
            index=default_index(options["PaymentMethod"], "Electronic check"),
        )
        monthly_charges = account_cols[1].number_input(
            "Monthly charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=0.05,
        )
        total_charges = account_cols[2].number_input(
            "Total charges",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=0.05,
        )

        submitted = st.form_submit_button("Predict churn", type="primary")

    if not submitted:
        st.info("Fill in the form and click Predict churn.")
        return

    row = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }
    row, notes = apply_service_rules(row)
    for note in notes:
        st.info(note)

    probability = churn_probability(saved, scaler, row)
    prediction = 1 if probability >= 0.5 else 0

    st.subheader("Prediction")
    if prediction == 1:
        st.error(f"This customer is likely to churn. Probability: {probability:.1%}")
    else:
        st.success(f"This customer is likely to stay. Probability of churn: {probability:.1%}")

    st.progress(min(max(probability, 0.0), 1.0))
    result_cols = st.columns(2)
    result_cols[0].metric("Churn probability", f"{probability:.1%}")
    result_cols[1].metric("Stay probability", f"{1 - probability:.1%}")

    with st.expander("Values sent to the model"):
        st.json(row)


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    # python app.py starts the website. Streamlit then runs this same file again.
    if get_script_run_ctx(suppress_warning=True) is None:
        import subprocess
        import sys

        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())],
            check=False,
        )
    else:
        run_app()
