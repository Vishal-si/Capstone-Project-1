"""
Telco Customer Churn Prediction

Run this file once. It does three tasks in order:
1. EDA on the raw CSV
2. Preprocessing (clean, encode, scale, train/test split)
3. Train classification algorithms, pick the best, save the .pkl files

    python main.py
"""

from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Telco_Customer_Churn.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
PLOT_DIR = BASE_DIR / "eda_plots"

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_COLUMNS = ["SeniorCitizen"]
TARGET_COLUMN = "Churn"
PALETTE = {"No": "#4C78A8", "Yes": "#E45756"}


# ---------------------------------------------------------------------------
# Preprocess helpers
# ---------------------------------------------------------------------------

def load_raw_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Could not find the raw data file: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def clean_data(df):
    """Fix blank TotalCharges, drop customerID, and turn Churn into 1/0."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    df = df.dropna(subset=["TotalCharges", TARGET_COLUMN]).reset_index(drop=True)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    return df


def split_features_and_target(df):
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    categorical_columns = [
        col for col in X.columns if col not in NUMERIC_COLUMNS and col not in BINARY_COLUMNS
    ]
    return X, y, categorical_columns


def transform_features(df, encoder, scaler, categorical_columns):
    """Scaled numbers + SeniorCitizen + one-hot text columns, in a fixed order."""
    encoded = encoder.transform(df[categorical_columns])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(categorical_columns),
    )
    scaled = scaler.transform(df[NUMERIC_COLUMNS])
    scaled_df = pd.DataFrame(scaled, columns=NUMERIC_COLUMNS)
    binary_df = df[BINARY_COLUMNS].reset_index(drop=True)
    return pd.concat(
        [scaled_df.reset_index(drop=True), binary_df, encoded_df.reset_index(drop=True)],
        axis=1,
    )


def pack_tree(tree):
    """Copy one tree into plain arrays. These open on any Python version."""
    return {
        "feature": np.asarray(tree.feature, dtype=np.int16),
        "threshold": np.asarray(tree.threshold, dtype=np.float64),
        "left": np.asarray(tree.children_left, dtype=np.int32),
        "right": np.asarray(tree.children_right, dtype=np.int32),
        "value": np.asarray(tree.value, dtype=np.float64),
    }


def pack_saved_model(model, encoder, categorical_columns, info):
    """model.pkl stores numbers only, not a scikit-learn object."""
    return {
        "trees": [pack_tree(estimator.tree_) for estimator in model.estimators_],
        "classes": [int(value) for value in model.classes_],
        "categories": [[str(value) for value in cats] for cats in encoder.categories_],
        "categorical_columns": list(categorical_columns),
        "info": info,
    }


def pack_scaler(scaler):
    """scaler.pkl stores the mean and scale, not a scikit-learn object."""
    return {
        "mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scale": np.asarray(scaler.scale_, dtype=np.float64),
    }


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOT_DIR / filename, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 1 - EDA
# ---------------------------------------------------------------------------

def run_eda(raw):
    print("TASK 1: EDA", flush=True)
    PLOT_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")

    def log(message=""):
        print(message, flush=True)

    log(f"Raw shape: {raw.shape[0]} rows, {raw.shape[1]} columns")
    log(f"Duplicate customer IDs: {int(raw['customerID'].duplicated().sum())}")
    log("")
    log("Column types:")
    log(raw.dtypes.to_string())
    blank_total = int(raw["TotalCharges"].astype(str).str.strip().eq("").sum())
    log("")
    log(f"Blank TotalCharges cells: {blank_total}")

    df = clean_data(raw)
    log(f"Rows after cleaning: {len(df)}")
    log(f"Rows removed: {len(raw) - len(df)}")

    plot_df = df.copy()
    plot_df["ChurnLabel"] = plot_df["Churn"].map({0: "No", 1: "Yes"})

    log("")
    log("Churn counts:")
    log(plot_df["ChurnLabel"].value_counts().to_string())
    log(f"Churn rate: {plot_df['Churn'].mean():.2%}")
    log("About 1 in 4 customers left. The best model is chosen by F1 score.")

    log("")
    log("Number columns:")
    log(plot_df[NUMERIC_COLUMNS].describe().round(2).to_string())

    category_checks = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "PhoneService",
        "InternetService",
        "OnlineSecurity",
        "TechSupport",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]
    log("")
    log("Churn rate by category (%):")
    for col in category_checks:
        rates = plot_df.groupby(col)["Churn"].mean().mul(100).round(1).sort_values(ascending=False)
        log("")
        log(f"Churn % by {col}:")
        log(rates.to_string())

    corr = plot_df[
        ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    ].corr().round(2)
    log("")
    log("Correlation with Churn:")
    log(corr.to_string())
    log("Shorter tenure shows up more often among customers who left.")
    log("Higher monthly charges show up more often among customers who left.")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(
        data=plot_df,
        x="ChurnLabel",
        hue="ChurnLabel",
        palette=PALETTE,
        legend=False,
        ax=ax,
        order=["No", "Yes"],
    )
    ax.set_title("How many customers churned?")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of customers")
    save_plot(fig, "01_churn_count.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(
        data=plot_df,
        x="tenure",
        hue="ChurnLabel",
        hue_order=["No", "Yes"],
        multiple="stack",
        palette=PALETTE,
        bins=24,
        ax=ax,
    )
    ax.set_title("Tenure (months) by churn")
    ax.set_xlabel("Tenure in months")
    save_plot(fig, "02_tenure_by_churn.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(
        data=plot_df,
        x="ChurnLabel",
        y="MonthlyCharges",
        hue="ChurnLabel",
        order=["No", "Yes"],
        palette=PALETTE,
        legend=False,
        ax=ax,
    )
    ax.set_title("Monthly charges by churn")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Monthly charges")
    save_plot(fig, "03_monthly_charges_by_churn.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(
        data=plot_df,
        x="Contract",
        hue="ChurnLabel",
        hue_order=["No", "Yes"],
        palette=PALETTE,
        order=["Month-to-month", "One year", "Two year"],
        ax=ax,
    )
    ax.set_title("Contract type and churn")
    ax.set_xlabel("Contract")
    ax.set_ylabel("Number of customers")
    save_plot(fig, "04_contract_vs_churn.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(
        data=plot_df,
        x="InternetService",
        hue="ChurnLabel",
        hue_order=["No", "Yes"],
        palette=PALETTE,
        ax=ax,
    )
    ax.set_title("Internet service and churn")
    ax.set_xlabel("Internet service")
    ax.set_ylabel("Number of customers")
    save_plot(fig, "05_internet_vs_churn.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(
        data=plot_df,
        x="PaymentMethod",
        hue="ChurnLabel",
        hue_order=["No", "Yes"],
        palette=PALETTE,
        ax=ax,
    )
    ax.set_title("Payment method and churn")
    ax.set_xlabel("Payment method")
    ax.set_ylabel("Number of customers")
    ax.tick_params(axis="x", rotation=20)
    save_plot(fig, "06_payment_method_vs_churn.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", ax=ax)
    ax.set_title("Correlation heatmap")
    save_plot(fig, "07_correlation_heatmap.png")

    log("")
    log(f"EDA charts saved in: {PLOT_DIR}")
    return df


# ---------------------------------------------------------------------------
# Task 2 - Preprocess
# ---------------------------------------------------------------------------

def preprocess(df):
    print("\nTASK 2: PREPROCESS", flush=True)
    X, y, categorical_columns = split_features_and_target(df)
    print(f"Text columns to encode: {categorical_columns}", flush=True)
    print(f"Number columns to scale: {NUMERIC_COLUMNS}", flush=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}", flush=True)

    # Fit on training rows only, so the test rows stay unseen.
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(X_train[categorical_columns])

    scaler = StandardScaler()
    scaler.fit(X_train[NUMERIC_COLUMNS])

    X_train_final = transform_features(X_train, encoder, scaler, categorical_columns)
    X_test_final = transform_features(X_test, encoder, scaler, categorical_columns)
    print(f"Columns after encoding and scaling: {X_train_final.shape[1]}", flush=True)

    return {
        "encoder": encoder,
        "scaler": scaler,
        "categorical_columns": categorical_columns,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_final": X_train_final,
        "X_test_final": X_test_final,
    }


# ---------------------------------------------------------------------------
# Task 3 - Classification algorithms
# ---------------------------------------------------------------------------

def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        # This wrapper gives the SVM a churn probability.
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=SVC(kernel="rbf", class_weight="balanced", random_state=42),
            ensemble=False,
        ),
        "Naive Bayes": GaussianNB(),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def score_model(name, model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, proba),
    }


def train_and_save(prepared):
    print("\nTASK 3: CLASSIFICATION ALGORITHMS", flush=True)

    X_train_final = prepared["X_train_final"]
    X_test_final = prepared["X_test_final"]
    y_train = prepared["y_train"]
    y_test = prepared["y_test"]

    fitted_models = {}
    rows = []
    for name, model in build_models().items():
        if name == "Support Vector Machine":
            print("Training Support Vector Machine (this one is slower)...", flush=True)
        else:
            print(f"Training {name}...", flush=True)
        model.fit(X_train_final, y_train)
        fitted_models[name] = model
        rows.append(score_model(name, model, X_test_final, y_test))

    comparison = pd.DataFrame(rows).sort_values(
        by=["F1", "ROC_AUC"],
        ascending=False,
    ).reset_index(drop=True)

    print("\nTest scores:", flush=True)
    printable = comparison.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
        printable[col] = printable[col].map(lambda value: f"{value:.4f}")
    print(printable.to_string(index=False), flush=True)

    best_name = comparison.iloc[0]["Model"]
    best_row = comparison.iloc[0]
    best_model = fitted_models[best_name]
    best_pred = best_model.predict(X_test_final)

    print(f"\nBest model: {best_name}", flush=True)
    print(f"Reason: highest F1 score on the test set ({best_row['F1']:.4f}).", flush=True)
    print("\nClassification report (Stay = 0, Churn = 1):", flush=True)
    report = classification_report(
        y_test,
        best_pred,
        target_names=["Stay", "Churn"],
        digits=4,
    )
    print(report, flush=True)

    cm = confusion_matrix(y_test, best_pred)
    true_stay, false_churn, missed_churn, true_churn = cm.ravel()
    print("Confusion matrix counts:", flush=True)
    print(f"  Stay predicted as Stay:    {true_stay}", flush=True)
    print(f"  Stay predicted as Churn:   {false_churn}", flush=True)
    print(f"  Churn predicted as Stay:   {missed_churn}", flush=True)
    print(f"  Churn predicted as Churn:  {true_churn}", flush=True)

    categorical_columns = prepared["categorical_columns"]
    info = {
        "model_name": best_name,
        "test_accuracy": float(best_row["Accuracy"]),
        "test_precision": float(best_row["Precision"]),
        "test_recall": float(best_row["Recall"]),
        "test_f1": float(best_row["F1"]),
        "test_roc_auc": float(best_row["ROC_AUC"]),
        "categorical_columns": categorical_columns,
        "category_options": {
            col: [str(value) for value in cats]
            for col, cats in zip(categorical_columns, prepared["encoder"].categories_)
        },
        "train_rows": int(len(prepared["X_train"])),
        "test_rows": int(len(prepared["X_test"])),
        "comparison": comparison.to_dict(orient="records"),
    }
    # Numbers only. Streamlit Cloud can open these files with a different scikit-learn version.
    joblib.dump(
        pack_saved_model(best_model, prepared["encoder"], categorical_columns, info),
        MODEL_PATH,
    )
    joblib.dump(pack_scaler(prepared["scaler"]), SCALER_PATH)

    from app import churn_probability

    sample_row = prepared["X_test"].iloc[0].to_dict()
    sample_probability = churn_probability(
        joblib.load(MODEL_PATH),
        joblib.load(SCALER_PATH),
        sample_row,
    )
    reloaded_pred = 1 if sample_probability >= 0.5 else 0
    print(f"\nSaved: {MODEL_PATH.name}, {SCALER_PATH.name}", flush=True)
    print(f"Reload check: {reloaded_pred} (1 = churn, 0 = stay)", flush=True)
    print("\nNext, run:  python app.py", flush=True)


def main():
    raw = load_raw_data()
    df = run_eda(raw)
    prepared = preprocess(df)
    train_and_save(prepared)


if __name__ == "__main__":
    main()
