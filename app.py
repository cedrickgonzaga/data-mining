"""Hospital Readmission Classification - Streamlit data-mining dashboard.

Academic demonstration only. Not validated for clinical use.
Run: streamlit run app.py
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from scipy.stats import chi2_contingency

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Hospital Readmission Data Mining", page_icon="🏥", layout="wide")
sns.set_theme(style="whitegrid")

TARGET_DEFAULT = "Readmission_Within_30_Days"
RANDOM_STATE = 42


def read_csv_upload(uploaded_file) -> pd.DataFrame:
    """Read uploaded CSV with a helpful encoding fallback."""
    raw = uploaded_file.getvalue()
    try:
        return pd.read_csv(io.BytesIO(raw))
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(raw), encoding="latin-1")


def profile_data(df: pd.DataFrame) -> dict[str, Any]:
    missing = df.isna().sum()
    duplicate_rows = int(df.duplicated().sum())
    duplicate_columns = []
    cols = list(df.columns)
    for i, col in enumerate(cols):
        for other in cols[i + 1:]:
            if df[col].equals(df[other]):
                duplicate_columns.append((col, other))
    constant_columns = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    return {
        "rows": len(df), "columns": len(df.columns),
        "duplicate_rows": duplicate_rows,
        "missing_cells": int(missing.sum()),
        "missing_columns": missing[missing > 0].sort_values(ascending=False),
        "duplicate_columns": duplicate_columns,
        "constant_columns": constant_columns,
    }


def detect_datetime_columns(df: pd.DataFrame) -> list[str]:
    found = []
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if any(word in str(col).lower() for word in ("date", "time", "timestamp")):
            found.append(col)
    return found


def iqr_report(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in numeric_cols:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < low) | (values > high)).sum())
        rows.append({"Feature": col, "Q1": q1, "Q3": q3, "IQR": iqr,
                     "Lower bound": low, "Upper bound": high,
                     "Flagged values": count, "Maximum": values.max(), "Minimum": values.min()})
    return pd.DataFrame(rows)


def clean_dataset(
    source: pd.DataFrame,
    remove_duplicates: bool,
    normalize_text: bool,
    drop_constant: bool,
    drop_duplicate_columns: bool,
    excluded_columns: list[str],
    target: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply transparent, configurable dataset-level cleaning only.

    Feature imputation/encoding/scaling are fitted later on training data only
    inside sklearn pipelines, preventing test-set leakage.
    """
    df = source.copy(deep=True)
    log = []
    if remove_duplicates:
        n = int(df.duplicated().sum())
        df = df.drop_duplicates().copy()
        log.append(f"Removed {n} exact duplicate row(s).")
    if normalize_text:
        text_cols = df.select_dtypes(include=["object", "string"]).columns
        for col in text_cols:
            df[col] = df[col].astype("string").str.strip()
        log.append(f"Trimmed leading/trailing whitespace in {len(text_cols)} text column(s); feature capitalization preserved.")
    if target not in df.columns:
        raise ValueError("Selected target column is not present.")
    missing_target = int(df[target].isna().sum())
    if missing_target:
        df = df.dropna(subset=[target]).copy()
        log.append(f"Removed {missing_target} row(s) with missing target labels; supervised learning needs known labels.")
    # The target is a label, not a feature. Normalize capitalization and surrounding
    # spaces so variants such as "Yes", "YES", " yes " and " No" do not become
    # separate classes; map the recognized values onto the canonical Yes/No classes.
    if (not pd.api.types.is_numeric_dtype(df[target])
            and not pd.api.types.is_bool_dtype(df[target])
            and not pd.api.types.is_datetime64_any_dtype(df[target])):
        target_text = df[target].astype("string").str.strip().str.lower()
        normalized_target = target_text.map({"yes": "Yes", "no": "No"})
        recognized = int(normalized_target.notna().sum())
        if recognized:
            unrecognized = int(target_text.notna().sum()) - recognized
            df[target] = normalized_target
            if unrecognized:
                df = df.dropna(subset=[target]).copy()
                log.append(f"Removed {unrecognized} row(s) with unrecognized target label(s); only Yes and No are accepted.")
            log.append("Normalized target labels to two classes (Yes/No), ignoring capitalization and surrounding spaces.")
        else:
            # Not a Yes/No target: keep trimmed text labels instead of erasing them.
            df[target] = target_text
            log.append("Target labels contained no Yes/No values; kept trimmed text labels unchanged.")
    for col in excluded_columns:
        if col in df.columns and col != target:
            df = df.drop(columns=col)
            log.append(f"Excluded selected column: {col}.")
    if drop_duplicate_columns:
        duplicates = []
        cols = list(df.columns)
        for i, col in enumerate(cols):
            for other in cols[i + 1:]:
                if col in df.columns and other in df.columns and df[col].equals(df[other]) and other != target:
                    duplicates.append(other)
        if duplicates:
            df = df.drop(columns=duplicates)
            log.append("Removed identical duplicate column(s): " + ", ".join(duplicates) + ".")
    if drop_constant:
        constants = [c for c in df.columns if c != target and df[c].nunique(dropna=False) <= 1]
        if constants:
            df = df.drop(columns=constants)
            log.append("Removed constant feature column(s): " + ", ".join(constants) + ".")
    if df[target].nunique(dropna=True) < 2:
        raise ValueError("The target column must contain at least two classes after cleaning.")
    if len(df) < 10:
        raise ValueError("Too few usable rows remain. Upload a dataset with at least 10 labeled rows.")
    log.append("Missing feature values are not filled in this table. They are imputed inside model pipelines using training data only.")
    return df, log


def make_model(model_name: str, numeric_cols: list[str], categorical_cols: list[str], scale_numeric: bool):
    numeric_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipe, categorical_cols))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    if model_name == "Gaussian Naive Bayes":
        estimator = GaussianNB()
    else:
        estimator = DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5, class_weight=None)
    return Pipeline([("preprocessing", preprocessor), ("classifier", estimator)])


def class_counts(y: pd.Series) -> pd.DataFrame:
    counts = y.value_counts(dropna=False).rename_axis("Class").reset_index(name="Count")
    counts["Percentage"] = (counts["Count"] / counts["Count"].sum() * 100).round(2)
    return counts


def metric_table(y_true, y_pred, model_name: str) -> dict[str, Any]:
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (weighted)": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall (weighted)": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1 (weighted)": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Precision (macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1 (macro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def plot_confusion(y_true, y_pred, labels, title):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=[str(x) for x in labels], yticklabels=[str(x) for x in labels], ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def make_prediction_form(model, feature_frame: pd.DataFrame, feature_cols: list[str], key_prefix: str):
    values = {}
    numeric_cols = feature_frame[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    with st.form(f"{key_prefix}_prediction_form"):
        st.caption("Enter a hypothetical record. Values must use the same meaning and units as the training dataset.")
        c1, c2 = st.columns(2)
        for i, col in enumerate(feature_cols):
            container = c1 if i % 2 == 0 else c2
            with container:
                if col in numeric_cols:
                    median = pd.to_numeric(feature_frame[col], errors="coerce").median()
                    default = float(median) if pd.notna(median) else 0.0
                    values[col] = st.number_input(str(col), value=default, key=f"{key_prefix}_{col}")
                else:
                    options = feature_frame[col].dropna().astype(str).value_counts().index.tolist()
                    if not options:
                        options = ["Unknown"]
                    values[col] = st.selectbox(str(col), options=options, key=f"{key_prefix}_{col}")
        submitted = st.form_submit_button("Predict class", type="primary")
    if submitted:
        sample = pd.DataFrame([values], columns=feature_cols)
        prediction = model.predict(sample)[0]
        st.success(f"Predicted class: **{prediction}**")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(sample)[0]
            probability_table = pd.DataFrame({"Class": model.classes_, "Estimated probability": probabilities})
            st.dataframe(probability_table, use_container_width=True, hide_index=True)
        st.warning("This is an educational model output, not a medical assessment or clinical recommendation.")


# --------------------------- APP HEADER ---------------------------
st.title("Hospital Re-admission Risk Classification")
st.caption("Fundamentals of Data Mining 1 | Dataset inspection • preprocessing • EDA • classification • evaluation")
st.warning("Academic demonstration only. The dataset is synthetic and the models are not clinically validated. Do not use this system for patient-care decisions.")

with st.sidebar:
    st.header("1. Upload dataset")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    st.caption("This app is designed to accept a CSV and let you select its target column. The hospital dataset is the primary demonstration dataset.")

if uploaded is None:
    st.info("Upload `hospital_operations_dataset.csv` to begin. You can also upload another labeled CSV to demonstrate the more general workflow.")
    st.markdown("**Expected workflow:** Upload → Inspect → Configure cleaning → Explore → Train/evaluate → Predict → Export.")
    st.stop()

try:
    df_raw = read_csv_upload(uploaded)
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

if df_raw.empty or len(df_raw.columns) < 2:
    st.error("The uploaded CSV is empty or has fewer than two columns.")
    st.stop()

# --------------------------- INSPECTION ---------------------------
st.header("2. Dataset inspection")
profile = profile_data(df_raw)
metrics = st.columns(4)
metrics[0].metric("Rows", f"{profile['rows']:,}")
metrics[1].metric("Columns", f"{profile['columns']:,}")
metrics[2].metric("Exact duplicate rows", f"{profile['duplicate_rows']:,}")
metrics[3].metric("Missing cells", f"{profile['missing_cells']:,}")
with st.expander("Preview uploaded data", expanded=True):
    st.dataframe(df_raw.head(20), use_container_width=True)
with st.expander("Data types and missing-value counts"):
    inspect = pd.DataFrame({"Data type": df_raw.dtypes.astype(str), "Missing values": df_raw.isna().sum(), "Unique values": df_raw.nunique(dropna=True)})
    st.dataframe(inspect, use_container_width=True)
    if not profile["missing_columns"].empty:
        st.bar_chart(profile["missing_columns"])
with st.expander("Potential redundancy and data-quality indicators"):
    st.write("**Identical columns:**", profile["duplicate_columns"] or "None detected")
    st.write("**Constant columns:**", profile["constant_columns"] or "None detected")
    st.write("**Possible date/time columns based on column names:**", detect_datetime_columns(df_raw) or "None detected")
    numeric_raw = df_raw.select_dtypes(include=[np.number])
    negative_counts = {c: int((numeric_raw[c] < 0).sum()) for c in numeric_raw.columns if (numeric_raw[c] < 0).any()}
    st.write("**Negative numeric values to review:**", negative_counts or "None detected")
    high_cardinality = [c for c in df_raw.columns if df_raw[c].nunique(dropna=True) > 0.5 * max(len(df_raw), 1)]
    st.write("**High-cardinality columns to review (possible identifiers or raw dates):**", high_cardinality or "None detected")
    st.caption("A unique identifier, a constant column, or a highly correlated feature may be redundant for prediction. The app does not automatically remove ID-like columns; review and select them below. Negative or unusual values are flags, not proof of an error.")

# --------------------------- CONFIGURE / PREPROCESS ---------------------------
st.header("3. Preprocessing configuration")
if TARGET_DEFAULT in df_raw.columns:
    default_target_index = list(df_raw.columns).index(TARGET_DEFAULT)
else:
    default_target_index = len(df_raw.columns) - 1

target = st.selectbox("Select the target column (the value you want the model to predict)", options=list(df_raw.columns), index=default_target_index)
possible_ids = [c for c in df_raw.columns if c != target and ("id" in str(c).lower() or df_raw[c].nunique(dropna=True) >= 0.95 * max(len(df_raw), 1))]
with st.expander("Choose cleaning actions", expanded=True):
    st.write("These actions affect the dataset itself. Uncertain values such as outliers are flagged, not silently deleted.")
    remove_duplicates = st.checkbox("Remove exact duplicate rows", value=True)
    normalize_text = st.checkbox("Trim extra spaces from text categories", value=True)
    drop_duplicate_columns = st.checkbox("Remove identical duplicate columns", value=True)
    drop_constant = st.checkbox("Remove constant feature columns", value=True)
    suggested_exclusions = list(dict.fromkeys(possible_ids + detect_datetime_columns(df_raw)))
    excluded = st.multiselect("Exclude columns from analysis/modeling (e.g. patient ID, raw date, leakage, irrelevant fields)", options=[c for c in df_raw.columns if c != target], default=suggested_exclusions)
    scale_numeric = st.checkbox("Standardize numerical features for Gaussian Naive Bayes", value=True)
    st.caption("Decision Trees do not require feature scaling. Scaling is included for Gaussian Naive Bayes only.")

try:
    df_clean, cleaning_log = clean_dataset(df_raw, remove_duplicates, normalize_text,
                                           drop_constant, drop_duplicate_columns,
                                           excluded, target)
except Exception as exc:
    st.error(f"Preprocessing cannot continue: {exc}")
    st.stop()

feature_cols = [c for c in df_clean.columns if c != target]
# Exclude date-like text columns by default because raw dates are not meaningful categories.
date_cols = [c for c in detect_datetime_columns(df_clean[feature_cols]) if c in feature_cols]
if date_cols:
    st.warning("Date/time-like columns detected. Select them for exclusion or transform them into useful calendar features before modeling: " + ", ".join(date_cols))

st.subheader("Cleaning report")
for line in cleaning_log:
    st.write("• " + line)
st.write(f"Rows after configured cleaning: **{len(df_clean):,}** | Features available: **{len(feature_cols):,}**")
with st.expander("Cleaned data preview"):
    st.dataframe(df_clean.head(20), use_container_width=True)
    st.download_button("Download cleaned dataset CSV", data=df_clean.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_dataset.csv", mime="text/csv",
                       key="download_cleaned_dataset_preview")

# Feature typing is configurable so users can correct pandas' automatic inference.
if not feature_cols:
    st.error("No feature columns remain after exclusions.")
    st.stop()

st.subheader("Feature type review")
num_inferred = df_clean[feature_cols].select_dtypes(include=[np.number, "bool"]).columns.tolist()
cat_inferred = [c for c in feature_cols if c not in num_inferred]
num_features = st.multiselect("Numerical features", options=feature_cols, default=num_inferred)
cat_features = [c for c in feature_cols if c not in num_features]
st.write("Categorical features (remaining columns):", ", ".join(cat_features) if cat_features else "None")

# Convert numeric choices robustly; nonnumeric entries become missing and are imputed in pipeline.
X = df_clean[feature_cols].copy()
for col in num_features:
    # Coerce to a plain NumPy float column so missing values are np.nan, never
    # pandas' nullable NA (which scikit-learn cannot use in boolean checks).
    X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
for col in cat_features:
    # Use plain object dtype with np.nan instead of pandas' nullable StringDtype.
    # scikit-learn cannot evaluate pd.NA in a boolean context, which raises
    # "boolean value of NA is ambiguous" during imputation/encoding.
    X[col] = X[col].astype("string").astype(object)
    X[col] = X[col].where(X[col].notna(), np.nan)
y = df_clean[target].copy()

# --------------------------- OUTLIER REVIEW ---------------------------
st.header("4. Outlier detection")
outlier_table = iqr_report(df_clean, num_features)
if outlier_table.empty:
    st.info("No numerical features selected, so IQR outlier detection is unavailable.")
else:
    st.dataframe(outlier_table, use_container_width=True, hide_index=True)
    st.caption("IQR flags values outside Q1 − 1.5×IQR and Q3 + 1.5×IQR. A flagged value is unusual relative to this dataset; it is not automatically an error. Review units and source meaning before changing it.")

# --------------------------- EDA ---------------------------
st.header("5. Exploratory data analysis")
eda_tab1, eda_tab2, eda_tab3 = st.tabs(["Target distribution", "Feature distributions", "Relationships"])
with eda_tab1:
    counts = class_counts(y)
    st.dataframe(counts, use_container_width=True, hide_index=True)
    st.bar_chart(counts.set_index("Class")["Count"])
    largest_share = counts["Percentage"].max()
    if largest_share >= 80:
        st.warning(f"Class imbalance detected: the largest class represents {largest_share:.1f}% of the dataset. Accuracy alone may be misleading.")
with eda_tab2:
    if num_features:
        selected_num = st.selectbox("Choose a numerical feature", options=num_features)
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(pd.to_numeric(df_clean[selected_num], errors="coerce").dropna(), kde=True, ax=ax)
        ax.set_title(f"Distribution of {selected_num}")
        st.pyplot(fig)
        plt.close(fig)
    if cat_features:
        selected_cat = st.selectbox("Choose a categorical feature", options=cat_features)
        vc = df_clean[selected_cat].astype("string").fillna("[Missing]").value_counts().head(20)
        st.bar_chart(vc)
with eda_tab3:
    if len(num_features) >= 2:
        corr = X[num_features].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(max(6, len(num_features) * 0.65), 5))
        sns.heatmap(corr, annot=len(num_features) <= 10, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Pearson correlation between numerical features")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Select at least two numerical features to display their Pearson correlation heatmap.")
    st.caption("Correlation measures linear association, not causation. It does not prove that one feature causes readmission.")
    if cat_features:
        st.markdown("**Chi-Square test: categorical feature vs target**")
        chi_rows = []
        for col in cat_features:
            contingency = pd.crosstab(df_clean[col].astype("string").fillna("[Missing]"), y)
            if contingency.shape[0] < 2 or contingency.shape[1] < 2:
                continue
            chi2, p_value, dof, expected = chi2_contingency(contingency)
            n = contingency.to_numpy().sum()
            denom = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
            cramers_v = float(np.sqrt(chi2 / (n * denom))) if denom > 0 and n > 0 else np.nan
            chi_rows.append({"Feature": col, "Chi-square": chi2, "Degrees of freedom": dof,
                             "p-value": p_value, "Cramer's V": cramers_v,
                             "Minimum expected count": float(np.min(expected))})
        if chi_rows:
            chi_df = pd.DataFrame(chi_rows).sort_values("p-value")
            st.dataframe(chi_df, use_container_width=True, hide_index=True)
            st.caption("A small p-value suggests an association in this dataset, not causation. Cramer's V describes association strength. Check expected cell counts; sparse categories can make the test unreliable.")
        else:
            st.info("No categorical feature had enough distinct values for a Chi-Square test.")

# --------------------------- MODEL TRAINING ---------------------------
st.header("6. Classification model development and evaluation")
col1, col2 = st.columns(2)
with col1:
    test_size = st.slider("Test set proportion", min_value=0.10, max_value=0.40, value=0.20, step=0.05)
with col2:
    selected_models = st.multiselect("Models to train", ["Gaussian Naive Bayes", "Decision Tree"], default=["Gaussian Naive Bayes", "Decision Tree"])

if not selected_models:
    st.warning("Select at least one model.")
    st.stop()

if len(X) < 10 or y.nunique() < 2:
    st.error("Not enough usable data or target classes to train a classifier.")
    st.stop()

# Split once so both models are evaluated on the exact same held-out records.
class_counts_raw = y.value_counts()
can_stratify = bool((class_counts_raw >= 2).all())
stratify_arg = y if can_stratify else None
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify_arg
    )
except ValueError as exc:
    st.error(f"Unable to split dataset: {exc}")
    st.stop()

if not can_stratify:
    st.warning("At least one class has fewer than two records. A stratified split is not possible; evaluation may be unreliable.")

if st.button("Train and evaluate selected models", type="primary"):
    trained = {}
    predictions = {}
    results = []
    labels = list(pd.unique(y))
    for model_name in selected_models:
        model = make_model(model_name, num_features, cat_features, scale_numeric=(scale_numeric and model_name == "Gaussian Naive Bayes"))
        try:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            trained[model_name] = model
            predictions[model_name] = pred
            results.append(metric_table(y_test, pred, model_name))
        except Exception as exc:
            st.error(f"{model_name} failed: {exc}")
    if trained:
        st.session_state["trained_models"] = trained
        st.session_state["model_features"] = feature_cols
        st.session_state["model_feature_frame"] = X.copy()
        st.session_state["model_target"] = target
        st.session_state["model_labels"] = labels
        st.session_state["model_results"] = pd.DataFrame(results)
        st.session_state["model_predictions"] = predictions
        st.session_state["model_y_test"] = y_test
        st.session_state["model_X_test"] = X_test
        st.session_state["model_y_train"] = y_train
        st.success("Training and evaluation completed. Results are displayed below.")

if "model_results" in st.session_state and st.session_state.get("model_target") == target:
    results_df = st.session_state["model_results"]
    st.subheader("Model comparison")
    st.dataframe(results_df.style.format({c: "{:.3f}" for c in results_df.select_dtypes(include=[np.number]).columns}), use_container_width=True, hide_index=True)
    st.bar_chart(results_df.set_index("Model")[["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]])
    baseline = st.session_state["model_y_test"].value_counts(normalize=True).max()
    st.info(f"Majority-class baseline accuracy on this test split: **{baseline:.3f}**. Compare each model against this baseline; a model can have high accuracy while failing to identify the minority class.")
    for model_name, pred in st.session_state["model_predictions"].items():
        with st.expander(f"{model_name} — detailed evaluation", expanded=True):
            c1, c2 = st.columns([1, 1])
            with c1:
                st.pyplot(plot_confusion(st.session_state["model_y_test"], pred,
                                          st.session_state["model_labels"], f"{model_name}: confusion matrix"))
                plt.close("all")
            with c2:
                report = classification_report(st.session_state["model_y_test"], pred, output_dict=True, zero_division=0)
                st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
            st.caption("Precision: of predicted members of a class, how many were correct. Recall: of actual members of a class, how many were found. F1: harmonic mean of precision and recall. The confusion matrix shows correct and incorrect predictions by class.")

# --------------------------- PREDICTION ---------------------------
st.header("7. Individual record prediction")
if "trained_models" not in st.session_state or st.session_state.get("model_target") != target:
    st.info("Train at least one model above before using the prediction form.")
else:
    model_names = list(st.session_state["trained_models"].keys())
    chosen_model = st.selectbox("Choose a trained model", options=model_names, key="prediction_model_choice")
    make_prediction_form(st.session_state["trained_models"][chosen_model],
                         st.session_state["model_feature_frame"],
                         st.session_state["model_features"], "patient_prediction")

# --------------------------- EXPORT ---------------------------
st.header("8. Export results")
if "trained_models" in st.session_state and st.session_state.get("model_target") == target:
    export_col1, export_col2 = st.columns(2)
    with export_col1:
        st.download_button("Download model metrics CSV",
                           data=st.session_state["model_results"].to_csv(index=False).encode("utf-8"),
                           file_name="model_metrics.csv", mime="text/csv",
                           key="download_model_metrics")
    with export_col2:
        st.download_button("Download cleaned dataset CSV",
                           data=df_clean.to_csv(index=False).encode("utf-8"),
                           file_name="cleaned_dataset.csv", mime="text/csv",
                           key="download_cleaned_dataset_export")
    model_bytes = io.BytesIO()
    joblib.dump(st.session_state["trained_models"], model_bytes)
    st.download_button("Download trained models (joblib)", data=model_bytes.getvalue(),
                       file_name="trained_classification_models.joblib", mime="application/octet-stream",
                       key="download_trained_models")
else:
    st.caption("Train a model to enable model and evaluation exports. The cleaned dataset can be downloaded in the preprocessing section.")

st.divider()
st.caption("Project limitation: results depend on the uploaded dataset, target-label quality, feature availability, and selected preprocessing. For the supplied synthetic hospital dataset, unknown label-generation rules and lack of clinical validation prevent real-world medical interpretation.")
