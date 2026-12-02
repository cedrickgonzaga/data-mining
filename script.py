"""
Hospital Re-admission Risk Classification Using Patient Records
Fundamentals of Data Mining 1

Place hospital_operations_dataset.csv in the same folder as this script.
Run: python hospital_readmission_project.py

The script:
1. Loads and inspects the raw dataset.
2. Cleans exact duplicates and inconsistent category formatting.
3. Parses visit dates and derives calendar features.
4. Produces EDA charts, IQR summaries, Pearson correlations, and Chi-Square tests.
5. Splits the data and trains Gaussian Naive Bayes and Decision Tree pipelines.
6. Evaluates both classifiers and saves reports, charts, and trained models.

Important:
- The dataset is synthetic. Results are a classroom demonstration, not clinical evidence.
- Unusual values are flagged for review, not automatically deleted.
- No cleaned CSV is exported unless EXPORT_CLEANED_CSV is changed to True.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# 0. PROJECT SETTINGS
# ============================================================

DATA_FILE = Path("hospital_operations_dataset.csv")
OUTPUT_DIR = Path("project_outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Leave False during normal development.
EXPORT_CLEANED_CSV = False

# Save trained models after fitting.
SAVE_MODELS = True

TARGET = "Readmission_Within_30_Days"
ID_COLUMN = "Patient_ID"

for folder in [OUTPUT_DIR, FIGURE_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ============================================================
# 1. LOAD DATASET
# ============================================================

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_FILE}. Put the CSV in the same folder "
        "as this Python script, or update DATA_FILE."
    )

df_raw = pd.read_csv(DATA_FILE)
df_clean = df_raw.copy(deep=True)

print("\n========== DATASET LOADED ==========")
print("File:", DATA_FILE.resolve())
print("Original shape:", df_raw.shape)
print("\nFirst five records:")
print(df_raw.head())

print("\nData types:")
print(df_raw.dtypes)

print("\nMissing values:")
print(df_raw.isna().sum())

print("\nExact duplicate rows:", df_raw.duplicated().sum())

print("\nNumerical summary:")
print(df_raw.describe())


# Save initial inspection outputs for documentation.
df_raw.head().to_csv(OUTPUT_DIR / "initial_five_records.csv", index=False)
df_raw.dtypes.astype(str).rename("data_type").to_csv(
    OUTPUT_DIR / "initial_data_types.csv"
)
df_raw.isna().sum().rename("missing_count").to_csv(
    OUTPUT_DIR / "initial_missing_values.csv"
)
df_raw.describe(include="all").to_csv(
    OUTPUT_DIR / "initial_summary_statistics.csv"
)


# ============================================================
# 2. DATA CLEANING
# ============================================================

required_columns = [
    "Age",
    "Gender",
    "Disease",
    "Severity",
    "Admission_Type",
    "Length_of_Stay",
    "Bed_Required",
    "ICU_Required",
    "Oxygen_Required",
    "Ventilator_Required",
    "Total_Beds_Available",
    "Beds_Occupied",
    "ICU_Beds_Available",
    "ICU_Beds_Occupied",
    "Oxygen_Units_Used",
    "Visit_Date",
    "Month",
    "Season",
    "Day_of_Week",
    "Department",
    TARGET,
]

missing_columns = [col for col in required_columns if col not in df_clean.columns]
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")

# 2.1 Remove exact duplicate rows.
duplicates_before = int(df_clean.duplicated().sum())
df_clean = df_clean.drop_duplicates().copy()

print("\n========== DUPLICATE REMOVAL ==========")
print("Duplicate rows removed:", duplicates_before)
print("Shape after duplicate removal:", df_clean.shape)

# 2.2 Standardize text formatting.
# casefold() makes capitalization consistent; strip() removes outside spaces.
categorical_columns_to_standardize = [
    "Gender",
    "Disease",
    "Severity",
    "Admission_Type",
    "Bed_Required",
    "ICU_Required",
    "Oxygen_Required",
    "Ventilator_Required",
    "Season",
    "Day_of_Week",
    "Department",
]

for column in categorical_columns_to_standardize:
    df_clean[column] = (
        df_clean[column]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

# Normalize the target separately so it can be mapped reliably.
target_text = (
    df_clean[TARGET]
    .astype("string")
    .str.strip()
    .str.casefold()
)

target_mapping = {"no": 0, "yes": 1}
df_clean[TARGET] = target_text.map(target_mapping)

unrecognized_target_values = sorted(
    target_text[target_text.notna() & df_clean[TARGET].isna()]
    .dropna()
    .unique()
    .tolist()
)

if unrecognized_target_values:
    print("\nUnrecognized target labels:", unrecognized_target_values)

# Rows with missing or unrecognized target labels cannot be used for supervised
# classification because their correct answer is unknown.
missing_target_count = int(df_clean[TARGET].isna().sum())
if missing_target_count:
    print("Rows removed due to missing/unrecognized target:", missing_target_count)
    df_clean = df_clean.dropna(subset=[TARGET]).copy()

df_clean[TARGET] = df_clean[TARGET].astype(int)

print("\nTarget distribution after label normalization:")
print(df_clean[TARGET].value_counts().sort_index())


# 2.3 Parse dates using explicit formats.
# Slash-formatted dates are interpreted as month/day/year, e.g. 9/13/2024.
date_text = df_clean["Visit_Date"].astype("string").str.strip()
parsed_dates = pd.Series(pd.NaT, index=df_clean.index, dtype="datetime64[ns]")

date_formats = [
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%m-%d-%Y",
    "%d/%m/%Y",
]

for date_format in date_formats:
    still_missing = parsed_dates.isna() & date_text.notna()
    if still_missing.any():
        parsed_dates.loc[still_missing] = pd.to_datetime(
            date_text.loc[still_missing],
            format=date_format,
            errors="coerce",
        )

df_clean["Visit_Date"] = parsed_dates
unparsed_date_count = int(df_clean["Visit_Date"].isna().sum())

print("\nUnparsed/missing visit dates:", unparsed_date_count)

# Derive calendar features from successfully parsed dates.
valid_dates = df_clean["Visit_Date"].notna()
df_clean.loc[valid_dates, "Month"] = (
    df_clean.loc[valid_dates, "Visit_Date"].dt.month
)
df_clean.loc[valid_dates, "Day_of_Week"] = (
    df_clean.loc[valid_dates, "Visit_Date"].dt.day_name().str.casefold()
)

# Season is not used in the model because its definition is not documented
# and it overlaps with Month. Visit_Date is also excluded after deriving
# Month and Day_of_Week.
df_clean = df_clean.drop(columns=["Visit_Date", "Season"])

# Month is a calendar category, not a continuous measurement.
df_clean["Month"] = df_clean["Month"].astype("Int64").astype("string")

# Remove identifier from the modelling dataset.
if ID_COLUMN in df_clean.columns:
    df_clean = df_clean.drop(columns=[ID_COLUMN])

print("\n========== CLEANING SUMMARY ==========")
print("Cleaned shape:", df_clean.shape)
print("Remaining missing values:")
print(df_clean.isna().sum())
print("Total remaining missing cells:", int(df_clean.isna().sum().sum()))


# 2.4 Outlier review: identify, report, and retain unusual values.
# IQR is used as a screening method only. It does not prove a value is invalid.
numeric_columns_for_review = [
    "Age",
    "Length_of_Stay",
    "Total_Beds_Available",
    "Beds_Occupied",
    "ICU_Beds_Available",
    "ICU_Beds_Occupied",
    "Oxygen_Units_Used",
]

outlier_rows = []

for column in numeric_columns_for_review:
    values = pd.to_numeric(df_clean[column], errors="coerce").dropna()

    if values.empty:
        continue

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (values < lower_bound) | (values > upper_bound)

    outlier_rows.append(
        {
            "feature": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": int(outlier_mask.sum()),
            "minimum": values.min(),
            "maximum": values.max(),
        }
    )

outlier_summary = pd.DataFrame(outlier_rows)
outlier_summary.to_csv(OUTPUT_DIR / "iqr_outlier_review.csv", index=False)

print("\nIQR outlier review (values are retained):")
print(outlier_summary.to_string(index=False))


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 3.1 Target distribution.
target_counts = df_clean[TARGET].value_counts().reindex([0, 1], fill_value=0)
target_counts.index = ["No readmission", "Readmission"]

plt.figure(figsize=(7, 5))
sns.barplot(x=target_counts.index, y=target_counts.values)
plt.title("Distribution of 30-Day Readmission")
plt.xlabel("Target class")
plt.ylabel("Number of records")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "target_distribution.png", dpi=300)
plt.close()

print("\nTarget distribution:")
print(target_counts)

# 3.2 Numerical feature distributions.
numeric_eda_columns = [
    "Age",
    "Length_of_Stay",
    "Total_Beds_Available",
    "Beds_Occupied",
    "ICU_Beds_Available",
    "ICU_Beds_Occupied",
    "Oxygen_Units_Used",
]

df_clean[numeric_eda_columns].hist(
    figsize=(14, 10),
    bins=20,
    edgecolor="black",
)
plt.suptitle("Numerical Feature Distributions")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "numerical_histograms.png", dpi=300)
plt.close()

# 3.3 Numerical boxplots for visual outlier investigation.
fig, axes = plt.subplots(4, 2, figsize=(13, 14))
axes = axes.flatten()

for index, column in enumerate(numeric_eda_columns):
    sns.boxplot(y=df_clean[column], ax=axes[index])
    axes[index].set_title(f"Boxplot: {column}")
    axes[index].set_ylabel(column)

for index in range(len(numeric_eda_columns), len(axes)):
    fig.delaxes(axes[index])

plt.tight_layout()
plt.savefig(FIGURE_DIR / "numerical_boxplots.png", dpi=300)
plt.close()

# 3.4 Categorical feature distributions.
categorical_eda_columns = [
    "Gender",
    "Disease",
    "Severity",
    "Admission_Type",
    "Department",
]

for column in categorical_eda_columns:
    counts = (
        df_clean[column]
        .fillna("missing")
        .value_counts()
        .head(12)
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(x=counts.values, y=counts.index)
    plt.title(f"Category Distribution: {column}")
    plt.xlabel("Number of records")
    plt.ylabel(column)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"category_{column.lower()}.png", dpi=300)
    plt.close()

# Save descriptive summaries.
df_clean[numeric_eda_columns].describe().to_csv(
    OUTPUT_DIR / "numerical_eda_summary.csv"
)

for column in categorical_eda_columns:
    df_clean[column].value_counts(dropna=False).rename(
        "count"
    ).to_csv(OUTPUT_DIR / f"category_counts_{column.lower()}.csv")


# ============================================================
# 4. CORRELATION AND ASSOCIATION ANALYSIS
# ============================================================

print("\n========== CORRELATION AND ASSOCIATION ANALYSIS ==========")

# 4.1 Pearson correlation for numerical variables.
# The binary target is included as 0/1 for exploratory association.
correlation_data = df_clean[numeric_eda_columns + [TARGET]].apply(
    pd.to_numeric, errors="coerce"
)
pearson_correlation = correlation_data.corr(method="pearson")

pearson_correlation.to_csv(OUTPUT_DIR / "pearson_correlation.csv")

plt.figure(figsize=(11, 8))
sns.heatmap(
    pearson_correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
)
plt.title("Pearson Correlation Matrix")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "pearson_correlation_heatmap.png", dpi=300)
plt.close()

print("\nPearson correlations with readmission target:")
print(
    pearson_correlation[TARGET]
    .drop(TARGET)
    .sort_values(key=lambda series: series.abs(), ascending=False)
)

# 4.2 Chi-Square tests for categorical variables against the target.
# Cramer's V is included as a descriptive measure of association strength.
chi_square_columns = [
    "Gender",
    "Disease",
    "Severity",
    "Admission_Type",
    "Bed_Required",
    "ICU_Required",
    "Oxygen_Required",
    "Ventilator_Required",
    "Month",
    "Day_of_Week",
    "Department",
]

chi_square_results = []

for column in chi_square_columns:
    contingency_table = pd.crosstab(
        df_clean[column].fillna("missing"),
        df_clean[TARGET],
    )

    if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
        continue

    chi2, p_value, degrees_freedom, expected = chi2_contingency(
        contingency_table
    )

    total = contingency_table.to_numpy().sum()
    rows, cols = contingency_table.shape
    denominator = total * min(rows - 1, cols - 1)
    cramers_v = np.sqrt(chi2 / denominator) if denominator > 0 else np.nan

    chi_square_results.append(
        {
            "feature": column,
            "chi2": chi2,
            "degrees_of_freedom": degrees_freedom,
            "p_value": p_value,
            "cramers_v": cramers_v,
            "minimum_expected_frequency": float(np.min(expected)),
            "expected_cells_below_5": int((expected < 5).sum()),
            "total_cells": int(expected.size),
        }
    )

chi_square_results = pd.DataFrame(chi_square_results)

if not chi_square_results.empty:
    chi_square_results = chi_square_results.sort_values("p_value")
    chi_square_results.to_csv(
        OUTPUT_DIR / "chi_square_results.csv", index=False
    )
    print("\nChi-Square results:")
    print(chi_square_results.to_string(index=False))
else:
    print("No categorical columns were suitable for Chi-Square testing.")

print(
    "\nInterpretation caution: a small p-value suggests an association in this "
    "dataset, not causation. Check expected cell frequencies; sparse categories "
    "can make the Chi-Square approximation unreliable. These tests are exploratory."
)


# ============================================================
# 5. FEATURE IDENTIFICATION AND TARGET PREPARATION
# ============================================================

print("\n========== FEATURE IDENTIFICATION ==========")

# Prediction point assumed: at discharge.
# Length of stay and hospital resource-use values are assumed to be known then.
# If the intended prediction point changes to admission, reconsider these features.

numerical_features = [
    "Age",
    "Length_of_Stay",
    "Total_Beds_Available",
    "Beds_Occupied",
    "ICU_Beds_Available",
    "ICU_Beds_Occupied",
    "Oxygen_Units_Used",
]

nominal_features = [
    "Gender",
    "Disease",
    "Admission_Type",
    "Bed_Required",
    "ICU_Required",
    "Oxygen_Required",
    "Ventilator_Required",
    "Month",
    "Day_of_Week",
    "Department",
]

ordinal_features = ["Severity"]
severity_order = ["mild", "moderate", "severe", "critical"]

feature_columns = numerical_features + nominal_features + ordinal_features

# Confirm that the expected severity labels are present.
observed_severity = set(
    df_clean["Severity"].dropna().astype(str).str.casefold().unique()
)
unexpected_severity = observed_severity - set(severity_order)

if unexpected_severity:
    print(
        "\nSeverity labels not in the predefined order:",
        sorted(unexpected_severity),
    )
    print(
        "They will be encoded as unknown (-1). Review whether the severity "
        "ordering should be updated."
    )

X = df_clean[feature_columns].copy()
y = df_clean[TARGET].astype(int).copy()

# Ensure missing values remain missing for the training-only imputers.
for column in nominal_features + ordinal_features:
    X[column] = X[column].astype(object)
    X[column] = X[column].where(pd.notna(X[column]), np.nan)

print("Feature matrix shape:", X.shape)
print("Target distribution:")
print(y.value_counts().sort_index())

if y.nunique() != 2:
    raise ValueError(
        "The target must contain both classes (0 = No, 1 = Yes) "
        "for binary classification."
    )


# ============================================================
# 6. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\n========== TRAIN-TEST SPLIT ==========")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target distribution:")
print(y_train.value_counts(normalize=True).sort_index())
print("Testing target distribution:")
print(y_test.value_counts(normalize=True).sort_index())


# ============================================================
# 7. PREPROCESSING PIPELINES
# ============================================================

def build_preprocessor(scale_numerical=False):
    """Build preprocessing that is fitted only on the training partition."""

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale_numerical:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[severity_order],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numerical_features),
            ("nominal", nominal_pipeline, nominal_features),
            ("ordinal", ordinal_pipeline, ordinal_features),
        ],
        remainder="drop",
    )


# GaussianNB is used as a baseline. Standard scaling is included for its
# numerical inputs. Decision Trees do not require feature scaling.
naive_bayes_pipeline = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor(scale_numerical=True)),
        ("classifier", GaussianNB()),
    ]
)

decision_tree_pipeline = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor(scale_numerical=False)),
        (
            "classifier",
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=5,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)


# ============================================================
# 8. MODEL TRAINING AND EVALUATION
# ============================================================

models = {
    "Gaussian Naive Bayes": naive_bayes_pipeline,
    "Decision Tree": decision_tree_pipeline,
}

evaluation_rows = []
predictions_by_model = {}

for model_name, model in models.items():
    print(f"\n========== {model_name.upper()} ==========")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    predictions_by_model[model_name] = predictions

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    evaluation_rows.append(
        {
            "model": model_name,
            "accuracy": accuracy,
            "precision_readmission": precision,
            "recall_readmission": recall,
            "f1_readmission": f1,
        }
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No readmission", "Readmission"],
        zero_division=0,
    )
    print("\nClassification report:")
    print(report)

    report_path = OUTPUT_DIR / (
        model_name.lower().replace(" ", "_") + "_classification_report.txt"
    )
    report_path.write_text(report, encoding="utf-8")

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"],
    )
    matrix_df.to_csv(
        OUTPUT_DIR / (
            model_name.lower().replace(" ", "_") + "_confusion_matrix.csv"
        )
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted No", "Predicted Yes"],
        yticklabels=["Actual No", "Actual Yes"],
    )
    plt.title(f"Confusion Matrix: {model_name}")
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / (
            model_name.lower().replace(" ", "_") + "_confusion_matrix.png"
        ),
        dpi=300,
    )
    plt.close()

    if SAVE_MODELS:
        joblib.dump(
            model,
            MODEL_DIR / (
                model_name.lower().replace(" ", "_") + "_model.joblib"
            ),
        )


# Save and display model comparison.
results = pd.DataFrame(evaluation_rows).sort_values(
    by="f1_readmission", ascending=False
)
results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

print("\n========== MODEL COMPARISON ==========")
print(results.to_string(index=False))

# Comparison chart.
plot_results = results.melt(
    id_vars="model",
    value_vars=[
        "accuracy",
        "precision_readmission",
        "recall_readmission",
        "f1_readmission",
    ],
    var_name="metric",
    value_name="score",
)

plt.figure(figsize=(11, 6))
sns.barplot(data=plot_results, x="metric", y="score", hue="model")
plt.ylim(0, 1)
plt.title("Model Performance Comparison")
plt.xlabel("Evaluation metric")
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "model_performance_comparison.png", dpi=300)
plt.close()


# # ============================================================
# # 9. OPTIONAL CLEANED DATA EXPORT
# # ============================================================

# if EXPORT_CLEANED_CSV:
#     cleaned_output = OUTPUT_DIR / "hospital_operations_cleaned.csv"
#     df_clean.to_csv(cleaned_output, index=False)
#     print("\nCleaned dataset exported to:", cleaned_output.resolve())
# else:
#     print(
#         "\nCleaned CSV export skipped. Set EXPORT_CLEANED_CSV = True "
#         "near the top of the script if you need it."
#     )


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n========== PROJECT RUN COMPLETED ==========")
print("Original dataset shape:", df_raw.shape)
print("Cleaned dataset shape:", df_clean.shape)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Output folder:", OUTPUT_DIR.resolve())
print("Figures folder:", FIGURE_DIR.resolve())
print("Models folder:", MODEL_DIR.resolve())

# print(
#     "\nReminder: interpret all findings in the context of a synthetic dataset. "
#     "Statistical association does not establish causation, and test-set scores "
#     "do not demonstrate clinical usefulness."
# # )
