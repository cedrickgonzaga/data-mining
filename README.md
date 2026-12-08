# Hospital Readmission Classification — Streamlit App

Academic data-mining demonstration for the project **Hospital Re-admission Risk Classification Using Patient Records**.

> The supplied dataset is synthetic and the models are not clinically validated. This app must not be used for patient-care decisions.

## 1. Requirements

- Python 3.10 or newer recommended
- A CSV dataset with at least two columns and a labeled target column
- Internet is not required after packages are installed

## 2. Setup on Arch Linux / Linux

```bash
cd hospital_readmission_streamlit
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

## 3. Setup on Windows PowerShell

```powershell
cd hospital_readmission_streamlit
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks environment activation, run this in that PowerShell window, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 4. Using the app

1. Upload `hospital_operations_dataset.csv` in the sidebar.
2. Inspect rows, columns, data types, missing values, and duplicate rows.
3. Select the target column. The app defaults to `Readmission_Within_30_Days` when that column exists.
4. Review cleaning actions and exclude identifiers such as `Patient_ID`.
5. Review feature types. Numerical features are inferred; correct them if necessary.
6. Inspect IQR outlier flags. They are not automatically deleted.
7. Explore the target distribution, feature distributions, and Pearson correlations.
8. Train Gaussian Naive Bayes and/or Decision Tree.
9. Compare accuracy, precision, recall, F1, confusion matrices, and class reports.
10. Use the individual prediction form and export the cleaned dataset, metrics, and model files.

## 5. Important design decisions

- Exact duplicate rows can be removed using the checkbox.
- Feature text whitespace can be trimmed; feature capitalization is preserved so category values are not silently merged.
- Target labels are normalized separately: surrounding whitespace and capitalization are ignored, and `Yes`/`No` variants are mapped to two canonical classes. Rows with missing or unrecognized target labels are removed because supervised classification requires a known answer.
- Missing feature values are imputed inside scikit-learn pipelines. Imputers are fitted on the training split only to avoid data leakage.
- Categorical features are imputed using the most frequent value and one-hot encoded.
- Numerical features are imputed using the median. StandardScaler is enabled for Gaussian Naive Bayes and is not applied to Decision Trees.
- IQR outliers are reported for investigation, not automatically deleted.
- Patient IDs and other irrelevant/leakage columns should be excluded by the user.
- Both models use the same train/test split for a fairer comparison.
- The app reports macro and weighted metrics because class imbalance can make accuracy misleading.

## 6. Known limitations

- This is a general-purpose **CSV classification demonstration**, not a universal automatic data-cleaning product. A human must choose the correct target, review feature types, and decide which columns to exclude.
- It does not infer the meaning or units of suspicious values. For example, an oxygen-use value of 999 must be checked against the dataset documentation.
- Raw date/time fields should be transformed into meaningful features (such as month or day of week) or excluded before training. The app warns about date-like columns but does not invent date transformations.
- Gaussian Naive Bayes and Decision Tree are classroom baseline models, not necessarily the best-performing algorithms.
- The app does not perform external clinical validation, temporal validation, calibration, or fairness assessment.
- The prediction form uses the same feature values and units as the uploaded training data. It is only a demonstration.

## 7. Suggested presentation sequence

1. Dataset upload and description.
2. Dataset inspection: dimensions, missing values, duplicates, data types.
3. Cleaning decisions and their reasons.
4. Outlier review: explain why flags are investigated rather than automatically deleted.
5. EDA: target imbalance, numerical/categorical distributions, correlations.
6. Classification: explain train/test split, encoding, imputation, scaling, and both algorithms.
7. Evaluation: compare the models using class-wise metrics and confusion matrices; compare with majority-class baseline.
8. Limitations: synthetic dataset, unknown target-label generation, and no clinical validity.
