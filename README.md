# Breast Cancer Diagnosis Classifier

An end-to-end, explainable Machine Learning web application that predicts whether a breast tumor is **Benign (B)** or **Malignant (M)** using a tuned **Support Vector Machine (SVM)** pipeline and **SHAP (SHapley Additive exPlanations)** interpretability.

> **Educational & Research Disclaimer:** This application is an experimental machine learning project created for educational and internship purposes only. It is **NOT** a medical diagnostic device, has not been clinically validated, and its predictions must **never** replace professional medical advice, diagnosis, or treatment from a qualified healthcare provider.

---

## 1. Project Introduction

Machine learning models in healthcare often achieve high accuracy but fail to explain *why* they make a prediction. This project bridges that gap by pairing a calibrated, leakage-free **RBF-kernel SVM pipeline** with genuine **SHAP `KernelExplainer`** explanations inside a modern, interactive **Streamlit** dashboard.

### Key Highlights
- **Real Dataset:** Wisconsin Breast Cancer Diagnostic dataset (569 tumor biopsies, 30 numerical features).
- **Zero Data Leakage:** Median imputer, `StandardScaler`, and `SVC` live inside a single Scikit-learn `Pipeline` tuned with 5-fold `StratifiedKFold` `GridSearchCV`.
- **Genuine Explainability:** Real SHAP `KernelExplainer` global beeswarm plots, top-10 feature importance rankings, and live per-patient waterfall explanations.
- **Interactive 9-Page Healthcare Analytics Dashboard:** Premium deep-navy & teal SaaS interface with smooth cards, custom medical AI hero illustration, sample presets, strict validation, and responsive layout.
- **Anonymous Prediction History & Vector PDF Reports:** Save anonymous local prediction logs, export CSVs, and download full ReportLab PDF reports containing probabilities, embedded SHAP charts, all 30 input values, model metrics, and educational disclaimer.
- **Tested & Reproducible:** Automated `pytest` test suite covering preprocessing, validation, saved model integrity, live predictions, history CRUD, and PDF generation.

---

## 2. Problem Statement

Given 30 numerical measurements extracted from digitized fine needle aspirate (FNA) images of a breast mass, build a reliable binary classifier that distinguishes:
- **Benign (0 / B):** Non-cancerous tumor
- **Malignant (1 / M):** Cancerous tumor

while clearly showing which features influenced each individual prediction.

---

## 3. Project Objectives

1. Inspect, clean, and analyze the actual Wisconsin Breast Cancer Diagnostic dataset.
2. Build a leakage-free preprocessing and SVM training pipeline using Scikit-learn.
3. Tune SVM hyperparameters (`kernel`, `C`, `gamma`, `degree`) via stratified cross-validation.
4. Evaluate performance honestly on unseen held-out test data using clinically meaningful metrics.
5. Generate genuine global and local SHAP explanations from the trained model.
6. Deploy a polished, responsive Streamlit web dashboard with input validation and automated tests.

---

## 4. Dataset Description

- **Official UCI Source:** [Breast Cancer Wisconsin (Diagnostic) — UCI #17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- **Built-in Loader:** `sklearn.datasets.load_breast_cancer` (with automatic support for local raw `data/wdbc.data` if added).
- **Samples:** `569` biopsies (`357` Benign / 62.74%, `212` Malignant / 37.26%)
- **Features:** `30` real-valued features (`0` missing values, `0` duplicate rows)
  - **10 Mean features:** radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension
  - **10 Standard Error (`error`) features**
  - **10 Worst (mean of 3 largest values) features**

### Target Encoding Convention
For medical clarity, labels are explicitly remapped from Scikit-learn's default (`0 = malignant, 1 = benign`) to:

| Encoded Class | Diagnosis | Short Code | Samples |
| :---: | :---: | :---: | :---: |
| `0` | Benign | B | 357 (62.7%) |
| `1` | Malignant (Positive Class) | M | 212 (37.3%) |

This ensures **Recall (Sensitivity)** measures how accurately the model detects **Malignant (cancerous)** tumors, and **positive SHAP values** push predictions toward **Malignant**.

---

## 5. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| Language | Python 3.10+ (built & tested on Python 3.13) |
| Machine Learning | Scikit-learn (`Pipeline`, `SimpleImputer`, `StandardScaler`, `SVC`, `GridSearchCV`), NumPy, Pandas, SciPy |
| Explainable AI | SHAP (`KernelExplainer`, beeswarm summary, bar importance, waterfall plots) |
| Visualization | Plotly (interactive dashboard charts), Matplotlib, Seaborn |
| Frontend | Streamlit multipage web application |
| Serialization, PDF & Testing | Joblib, ReportLab, Pytest, Jupyter Notebooks (`nbformat`) |

---

## 6. Project Folder Structure

```text
Breast_Cancer_Diagnosis_Classifier/
├── app.py                              # Main Streamlit entry point (st.navigation)
├── config.py                           # Central paths, feature order, hyperparams, colors
├── requirements.txt                    # Compatible library versions
├── README.md                           # Project documentation (this file)
├── .gitignore
├── .streamlit/
│   └── config.toml                     # Clinical Precision theme configuration
├── data/
│   ├── README.md
│   └── breast_cancer_wisconsin.csv     # Saved snapshot created during training
├── models/
│   ├── breast_cancer_svm.pkl           # Complete fitted Pipeline (Imputer + Scaler + SVC)
│   ├── feature_stats.json              # Feature bounds & summary stats for validation
│   └── shap_artifacts.pkl              # Background set, test sample & real SHAP values
├── notebooks/
│   ├── exploratory_data_analysis.ipynb
│   └── model_training.ipynb
├── pages/
│   ├── 0_Login.py                      # Login, Registration & labeled Demo User account
│   ├── 1_Home.py                       # Premium healthcare landing page & top header nav
│   ├── 2_How_to_Use.py                 # 6-step guide & plain-English 30-input dictionary
│   ├── 3_Check_Your_Result.py          # Blank validated form (no fake prefilled values)
│   ├── 4_Prediction_Result.py          # Clear Benign/Malignant result, limits & PDF download
│   ├── 5_Why_This_Result.py            # Plain-English real SHAP explanation & chart
│   ├── 6_My_Prediction_History.py      # Account-protected private report history
│   ├── 7_Help_and_FAQ.py               # Simple answers to common user questions
│   ├── 8_About.py                      # Brief purpose, limitations & medical disclaimer
│   ├── dev_1_Dataset_Explorer.py       # Optional Admin/Developer tool (toggle in sidebar)
│   ├── dev_2_Data_Visualization.py     # Optional Admin/Developer tool (toggle in sidebar)
│   └── dev_3_Model_Performance.py      # Optional Admin/Developer tool (toggle in sidebar)
├── src/
│   ├── __init__.py
│   ├── auth.py                         # Salted PBKDF2-SHA256 auth + seeded Demo User
│   ├── data_loader.py                  # Dataset loading, inspection & label remapping
│   ├── preprocessing.py                # Cleaning, stratified split & SVM Pipeline builder
│   ├── train_model.py                  # GridSearchCV training, evaluation, SHAP & PNG export
│   ├── evaluate_model.py               # Metrics, curves & report persistence
│   ├── prediction.py                   # Reusable validated inference + live SHAP helper
│   ├── shap_explainer.py               # SHAP KernelExplainer computation & narrative builder
│   ├── history_manager.py              # Anonymous local JSON prediction history manager
│   └── report_generator.py             # Vector PDF report generator (ReportLab + Matplotlib)
├── utils/
│   ├── __init__.py
│   ├── ui.py                           # Shared CSS, KPI cards, disclaimer & Streamlit cache
│   ├── validation.py                   # Strict 30-feature input validation
│   └── visualization.py                # Plotly & Matplotlib/Seaborn chart builders
├── reports/
│   ├── model_metrics.json              # Exact test evaluation metrics & curves
│   └── classification_report.txt       # Formatted classification report
├── assets/
│   └── images/                         # Exported high-res EDA, eval & SHAP PNG plots
└── tests/
    ├── test_preprocessing.py
    ├── test_model.py
    ├── test_prediction.py
    └── test_history_and_pdf.py
```

---

## 7. Data Preprocessing Pipeline

1. Load actual Wisconsin Breast Cancer Diagnostic data (`569 × 30`).
2. Inspect rows, columns, missing values (`0`), and duplicate records (`0`).
3. Remove any non-predictive ID columns (`id`, etc.) when present.
4. Enforce canonical 30-feature column ordering shared identically across training and prediction.
5. Remap diagnosis labels so `Benign = 0` and `Malignant = 1`.
6. Perform a **stratified 80/20 train-test split** (`455` train / `114` test, `random_state=42`).
7. Wrap `SimpleImputer(strategy="median")` → `StandardScaler()` → `SVC(probability=True)` inside a single Scikit-learn **`Pipeline`** so scaling parameters are learned **only from training data** (preventing data leakage).

---

## 8. SVM Algorithm & Training Process

A **Support Vector Machine (SVM)** finds the optimal decision boundary (hyperplane) that maximizes the margin between Benign and Malignant tumors. With an **RBF (Radial Basis Function) kernel**, SVM maps standardized tumor measurements into a higher-dimensional space where non-linearly separable cases can be cleanly separated.

We used **`GridSearchCV`** with **5-fold `StratifiedKFold`** optimizing **ROC-AUC** across `rbf`, `linear`, and `poly` kernels:

| Kernel | Mean 5-Fold CV ROC-AUC | Std Dev | Best Params |
| :---: | :---: | :---: | :--- |
| **RBF (Selected)** | **0.9960** | 0.0043 | `C=100, gamma=0.001, kernel='rbf'` |
| Linear | 0.9944 | 0.0061 | `C=0.1, kernel='linear'` |
| Polynomial | 0.9929 | 0.0056 | `C=1, degree=3, gamma='scale'` |

---

## 9. Actual Evaluation Results (Unseen Test Set, n = 114)

All values below are actual outputs from `reports/model_metrics.json` and `reports/classification_report.txt` on the held-out 20% test split (Positive Class = **Malignant**):

| Metric | Score | Meaning |
| :--- | :---: | :--- |
| **Accuracy** | **97.37%** (`0.9737`) | 111 of 114 unseen biopsies classified correctly |
| **Precision** | **100.00%** (`1.0000`) | Zero false positives among predicted Malignant cases |
| **Recall (Sensitivity)** | **92.86%** (`0.9286`) | 39 of 42 Malignant tumors correctly detected |
| **Specificity** | **100.00%** (`1.0000`) | 72 of 72 Benign tumors correctly identified |
| **F1-Score** | **0.9630** | Harmonic mean of Precision and Recall |
| **ROC-AUC** | **0.9957** | Strong separation across all thresholds |
| **Average Precision** | **0.9940** | Area under the Precision–Recall curve |

Confusion Matrix breakdown: **TN = 72**, **FP = 0**, **FN = 3**, **TP = 39**.

---

## 10. SHAP Explainability

Because an RBF-kernel SVM is non-linear, this project uses **`shap.KernelExplainer`** wrapping the full trained pipeline's `predict_proba` function for the Malignant class (background: 40 stratified training samples; summary set: 50 stratified unseen test samples).

### Top 10 Global Features (Mean |SHAP Value|)
1. `worst texture` (`0.0564`)
2. `worst symmetry` (`0.0388`)
3. `worst concavity` (`0.0356`)
4. `mean concave points` (`0.0355`)
5. `mean texture` (`0.0294`)
6. `radius error` (`0.0272`)
7. `worst area` (`0.0269`)
8. `mean concavity` (`0.0262`)
9. `worst perimeter` (`0.0239`)
10. `worst radius` (`0.0208`)

Every individual prediction on the **Predict & Results** page generates a live SHAP explanation showing which features pushed the probability **toward Malignant (+)** or **toward Benign (−)** relative to the baseline probability.

---

## 11. Visualizations & Generated Charts

| Diagnosis Distribution | Feature Correlation Heatmap |
| :---: | :---: |
| ![Class Distribution](assets/images/class_distribution.png) | ![Correlation Heatmap](assets/images/correlation_heatmap.png) |

| Feature Distributions | Confusion Matrix |
| :---: | :---: |
| ![Feature Distributions](assets/images/feature_distributions.png) | ![Confusion Matrix](assets/images/confusion_matrix.png) |

| ROC & Precision-Recall Curves | SHAP Summary (Beeswarm) |
| :---: | :---: |
| ![ROC and PR Curves](assets/images/roc_pr_curves.png) | ![SHAP Summary](assets/images/shap_summary.png) |

| Top 10 SHAP Feature Importance | Selected Features Pair Plot |
| :---: | :---: |
| ![SHAP Feature Importance](assets/images/shap_feature_importance.png) | ![Pair Plot](assets/images/pairplot_selected_features.png) |

---

### Demo User Account (For Testing)
- **Name:** `Demo User`
- **Email:** `demo@example.com`
- **Password:** `Demo@123`

Passwords are stored securely using salted **PBKDF2-HMAC-SHA256** hashing (never in plain text). Each user's prediction history is strictly isolated.

### One-Click Launch Options (Windows)
- **Antigravity / VS Code Run Button:** Configured in `.vscode/launch.json`, `.vscode/tasks.json`, and `app.py` (auto-launches Streamlit on `http://localhost:8501`).
- **Windows Double-Click:** Run `run_app.bat`.

---

## 12. Installation & Running Locally (Windows)

Open PowerShell or Command Prompt inside the project folder and run:

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the SVM model, evaluate, compute SHAP & export charts:**
   ```bash
   python -m src.train_model
   ```

3. **Run automated unit tests:**
   ```bash
   pytest -v
   ```

4. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```
   Your browser will open automatically (default: `http://localhost:8501`).

> If `models/breast_cancer_svm.pkl` is missing when opening the app, the UI displays a clear error message instructing you to run `python -m src.train_model` instead of crashing.

---

## 13. Limitations

- Small historical dataset (569 samples) from a single clinical institution.
- No external validation across diverse hospitals, scanners, or patient populations.
- Relies solely on tabular FNA summary features — omits pathology images, genomic biomarkers, and patient clinical history.
- In clinical screening, even 3 false negatives out of 42 malignant cases highlights why probability threshold optimization and specialist review are essential.
- `shap.KernelExplainer` uses sampling approximation, making live explanations take ~1–2 seconds per patient.

## 14. Future Scope

- Benchmark additional models (Logistic Regression, Random Forest, XGBoost, Neural Networks) and ensemble calibration.
- Optimize classification threshold to prioritize high Recall (sensitivity) for reducing false negatives.
- Add anonymized batch CSV upload and downloadable PDF explanation reports.
- Validate on multi-center, larger diagnostic datasets.

## 15. References

1. Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
2. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS. https://github.com/shap/shap
3. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
4. Streamlit Documentation: https://docs.streamlit.io
