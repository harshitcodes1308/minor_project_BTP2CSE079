# Product Requirements Document (PRD)
## Heart Disease Risk Prediction System
### B.Tech Minor Project — BTP2CSE079

---

> **Document Version:** 1.0  
> **Date:** April 17, 2026  
> **Status:** Final  
> **Project Type:** Academic Minor Project (B.Tech — Computer Science & Engineering)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Scope](#4-scope)
5. [Dataset](#5-dataset)
6. [Technology Stack](#6-technology-stack)
7. [System Architecture](#7-system-architecture)
8. [ML Pipeline — Model Training](#8-ml-pipeline--model-training)
9. [Application Features & UI/UX](#9-application-features--uiux)
10. [Input Features (Detailed)](#10-input-features-detailed)
11. [Output](#11-output)
12. [File & Directory Structure](#12-file--directory-structure)
13. [Model Evaluation Metrics](#13-model-evaluation-metrics)
14. [Constraints & Limitations](#14-constraints--limitations)
15. [Future Scope](#15-future-scope)
16. [Dependencies & Installation](#16-dependencies--installation)
17. [How to Run](#17-how-to-run)

---

## 1. Project Overview

The **Heart Disease Risk Prediction System** is a machine-learning-powered web application that predicts whether a patient is at **high risk or low risk** of heart disease based on 13 clinical/medical features. The system is built as a **Streamlit** web application that loads a pre-trained **Random Forest Classifier** and gives users an instant, interpretable prediction along with probability scores and a feature importance chart.

This project was developed as a **B.Tech Minor Project (BTP2CSE079)** for the Computer Science & Engineering department.

---

## 2. Problem Statement

Cardiovascular disease (CVD) is the leading cause of death globally, accounting for nearly **17.9 million deaths per year** (WHO, 2023). Early detection of heart disease risk is critical but often requires expensive diagnostic tests and specialist consultations that are not accessible to everyone.

There is a strong need for a **fast, accessible, data-driven screening tool** that can assess a patient's risk of heart disease based on routinely collected clinical parameters and direct them toward appropriate medical care.

---

## 3. Objectives

| # | Objective |
|---|-----------|
| 1 | Build a binary classification model to predict heart disease risk (High Risk / Low Risk) |
| 2 | Train the model on the Cleveland Heart Disease dataset — a well-established, benchmark medical dataset |
| 3 | Achieve high classification accuracy using a robust ensemble ML algorithm (Random Forest) |
| 4 | Deploy the model as an interactive web application using Streamlit |
| 5 | Provide explainability through a feature importance visualization |
| 6 | Make the tool educational and accessible to both clinical and non-clinical users |

---

## 4. Scope

### In Scope
- Training a machine learning classification model on the Cleveland Heart Disease dataset
- Building an interactive Streamlit web UI for real-time predictions
- Displaying prediction probability and feature importance
- Saving and loading the trained model using `joblib`
- Performing Exploratory Data Analysis (EDA) in a Jupyter Notebook

### Out of Scope
- Real-time patient data integration with hospital EHR/EMR systems
- Mobile application development
- Multi-dataset training or transfer learning
- Deployment to a public cloud server (production deployment)
- User authentication and patient data storage

---

## 5. Dataset

### 5.1 Dataset Name
**Cleveland Heart Disease Dataset**  
Source: UCI Machine Learning Repository / Kaggle  
Filename: `data/heart.csv`

### 5.2 Dataset Summary

| Property | Value |
|----------|-------|
| Total Records | **303 patients** (304 rows including header; 1 blank trailing row) |
| Total Features | **13 input features + 1 target label** |
| File Format | CSV (Comma-Separated Values) |
| File Size | ~11 KB |
| Missing Values | **None** (clean dataset, ready to use) |
| Task Type | Binary Classification |
| Class Balance | Roughly balanced (~54% High Risk, ~46% Low Risk) |

### 5.3 Target Variable

| Value | Meaning |
|-------|---------|
| `1` | **High Risk** — Presence of heart disease |
| `0` | **Low Risk** — Absence of heart disease |

From the dataset:
- **High Risk (1):** ~165 patients (~54.5%)  
- **Low Risk (0):** ~138 patients (~45.5%)

### 5.4 Feature Columns

| Column | Full Name | Type | Range / Categories |
|--------|-----------|------|---------------------|
| `age` | Age of the patient in years | Numeric (int) | 29 – 77 years |
| `sex` | Biological sex | Binary | 0 = Female, 1 = Male |
| `cp` | Chest Pain Type | Categorical | 0 = Typical Angina, 1 = Atypical Angina, 2 = Non-anginal Pain, 3 = Asymptomatic |
| `trestbps` | Resting Blood Pressure (at hospital admission) | Numeric (int) | 90 – 200 mm Hg |
| `chol` | Serum Cholesterol | Numeric (int) | 100 – 600 mg/dl |
| `fbs` | Fasting Blood Sugar > 120 mg/dl | Binary | 0 = No, 1 = Yes |
| `restecg` | Resting Electrocardiographic Results | Categorical | 0 = Normal, 1 = ST-T Wave Abnormality, 2 = Left Ventricular Hypertrophy |
| `thalach` | Maximum Heart Rate Achieved | Numeric (int) | 60 – 220 bpm |
| `exang` | Exercise Induced Angina | Binary | 0 = No, 1 = Yes |
| `oldpeak` | ST Depression Induced by Exercise Relative to Rest | Numeric (float) | 0.0 – 7.0 |
| `slope` | Slope of the Peak Exercise ST Segment | Categorical | 0 = Upsloping, 1 = Flat, 2 = Downsloping |
| `ca` | Number of Major Vessels Colored by Fluoroscopy | Ordinal | 0, 1, 2, 3, 4 |
| `thal` | Thalassemia (Blood Disorder) | Categorical | 0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect, 3 = Reversible Defect |
| `target` | Heart Disease Risk Label | Binary | 0 = Low Risk, 1 = High Risk |

### 5.5 Clinical Significance of Features

- **`cp` (Chest Pain Type):** Asymptomatic chest pain (type 3) is paradoxically a strong predictor of disease presence in this dataset because it is the most commonly reported type among high-risk patients
- **`thalach` (Max Heart Rate):** Lower maximum heart rate during stress testing is associated with higher disease risk
- **`ca` (Number of Vessels):** More colored vessels generally indicates more blockage, correlating strongly with presence of disease
- **`oldpeak` (ST Depression):** Greater ST depression after exercise is a key electrocardiographic indicator of ischemia
- **`thal` (Thalassemia):** Fixed or reversible defects in perfusion scans indicate coronary artery disease

---

## 6. Technology Stack

### 6.1 Programming Language

| Language | Version | Purpose |
|----------|---------|---------|
| **Python** | 3.14.3 | Primary language for ML, data processing, and web app |

### 6.2 Libraries & Frameworks

| Library | Version (unpinned) | Purpose |
|---------|---------------------|---------|
| **Streamlit** | Latest | Web application framework — UI, sidebar inputs, charts |
| **scikit-learn** | Latest | Machine Learning — `RandomForestClassifier`, `train_test_split`, evaluation metrics |
| **pandas** | Latest | Data loading, manipulation, and DataFrame operations |
| **numpy** | Latest | Numerical computations, array handling |
| **matplotlib** | Latest | Plotting — feature importance bar chart |
| **seaborn** | Latest | Statistical visualization — heatmap, confusion matrix (in notebook) |
| **joblib** | Latest | Serialization — saving and loading the trained model (`.pkl` file) |
| **notebook** | Latest | Jupyter Notebook runtime for the training pipeline |

### 6.3 Development Tools

| Tool | Purpose |
|------|---------|
| **Jupyter Notebook** | Interactive model training, EDA, and visualization |
| **Python `venv`** | Virtual environment for dependency isolation |
| **Git** | Version control |
| `.agent/` | AI agent configuration directory |

### 6.4 File Formats Used

| Format | Usage |
|--------|-------|
| `.csv` | Dataset storage (`heart.csv`) |
| `.pkl` | Trained model persistence (`heart_model.pkl`) — ~699 KB |
| `.ipynb` | Jupyter Notebook for training pipeline |
| `.py` | Streamlit application source code |
| `.txt` | Python package requirements |

---

## 7. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER (Browser)                           │
└─────────────────────────┬───────────────────────────────────────┘
                          │  HTTP (localhost)
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Streamlit Web Application                       │
│                       (app.py)                                  │
│                                                                 │
│   ┌───────────────────┐         ┌────────────────────────────┐  │
│   │   Sidebar Inputs  │         │     Main Panel Output       │  │
│   │  (13 parameters)  │─────────▶  Prediction Result         │  │
│   │  Sliders,         │         │  Risk Probability %         │  │
│   │  Selectboxes,     │         │  Probability Bar Chart      │  │
│   │  Predict Button   │         │  Feature Importance Chart   │  │
│   └───────────────────┘         └────────────────────────────┘  │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │            Model Layer (joblib cached)                   │   │
│   │    Loads heart_model.pkl → RandomForestClassifier        │   │
│   │    .predict()  .predict_proba()  .feature_importances_   │   │
│   └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                          ▲
                          │  Offline Training
                          │
┌─────────────────────────────────────────────────────────────────┐
│              Jupyter Notebook (training.ipynb)                   │
│                                                                 │
│  1. Load data/heart.csv                                         │
│  2. EDA (heatmap, target distribution, age histogram)           │
│  3. Train/Test Split (80/20, random_state=42)                   │
│  4. RandomForestClassifier(n_estimators=100, max_depth=10)      │
│  5. Evaluate (accuracy, confusion matrix, classification report) │
│  6. Save → model/heart_model.pkl  (via joblib)                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 8. ML Pipeline — Model Training

The model training pipeline is contained entirely within `notebook/training.ipynb` and follows a standard supervised learning workflow.

### 8.1 Step-by-Step Pipeline

#### Step 1 — Data Loading
```python
df = pd.read_csv('../data/heart.csv')
# 303 rows × 14 columns
```

#### Step 2 — Exploratory Data Analysis (EDA)

Three key visualizations are produced:

| Plot | Library | Purpose |
|------|---------|---------|
| **Correlation Heatmap** | `seaborn.heatmap` | Shows Pearson correlation coefficients between all 14 features. Color map: `RdBu_r` (red = positive, blue = negative). Key insight: `cp`, `thalach`, `ca`, `oldpeak` have the strongest correlations with `target`. |
| **Target Distribution Bar Chart** | `matplotlib.pyplot.bar` | Counts of Low Risk vs High Risk patients. Colors: green for Low Risk, red for High Risk. Used to verify class balance. |
| **Age Distribution Histogram** | `matplotlib.pyplot.hist` | Frequency distribution of patient ages (bins=20). Includes a red dashed vertical line at the mean age. Age range: 29–77 years; mean ≈ 54.4 years. |

#### Step 3 — Missing Value Check
```python
df.isnull().sum()   # Result: 0 missing values across all columns
```

#### Step 4 — Feature/Target Split
```python
X = df.drop('target', axis=1)   # Shape: (303, 13)
y = df['target']                 # Shape: (303,)
```

#### Step 5 — Train/Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% = ~61 test samples
    random_state=42     # Reproducible split
)
# Training set: ~242 samples
# Testing set:  ~61 samples
```

#### Step 6 — Model Training: Random Forest Classifier

**Algorithm:** Random Forest Classifier (Ensemble Method)  
**Library:** `sklearn.ensemble.RandomForestClassifier`

**Hyperparameters Used:**

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `n_estimators` | **100** | 100 decision trees; balances accuracy and training speed |
| `random_state` | **42** | Ensures reproducibility of tree construction |
| `max_depth` | **10** | Limits tree depth to prevent overfitting on the small dataset |

```python
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10
)
rf_model.fit(X_train, y_train)
```

**Why Random Forest?**
- Robust to outliers and non-linear relationships
- Handles mixed feature types (binary, categorical, continuous) without scaling
- Provides built-in feature importance scores
- Less prone to overfitting compared to a single decision tree
- Works well on small-to-medium datasets (303 samples)

#### Step 7 — Model Evaluation

```python
y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
```

Evaluation outputs include:
- **Accuracy Score:** Classification accuracy on 20% test set
- **Confusion Matrix:** 2×2 matrix visualized with seaborn heatmap (colormap: Blues)  
  - True Positives (TP): Correctly predicted High Risk  
  - True Negatives (TN): Correctly predicted Low Risk  
  - False Positives (FP): Predicted High Risk, actually Low Risk  
  - False Negatives (FN): Predicted Low Risk, actually High Risk  
- **Classification Report:** Per-class Precision, Recall, F1-Score, and Support

#### Step 8 — Model Serialization
```python
joblib.dump(rf_model, '../model/heart_model.pkl')
# Saved file size: ~699 KB
```

---

## 9. Application Features & UI/UX

The web app (`app.py`) is built with **Streamlit** and uses a **centered layout** with a **sidebar** for all patient inputs.

### 9.1 Page Configuration

| Setting | Value |
|---------|-------|
| `page_title` | "Heart Disease Risk Predictor" |
| `page_icon` | ❤️ |
| `layout` | "centered" |

### 9.2 Model Loading

```python
@st.cache_resource
def load_model():
    return joblib.load("model/heart_model.pkl")
```

The `@st.cache_resource` decorator ensures the 699 KB model file is loaded **only once** per app session, cached in memory for all subsequent predictions — avoiding redundant disk I/O on every interaction.

### 9.3 Sidebar — Patient Input Panel

The sidebar (labeled **"🩺 Patient Information"**) provides the following 13 input widgets:

| Input | Widget Type | Range/Options |
|-------|-------------|---------------|
| Age (years) | `st.slider` | 20 – 80, default: 50 |
| Sex | `st.selectbox` | Male / Female |
| Chest Pain Type (cp) | `st.selectbox` | 4 options (0–3) with labels |
| Resting Blood Pressure (mm Hg) | `st.slider` | 90 – 200, default: 120 |
| Serum Cholesterol (mg/dl) | `st.slider` | 100 – 600, default: 250 |
| Fasting Blood Sugar > 120 mg/dl | `st.selectbox` | Yes / No |
| Resting ECG Results | `st.selectbox` | 3 options (0–2) with labels |
| Max Heart Rate Achieved | `st.slider` | 60 – 220, default: 150 |
| Exercise Induced Angina | `st.selectbox` | Yes / No |
| ST Depression (oldpeak) | `st.slider` | 0.0 – 7.0, step=0.1, default: 1.0 |
| Slope of Peak ST Segment | `st.selectbox` | 3 options (0–2) with labels |
| Number of Major Vessels (ca) | `st.selectbox` | 0, 1, 2, 3, 4 |
| Thalassemia (thal) | `st.selectbox` | 4 options (0–3) with labels |

A full-width **"🔍 Predict"** button (`use_container_width=True`) triggers the prediction.

### 9.4 Main Panel — Prediction Results

After clicking Predict, the main panel displays:

#### (a) Prediction Result Banner
- **High Risk:** `st.error()` — Red banner with `⚠️ High Risk of Heart Disease`
- **Low Risk:** `st.success()` — Green banner with `✅ Low Risk of Heart Disease`

#### (b) Risk Probability Metric
- `st.metric()` displays either **Risk Probability %** or **Safe Probability %**

#### (c) Prediction Probability Bar Chart
- A **Streamlit native bar chart** (`st.bar_chart`) shows two bars: Low Risk and High Risk probabilities
- Color: `#2ecc71` (emerald green)
- Data from `model.predict_proba(input_data)[0]`

#### (d) Feature Importance Chart
- A **horizontal bar chart** (matplotlib `barh`) showing the importance of all 13 features, sorted ascending
- Color: `#3498db` (Peter River blue)
- Importances from `model.feature_importances_` (Gini-based mean decrease in impurity)
- Rendered via `st.pyplot(fig)`

#### (e) Default State (Before Prediction)
- `st.info()` — Blue info box: "👈 Adjust the patient parameters in the sidebar and click Predict"

### 9.5 Footer
```
⚕️ Disclaimer: This tool is for educational purposes only.
It is NOT a substitute for professional medical advice.
```

---

## 10. Input Features (Detailed)

### 1. Age (`age`)
- **Type:** Integer, years | **Range:** 29 – 77 years; mean ≈ 54.4
- **Clinical relevance:** Risk of coronary artery disease increases significantly with age
- **UI widget:** Slider (20–80, default 50)

### 2. Sex (`sex`)
- **Type:** Binary categorical | **Values:** 0 = Female, 1 = Male
- **Clinical relevance:** Males have statistically higher prevalence of heart disease at younger ages
- **UI widget:** Selectbox

### 3. Chest Pain Type (`cp`)
- **Type:** Ordinal categorical (0–3)
- **Categories:** 0 = Typical Angina, 1 = Atypical Angina, 2 = Non-anginal Pain, 3 = Asymptomatic
- **Note:** Type 3 (Asymptomatic) is paradoxically most common in high-risk patients in this dataset
- **UI widget:** Selectbox with descriptive labels

### 4. Resting Blood Pressure (`trestbps`)
- **Type:** Integer, mm Hg | **Range:** 90 – 200 mm Hg
- **Clinical relevance:** Hypertension (>140 mm Hg) is a major independent risk factor
- **UI widget:** Slider (90–200, default 120)

### 5. Serum Cholesterol (`chol`)
- **Type:** Integer, mg/dl | **Range:** 100 – 600 mg/dl
- **Clinical relevance:** High total cholesterol (>240 mg/dl) elevates risk; >400 suggests familial hypercholesterolemia
- **UI widget:** Slider (100–600, default 250)

### 6. Fasting Blood Sugar (`fbs`)
- **Type:** Binary | **Values:** 0 = ≤120 mg/dl, 1 = >120 mg/dl
- **Clinical relevance:** Elevated FBS indicates diabetes — a significant CVD risk factor
- **UI widget:** Selectbox (Yes/No)

### 7. Resting ECG Results (`restecg`)
- **Type:** Ordinal categorical (0–2)
- **Categories:** 0 = Normal, 1 = ST-T Wave Abnormality, 2 = Left Ventricular Hypertrophy
- **UI widget:** Selectbox with descriptive labels

### 8. Maximum Heart Rate Achieved (`thalach`)
- **Type:** Integer, bpm | **Range:** 60 – 220 bpm
- **Clinical relevance:** Lower max heart rate during stress testing correlates with poor cardiac function
- **UI widget:** Slider (60–220, default 150)

### 9. Exercise Induced Angina (`exang`)
- **Type:** Binary | **Values:** 0 = No, 1 = Yes
- **Clinical relevance:** Exercise-provoked chest pain strongly indicates ischemic heart disease
- **UI widget:** Selectbox (Yes/No)

### 10. ST Depression / Oldpeak (`oldpeak`)
- **Type:** Float | **Range:** 0.0 – 6.2 (dataset); UI allows 0.0 – 7.0
- **Clinical relevance:** ST depression during exercise relative to rest; higher = more ischemia
- **UI widget:** Slider (0.0–7.0, step=0.1, default 1.0)

### 11. Slope of Peak Exercise ST Segment (`slope`)
- **Type:** Ordinal categorical (0–2)
- **Categories:** 0 = Upsloping (least concerning), 1 = Flat (moderate), 2 = Downsloping (most indicative of ischemia)
- **UI widget:** Selectbox with descriptive labels

### 12. Number of Major Vessels (`ca`)
- **Type:** Ordinal | **Range:** 0 – 4 vessels
- **Clinical relevance:** Higher count = more extensive coronary artery disease
- **UI widget:** Selectbox (0, 1, 2, 3, 4)

### 13. Thalassemia (`thal`)
- **Type:** Categorical (0–3)
- **Categories:** 0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect, 3 = Reversible Defect
- **Clinical relevance:** Fixed and reversible perfusion defects directly indicate coronary artery disease
- **UI widget:** Selectbox with descriptive labels

---

## 11. Output

### 11.1 Prediction Classes

| Class | Label | Description |
|-------|-------|-------------|
| `0` | **Low Risk** | Model predicts absence of heart disease |
| `1` | **High Risk** | Model predicts presence of heart disease |

### 11.2 Probability Output

- `probability[0]` → P(Low Risk)
- `probability[1]` → P(High Risk)
- Both values sum to 1.0 (100%)

### 11.3 Feature Importance

- Computed as **mean decrease in Gini impurity** across all 100 trees
- Higher value = stronger contribution to prediction

---

## 12. File & Directory Structure

```
minor project/
├── app.py                          # Main Streamlit web application
├── requirements.txt                # Python dependencies
├── PRD.md                          # This document
│
├── data/
│   └── heart.csv                   # Cleveland Heart Disease dataset (303 rows, 14 cols)
│
├── model/
│   └── heart_model.pkl             # Serialized trained Random Forest model (~699 KB)
│
├── notebook/
│   ├── training.ipynb              # Jupyter Notebook: EDA + model training + evaluation
│   └── .ipynb_checkpoints/         # Auto-saved notebook checkpoints
│
├── venv/                           # Python virtual environment (not committed to Git)
├── .agent/                         # AI agent configuration
└── .git/                           # Git version control
```

---

## 13. Model Evaluation Metrics

### Metrics Computed

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions / total predictions |
| **Confusion Matrix** | 2×2 matrix of TP, TN, FP, FN |
| **Precision (per class)** | TP / (TP + FP) |
| **Recall (per class)** | TP / (TP + FN) |
| **F1-Score (per class)** | Harmonic mean of Precision and Recall |
| **Support** | Number of actual samples per class in test set |

### Expected Performance Range

Random Forest on Cleveland Heart Disease dataset typically achieves:
- **Accuracy:** ~82% – 88% on 20% test splits
- **F1-Score:** ~0.82 – 0.88 for both classes

---

## 14. Constraints & Limitations

| Constraint | Description |
|------------|-------------|
| **Small Dataset** | Only 303 patient records — limits generalization to diverse populations |
| **Single Source** | Trained exclusively on the Cleveland clinic dataset |
| **No Hyperparameter Tuning** | Fixed hyperparameters; no Grid Search or Randomized Search CV applied |
| **Binary Output Only** | No severity grading — only Low Risk or High Risk |
| **Educational Use Only** | Explicit disclaimer; must NOT be used as a medical diagnostic device |
| **Local Deployment** | Runs locally via `streamlit run` — not deployed to cloud |
| **No Data Persistence** | Patient inputs are not saved — no logging or history |

---

## 15. Future Scope

| Enhancement | Description |
|-------------|-------------|
| **Hyperparameter Tuning** | Apply `GridSearchCV` to optimize `n_estimators`, `max_depth`, `min_samples_split` |
| **Cross-Validation** | Implement k-fold CV for more robust performance estimates |
| **Additional Algorithms** | Compare against Logistic Regression, SVM, XGBoost, Neural Networks |
| **SHAP Explanations** | Replace Gini importance with SHAP for per-instance explainability |
| **Larger Dataset** | Combine Cleveland + Hungary + Switzerland + Long Beach VA datasets |
| **Cloud Deployment** | Deploy to Streamlit Community Cloud, Heroku, or AWS |
| **Mobile App** | Build React Native or Flutter mobile version |
| **EHR Integration** | Hospital EMR integration via HL7 FHIR APIs |
| **Patient History** | User accounts + prediction history with SQLite/PostgreSQL |
| **Multi-class Severity** | Extend to predict severity levels (0–4 original UCI classes) |

---

## 16. Dependencies & Installation

### `requirements.txt`
```
streamlit
scikit-learn
pandas
numpy
matplotlib
seaborn
joblib
notebook
```

### Installation Steps

```bash
# 1. Clone / navigate to the project directory
cd "minor project"

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Install all dependencies
pip install -r requirements.txt
```

---

## 17. How to Run

### Step 1: Train the Model (First Time Only)
```bash
jupyter notebook notebook/training.ipynb
```
Run all cells to load data, train the model, evaluate it, and save `model/heart_model.pkl`.

### Step 2: Launch the Web Application
```bash
streamlit run app.py
```
Opens at **`http://localhost:8501`** in your browser.

### Step 3: Using the App
1. Adjust the 13 patient parameters in the **left sidebar**
2. Click **"🔍 Predict"**
3. View prediction result, probability %, probability bar chart, and feature importance chart

---

## Appendix — Glossary

| Term | Definition |
|------|------------|
| **Angina** | Chest pain caused by reduced blood flow to the heart |
| **ECG / EKG** | Electrocardiogram — test measuring electrical activity of the heart |
| **ST Segment** | Part of the ECG; depression indicates ischemia |
| **Fluoroscopy** | Real-time X-ray imaging for visualizing coronary vessels |
| **Thalassemia** | Inherited blood disorder affecting hemoglobin production |
| **Ischemia** | Insufficient blood flow to an organ or tissue |
| **Ensemble Method** | ML combining predictions of multiple models (e.g., Random Forest = many Decision Trees) |
| **Gini Impurity** | Measure of classification error; used to build decision trees |
| **Feature Importance** | Quantification of each feature's contribution to predictions |
| **`joblib`** | Python library for efficient serialization of large NumPy arrays and sklearn models |
| **`@st.cache_resource`** | Streamlit decorator that caches heavy resources (like ML models) across reruns |

---

*This document was prepared for the B.Tech Minor Project (BTP2CSE079), Computer Science & Engineering.*  
*Tool used for educational purposes only — not a substitute for professional medical advice.*
