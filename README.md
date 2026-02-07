# Loan Default Risk Scorer

An end-to-end machine learning solution for predicting loan default risk using the Home Credit Default Risk dataset. This project demonstrates production-ready ML practices including model calibration, threshold optimization, SHAP explainability, and comprehensive deployment artifacts.

## 🎯 Project Overview

This project builds a binary classification model to predict whether a loan applicant will default, addressing the challenge of severe class imbalance (8% default rate, 11.39:1 ratio) while maintaining high approval rates for business viability.

**Key Achievements:**
- **AUC-ROC: 0.7567** (validation set, calibrated model)
- **Brier Score Improvement: 63.38%** (0.1852 → 0.0678 via isotonic calibration)
- **Optimal Threshold: 0.150** (F1-optimized, achieving 86.4% approval rate with 41.2% default detection)
- **Production-Ready:** Complete deployment package with monitoring plan

## 📊 Dataset

**Source:** [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/c/home-credit-default-risk)

**Statistics:**
- Training: 307,511 loan applications
- Features: 122 raw columns → 116 engineered features
- Target: Binary (0 = non-default, 1 = default)
- Class Distribution: 92% non-default, 8% default

## 🛠️ Technical Stack

- **Python 3.8+**
- **Core Libraries:** pandas, numpy, scikit-learn, lightgbm, xgboost
- **Explainability:** SHAP (TreeExplainer)
- **Visualization:** matplotlib, seaborn
- **Deployment:** pickle, custom ModelDeployment class

## 🚀 Features

### 1. Smart Preprocessing Pipeline
- Missing value strategy: Drop features with >60% missing, impute remainder
- Anomaly correction: Domain-specific fixes (e.g., DAYS_EMPLOYED=365243)
- Transformations: Log (right-skewed), Yeo-Johnson (left-skewed), StandardScaler
- Encoding: One-hot (low-cardinality), target encoding with smoothing (high-cardinality)
- Feature selection: Multicollinearity reduction, redundant feature removal

### 2. Model Selection & Training
Progressive model evaluation:
- Logistic Regression (baseline): 0.7459 AUC
- Decision Tree: 0.7115 AUC
- Random Forest: 0.7500 AUC
- XGBoost: 0.7546 AUC
- **LightGBM (final)**: 0.7567 AUC ✓

**Why LightGBM:**
- Best accuracy (+0.0021 AUC over XGBoost)
- 10x faster training (leaf-wise growth)
- Lowest cross-validation variance (0.0015)

### 3. Calibration & Threshold Optimization
- **Isotonic Calibration:** Non-parametric method ideal for tree models
- **Result:** Brier score reduced 63.38% while preserving rank order (AUC: 0.7567 → 0.7579)
- **Threshold Optimization:** F1-score metric balances precision (0.2447) and recall (0.4117)
- **Optimal Threshold:** 0.150 (vs default 0.5) → 86.42% approval rate

### 4. SHAP Explainability
- **Global Feature Importance:** EXT_SOURCE_3 (11.6%), EXT_SOURCE_2 (10.8%), DAYS_BIRTH (4.7%)
- **Risk Asymmetry:** High-risk driven by 1-2 extreme features; low-risk protected by 3-5 factors
- **Individual Explanations:** Force plots for per-applicant decision transparency
- **Computational Optimization:** 1k background samples for production tractability

### 5. Business Impact Analysis
Cost-based framework:
- False Negative Cost: $10,500 (approved default)
- False Positive Cost: $2,250 (rejected good customer)
- **Savings:** $7.3M vs approve-all baseline (13.9% reduction)
- **Volume Maintained:** 86.42% approval rate

### 6. Production Deployment Package
- `lightgbm.pkl`: Trained model
- `preprocessor.pkl`: Feature engineering pipeline
- `deployment_config.pkl`: Optimal threshold and config
- `deployment.pkl`: Deployment handler with calibrated model
- `inference_template.py`: Production inference code
- Monitoring plan: AUC drift, calibration drift, approval rate tracking

## 📁 Project Structure

```
loan_default_scorer/
├── data/
│   └── raw/                    # application_train.csv, application_test.csv
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory data analysis
│   ├── 02_preprocessing.ipynb  # Feature engineering pipeline
│   ├── 03_model_training.ipynb # Model selection & training
│   ├── 04_shap_explainability.ipynb # SHAP analysis
│   └── 05_final_evaluation.ipynb    # Calibration, threshold, deployment
├── src/
│   ├── data_loader.py         # Data loading utilities
│   ├── preprocessing.py       # LoanPreprocessor class
│   ├── model.py               # ModelEvaluator class
│   ├── explainability.py      # SHAPExplainer class
│   └── deployment.py          # ModelDeployment class
├── models/
│   ├── lightgbm.pkl
│   ├── preprocessor.pkl
│   ├── deployment_config.pkl
│   └── shap_*.png             # SHAP visualizations
├── docs/
│   └── inference_template.py  # Production inference code
└── README.md
```

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/rushikeshdhumal/home-credit-default.git
cd home-credit-default
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download the dataset from [Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data) and place in `data/raw/`:
   - `application_train.csv`
   - `application_test.csv`

## 📖 Usage

### 1. Run the Complete Pipeline

Execute notebooks in sequence:

```bash
# 1. Exploratory Data Analysis
jupyter notebook notebooks/01_eda.ipynb

# 2. Preprocessing & Feature Engineering
jupyter notebook notebooks/02_preprocessing.ipynb

# 3. Model Training & Selection
jupyter notebook notebooks/03_model_training.ipynb

# 4. SHAP Explainability Analysis
jupyter notebook notebooks/04_shap_explainability.ipynb

# 5. Final Evaluation & Deployment
jupyter notebook notebooks/05_final_evaluation.ipynb
```

### 2. Production Inference

```python
import pickle
import pandas as pd

# Load deployment artifacts
with open('models/lightgbm.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/preprocessor.pkl', 'rb') as f:
    preprocessor = pickle.load(f)

with open('models/deployment.pkl', 'rb') as f:
    deployment = pickle.load(f)

# Load and preprocess new data
new_data = pd.read_csv('new_applications.csv')
X_processed = preprocessor.transform(new_data)

# Get predictions with calibrated model
probabilities = deployment.calibrated_model.predict_proba(X_processed)[:, 1]
decisions = (probabilities >= deployment.optimal_threshold).astype(int)

# Risk labels
risk_labels = ['Low Risk' if d == 0 else 'High Risk' for d in decisions]
```

### 3. Generate SHAP Explanations

```python
from src.explainability import SHAPExplainer

# Initialize explainer
explainer = SHAPExplainer(
    model=model,
    model_name='LIGHTGBM',
    X_background=X_train.sample(1000, random_state=42)
)

# Compute SHAP values
shap_values = explainer.compute_shap_values(X_test)

# Plot feature importance
explainer.plot_feature_importance(X_test, top_n=20)

# Explain individual prediction
explainer.explain_prediction(X_test, idx=0)
```

## 📊 Key Results

### Model Performance (Validation Set)
| Metric | Value |
|--------|-------|
| AUC-ROC | 0.7567 |
| Gini Coefficient | 0.5133 |
| Precision | 0.2447 |
| Recall | 0.4117 |
| F1-Score | 0.3069 |
| Optimal Threshold | 0.150 |
| Approval Rate | 86.42% |

### Calibration Improvement
| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Brier Score | 0.1852 | 0.0678 | **-63.38%** |
| AUC-ROC | 0.7567 | 0.7579 | +0.0012 |

### Business Impact
- **Model Cost:** $44.87M (validation set)
- **Savings vs Approve-All:** $7.3M (13.9% reduction)
- **Defaults Caught:** 2,044 / 4,965 (41.2% detection)
- **Good Customers Rejected:** 6,310 (precision-recall trade-off)

### Top Feature Drivers (SHAP)
1. **EXT_SOURCE_3** (11.6%) - External credit bureau score
2. **EXT_SOURCE_2** (10.8%) - External credit bureau score
3. **DAYS_BIRTH** (4.7%) - Age in days
4. **EXT_SOURCE_1** (4.6%) - External credit bureau score
5. **AMT_CREDIT** (3.9%) - Loan credit amount

## 🧪 Model Selection Process

| Model | Validation AUC | CV Std | Training Time |
|-------|---------------|--------|---------------|
| Logistic Regression | 0.7459 | 0.0026 | Fast |
| Decision Tree | 0.7115 | 0.0031 | Fast |
| Random Forest | 0.7500 | 0.0014 | Moderate |
| XGBoost | 0.7546 | 0.0020 | Slow |
| **LightGBM** ✓ | **0.7567** | **0.0015** | **Fast** |

**Selection Rationale:**
- LightGBM achieved the highest AUC with the lowest variance
- 10x faster training than XGBoost (leaf-wise vs depth-wise growth)
- Best production trade-off: accuracy + speed + stability

## 🔍 Challenges & Learnings

### 1. Class Imbalance (11.39:1 ratio)
**Challenge:** Single decision tree underperformed (0.7115 AUC) due to axis-aligned splits on imbalanced data.  
**Solution:** Ensemble methods (boosting/bagging) with `scale_pos_weight` parameter.

### 2. Feature Alignment at Inference
**Challenge:** Test data had 114 features vs 116 training features (missing categorical levels).  
**Solution:** Built alignment logic: add missing columns with zeros, drop extras, reorder to match training.

### 3. Calibration vs Ranking
**Challenge:** Raw LightGBM probabilities poorly calibrated (Brier 0.1852).  
**Solution:** Isotonic calibration improved reliability 63.38% while preserving AUC (rank order unchanged).

### 4. SHAP Computational Cost
**Challenge:** TreeExplainer on 61k validation samples was slow.  
**Solution:** Used 1k background samples for tractability (trade-off: explainability latency vs accuracy).

## 🚦 Future Enhancements

1. **Ensemble Calibration:** Stack LightGBM + XGBoost, then calibrate for robustness
2. **Feature Interactions:** Polynomial features or SHAP interaction analysis
3. **Threshold Sensitivity:** Analyze optimal thresholds across demographic segments
4. **Fairness Audit:** Evaluate model performance across protected attributes (FCRA compliance)
5. **Automated Retraining:** Trigger retraining on AUC drift >5% or calibration degradation
6. **A/B Testing Framework:** Champion/challenger model deployment strategy

## 📝 Key Takeaways

1. **Calibration is Non-Negotiable:** For probability-based decisions, raw model outputs must be calibrated to match true event rates.
2. **Single Trees Fail on Imbalanced Data:** Boosting or bagging is essential for capturing minority class patterns.
3. **Feature Alignment Surfaces at Inference:** Test-time column mismatches require explicit handling in preprocessing pipelines.
4. **Explainability Enables Trust:** SHAP provides consistent, model-agnostic explanations critical for regulatory compliance.
5. **Business Impact Drives Adoption:** Translating metrics to cost savings ($7.3M) justifies model deployment.

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📧 Contact

For questions or collaboration opportunities, please reach out via [GitHub Issues](https://github.com/rushikeshdhumal/home-credit-default/issues).

## 🙏 Acknowledgments

- Dataset: [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/c/home-credit-default-risk)
- SHAP library: [slundberg/shap](https://github.com/slundberg/shap)
- LightGBM: [Microsoft/LightGBM](https://github.com/microsoft/LightGBM)

---

**Note:** This project is for educational and portfolio purposes. Model performance may vary on different datasets or with different preprocessing choices.
