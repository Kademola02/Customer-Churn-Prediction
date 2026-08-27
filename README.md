# Customer Churn Prediction

Predicting which telecom customers are likely to cancel their subscription, using the IBM Telco Customer Churn dataset (7,043 customers, 21 features).



![EDA Overview](eda_overview.png)



## Overview

This project builds a full churn prediction pipeline: data cleaning, handling class imbalance, comparing multiple models, explaining predictions with SHAP, and deploying an interactive prediction app with Streamlit.

**Key findings:**
- Customers churn most when they have **low tenure**, a **month-to-month contract**, **fiber optic internet**, and pay by **electronic check**.
- **Two-year contracts** are the strongest protective factor against churn.
- The dataset is imbalanced (~73% retained vs ~27% churned), handled here using SMOTE.

## Results

Three models were trained and compared on a held-out test set (real-world class ratio preserved):

| Model | ROC-AUC | Churn Recall | Churn Precision |
|---|---|---|---|
| **Logistic Regression** | **0.819** | 0.71 | 0.50 |
| Random Forest | 0.816 | 0.63 | 0.54 |
| XGBoost | 0.799 | 0.62 | 0.53 |

Logistic Regression performed best overall. Recall was prioritized over raw accuracy, since catching actual churners matters more than overall correctness for this business problem.

## Explainability (SHAP)



![SHAP Feature Importance](shap_importance.png)




![SHAP Summary](shap_summary.png)



SHAP values show *why* the model predicts churn for a given customer, not just *that* it does — useful for a business team deciding who to target with retention offers.

## Tech Stack

Python · pandas · scikit-learn · imbalanced-learn · XGBoost · SHAP · Streamlit

## Project Structure
## Setup

```bash
git clone https://github.com/Kademola02/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction

python -m venv churn-env
source churn-env/bin/activate

pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib streamlit xgboost shap
mkdir -p data
wget -O data/telco_churn.csv https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
python eda.py          # Generate EDA plots
python preprocess.py   # Verify data cleaning
python train.py        # Train and compare models
python explain.py      # Generate SHAP plots
streamlit run app.py   # Launch the interactive prediction app
Author
Built by [Kazeem Ademola](https://github.com/Kademola02) as a self-directed machine learning portfolio project.
