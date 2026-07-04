# Loan Approval Prediction — ML Classification Case Study

Predicting loan approval outcomes for a lending business case study using Python and scikit-learn, comparing three classification models and translating results into business recommendations.

## Business Problem

A financial services lender relies on manual loan-application processing, leading to slow approval times, inconsistent decisions, and operational risk. This project explores whether a machine learning model can support faster, more consistent loan-approval decisions using historical applicant data.

## Objectives

- Explore key patterns in applicant demographics, income, and credit history relative to loan approval outcomes
- Build and compare multiple classification models to predict loan approval
- Translate model results into actionable business recommendations

## Data & Approach

- Cleaned the dataset, handling missing values (mode for categorical fields, median for `LoanAmount`) and encoding categorical features
- Conducted exploratory data analysis (EDA) to identify approval drivers — credit history, education, marital status, and property area
- Built a correlation heatmap to understand feature relationships
- Scaled features for distance-based modelling (SVM) since income and binary flags sit on very different scales
- Trained and evaluated three classification models:
  - Support Vector Machine (SVM)
  - Random Forest Classifier
  - Gradient Boosting Classifier

## Key Findings

- **68.7%** of applicants in the dataset had their loans approved
- **Credit history is by far the strongest predictor** of loan approval — confirmed both by correlation analysis and Random Forest feature importance
- **55.4%** of all applicants were both graduates *and* approved; graduate applicants earned an average income of **$5,857**
- **68.2%** of approved applicants were married, versus 31.8% unmarried
- Semi-urban applicants had a noticeably higher approval rate than rural or urban applicants

## Model Results

| Model | Accuracy |
|---|---|
| **SVM Classifier** | **85.1%** |
| Random Forest Classifier | 83.1% |
| Gradient Boosting Classifier | 80.5% |

The SVM classifier performed best once features were properly scaled — a reminder that preprocessing matters as much as model choice for distance-based algorithms.

## Business Recommendations

1. Prioritize credit history in automated pre-screening — it's the single strongest, and most defensible, approval predictor
2. Pilot the SVM model for first-pass loan decisioning, with manual review retained for borderline cases rather than full automation on day one
3. Investigate the income gap between self-employed and salaried applicants to ensure lending criteria don't unintentionally disadvantage self-employed candidates
4. Monitor for property-area and gender-based disparities in approval rates to guard against unintended bias from correlated features

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Matplotlib` · `Seaborn`

## Repository Structure

```
├── data/loan_data.csv                       # Source dataset
├── notebook/loan_approval_analysis.ipynb    # Full analysis, from EDA to model evaluation
├── images/                                  # Exported charts and visualisations
├── requirements.txt
```

## Run It Yourself

```bash
pip install -r requirements.txt
jupyter notebook notebook/loan_approval_analysis.ipynb
```

## Data Source

[Loan Prediction Dataset](https://github.com/shrikant-temburwar/Loan-Prediction-Dataset) — 614 loan applications with applicant demographics, income, credit history, and loan status.

---
*This project was developed as part of my MSc in Management with Data Analytics (BPP University, London) and adapted here as a portfolio case study.*
