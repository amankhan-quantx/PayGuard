# PayGuard — Payment Fraud Scoring System

PayGuard is an end-to-end machine learning application designed to identify potentially fraudulent payment transactions.

It predicts the probability of fraud, assigns a risk score, and classifies transactions into three categories:

- **Approve:** Low-risk transactions.
- **Review:** Transactions requiring further investigation.
- **Block:** High-risk transactions.

The application also uses SHAP to explain the factors contributing to individual fraud predictions.

**Live Demo:** https://payguard-fraud-scorer.streamlit.app  
**GitHub Repository:** https://github.com/amankhan-quantx/PayGuard

## Dataset

This project uses the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/competitions/ieee-fraud-detection/data).

- Development sample: First 100,000 consecutive rows from `train_transaction.csv`.
- Training: 70,000 transactions.
- Validation: 10,000 transactions.
- Testing: 20,000 transactions.
- Target variable: `isFraud`.

The original dataset is not included in this repository.

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- LightGBM
- SHAP
- Streamlit
- Joblib
- Matplotlib and Seaborn
- Jupyter Notebook
- Git and GitHub

## Model Development

Two machine learning models were evaluated:

| Model | Validation PR-AUC | Role |
|---|---:|---|
| Random Forest | 0.5615 | Baseline |
| LightGBM | 0.6678 | Selected model |

LightGBM was selected based on its stronger validation PR-AUC.

## Evaluation Results

LightGBM test-set performance:

| Metric | Score |
|---|---:|
| PR-AUC | 0.6126 |
| ROC-AUC | 0.9089 |
| Fraud Precision | 0.55 |
| Fraud Recall | 0.58 |
| Fraud F1-score | 0.57 |

**Note:** The test set was inspected during earlier Random Forest experimentation. It should not be considered a completely untouched holdout.

## Risk-Based Decision System

PayGuard uses two validation-derived thresholds to assign transaction decisions.

| Fraud Probability | Decision |
|---|---|
| Below 0.0285 | Approve |
| 0.0285 to below 0.1582 | Review |
| 0.1582 or above | Block |

Test-set decision distribution:

- Approve: 18,303
- Review: 1,237
- Block: 460

## Explainability

PayGuard integrates SHAP (SHapley Additive exPlanations) to interpret individual model predictions.

It identifies features that contribute positively or negatively to a transaction's predicted fraud risk, helping users understand model decisions.

## Application Features

- CSV transaction upload.
- Chunk-based CSV processing.
- Fraud probability prediction.
- Approve, Review and Block classification.
- Transaction risk analysis.
- SHAP-based prediction explanations.
- Downloadable scored transaction results.

## Project Structure

```text
PayGuard/
├── .streamlit/
│   └── config.toml
├── data/
│   └── README.md
├── models/
│   └── payguard.joblib
├── notebooks/
│   └── exploration.ipynb
├── reports/
├── src/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:** https://payguard-fraud-scorer.streamlit.app

## Limitations and Future Improvements

- Current development uses a 100,000-row dataset sample.
- Some fraudulent transactions are still missed.
- Large CSV uploads require further performance optimization.
- Future improvements include probability calibration, stronger temporal validation, model monitoring and testing on additional transaction data.

## Project Status

**Core model development, evaluation, explainability and Streamlit deployment completed.**

Further improvements and performance optimization are ongoing.