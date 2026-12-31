# PayGuard — Payment Fraud Scoring System

PayGuard is a machine learning-based payment fraud detection system that estimates the probability of a transaction being fraudulent and assigns a risk-based decision.

The system provides three decisions:

- **Approve** — Low predicted fraud risk.
- **Review** — Transactions requiring further investigation.
- **Block** — Transactions with high predicted fraud risk.

It also provides transaction-level explanations using SHAP.

## Dataset

This project uses the [IEEE-CIS Fraud Detection Dataset](https://www.kaggle.com/competitions/ieee-fraud-detection/data).

The initial development experiment uses the first 100,000 consecutive rows from `train_transaction.csv`.

- 70,000 training rows
- 10,000 validation rows
- 20,000 testing rows

The data was split chronologically. Preprocessing was fitted on the training data.

The original dataset is not included in this repository.

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- LightGBM
- SHAP
- Streamlit
- Joblib
- Matplotlib and Seaborn
- Jupyter Notebook

## Project Structure

```text
PayGuard/
├── data/
├── notebooks/
│   └── exploration.ipynb
├── models/
│   └── payguard.joblib
├── reports/
├── src/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Machine Learning Models

Two models were evaluated:

| Model | Validation PR-AUC | Role |
|---|---:|---|
| Random Forest | 0.5615 | Baseline |
| LightGBM | 0.6678 | Final model |

LightGBM was selected because it achieved a higher validation PR-AUC.

## Test Evaluation

| Metric | Result |
|---|---:|
| PR-AUC | 0.6126 |
| ROC-AUC | 0.9089 |
| Fraud Precision | 0.55 |
| Fraud Recall | 0.58 |
| Fraud F1-score | 0.57 |

These results are from the 20,000-row test split. The test set had previously been inspected during Random Forest experimentation, so it should not be considered a completely untouched holdout.

## Risk Decision Thresholds

| Decision | Fraud Probability |
|---|---|
| Approve | Below 0.0285 |
| Review | 0.0285 to below 0.1582 |
| Block | 0.1582 or above |

The thresholds were selected using validation predictions.

## Explainability

PayGuard uses SHAP (SHapley Additive exPlanations) to explain model predictions.

The dashboard provides transaction-level explanations to help identify which features contribute to a predicted fraud risk.

## Streamlit Dashboard

The application supports:

- CSV transaction uploads
- Chunk-based transaction scoring
- Fraud probability calculation
- Approve, Review and Block decisions
- Transaction result summaries
- Downloadable scoring results
- Individual transaction SHAP explanations

## Run Locally

Clone the repository:

```bash
git clone https://github.com/amankhan-quantx/PayGuard.git
cd PayGuard
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the saved model at:

```text
models/payguard.joblib
```

Run the dashboard:

```bash
python -m streamlit run app.py
```

Upload a CSV containing the required model features to score transactions.

## Limitations

- The initial experiment uses a 100,000-row subset rather than the full dataset.
- The model can miss fraudulent transactions.
- Decision thresholds are based on this experiment and may need recalibration for real-world use.
- This is an experimental project, not a production payment-processing system.

## Project Status

The initial machine learning pipeline, model evaluation, saved model artifact, and Streamlit demonstration dashboard have been developed.

Further work can focus on improving fraud detection, validating performance on an untouched dataset, and strengthening deployment readiness.
