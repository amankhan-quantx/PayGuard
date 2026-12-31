# PayGuard — Payment Fraud Scoring System

PayGuard is an end-to-end machine learning project for detecting potentially fraudulent payment transactions and assigning risk-based decisions.

**Live Demo:** https://payguard-fraud-scorer.streamlit.app  
**GitHub Repository:** https://github.com/amankhan-quantx/PayGuard

## Project Overview

PayGuard uses machine learning to estimate the probability that a payment transaction is fraudulent. Based on the predicted probability, each transaction receives a risk classification:

- **Approve:** Low-risk transactions.
- **Review:** Transactions requiring further investigation.
- **Block:** High-risk transactions.

The project covers the end-to-end machine learning workflow, including data exploration, preprocessing, model development, evaluation, threshold-based decision-making and model explainability.

It compares Random Forest and LightGBM, selects LightGBM based on validation performance, and integrates SHAP to explain individual predictions.

The trained model is deployed through a Streamlit application that allows users to upload transaction CSV files, view fraud predictions and risk classifications, explore transaction-level explanations and download scored results.

## Application Screenshots

### PayGuard Dashboard
<img width="1920" height="1080" alt="dashboard" src="https://github.com/user-attachments/assets/1db6e6eb-5896-4116-8897-aedf80fde6fb" />


### Transaction Analysis
<img width="1920" height="1080" alt="transaction-analysis" src="https://github.com/user-attachments/assets/6f97359e-3e88-4272-85d1-6cd732c8820a" />


### Transaction Results
<img width="1920" height="1080" alt="transaction-results" src="https://github.com/user-attachments/assets/1e9a3d94-8edd-4ed0-9d91-591d1404c69f" />


### SHAP Explainability
<img width="1920" height="1080" alt="shap-explanation" src="https://github.com/user-attachments/assets/487f0994-8644-43f6-bcd6-7a33c4458eca" />


## Dataset

This project uses the [IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/competitions/ieee-fraud-detection/data).

The development sample consists of the first 100,000 consecutive rows from `train_transaction.csv`.

| Dataset Split | Transactions |
|---|---:|
| Training | 70,000 |
| Validation | 10,000 |
| Testing | 20,000 |
| **Total** | **100,000** |

- **Target variable:** `isFraud`
- **Split strategy:** Chronological
- **Preprocessing:** Fitted on training data and applied to validation and test data.
- **Original dataset:** Not included in this repository.

## Tech Stack

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Random Forest, LightGBM
- **Explainability:** SHAP
- **Application:** Streamlit
- **Model Serialization:** Joblib
- **Visualization:** Matplotlib, Seaborn
- **Development:** Jupyter Notebook
- **Version Control:** Git, GitHub

## Model Development

Two machine learning models were evaluated.

| Model | Validation PR-AUC | Role |
|---|---:|---|
| Random Forest | 0.5615 | Baseline |
| LightGBM | **0.6678** | Selected model |

LightGBM achieved a higher validation PR-AUC and was selected as the final model.

Early stopping was used during LightGBM training to help determine the appropriate number of boosting iterations.

## Model Evaluation

The selected LightGBM model was evaluated on the test set.

| Metric | Score |
|---|---:|
| PR-AUC | 0.6126 |
| ROC-AUC | 0.9089 |
| Fraud Precision | 0.55 |
| Fraud Recall | 0.58 |
| Fraud F1-score | 0.57 |

**Evaluation note:** The test set was inspected during earlier Random Forest experimentation. Therefore, it should not be considered a completely untouched holdout set.

## Risk-Based Decision System

Instead of relying on a single classification threshold, PayGuard uses two validation-derived probability thresholds to assign three transaction decisions.

| Fraud Probability | Decision |
|---|---|
| Below 0.0285 | Approve |
| 0.0285 to below 0.1582 | Review |
| 0.1582 or above | Block |

### Test-Set Decision Distribution

| Decision | Transactions |
|---|---:|
| Approve | 18,303 |
| Review | 1,237 |
| Block | 460 |
| **Total** | **20,000** |

These categories represent model-generated risk decisions, not actual payment processing actions.

## Model Explainability

PayGuard integrates **SHAP (SHapley Additive exPlanations)** to interpret model predictions.

SHAP helps identify which input features contribute positively or negatively to an individual transaction's predicted fraud risk.

This provides additional insight into why the model assigns a particular risk score and decision.

## Application Features

- Upload transaction data through CSV files.
- Process large CSV files using chunk-based processing.
- Predict transaction fraud probabilities.
- Assign Approve, Review and Block decisions.
- Analyze transaction risk distributions.
- View individual transaction predictions.
- Generate SHAP-based explanations.
- Download scored transaction results.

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

PayGuard is deployed using **Streamlit Community Cloud**.

**Live Application:** https://payguard-fraud-scorer.streamlit.app

The application loads the saved model and preprocessing pipeline to score uploaded transaction data.

## Limitations

- Model development currently uses a 100,000-row sample of the original dataset.
- Some fraudulent transactions are still classified as low risk.
- Large CSV uploads can take considerable time to process.
- The current application is a fraud-scoring prototype, not a live payment gateway integration.
- The test set was previously inspected during baseline experimentation.

## Future Improvements

- Train and evaluate models using a larger portion of the dataset.
- Improve fraud detection recall while managing false positives.
- Explore probability calibration.
- Strengthen temporal validation and testing.
- Optimize large-file upload and scoring performance.
- Introduce model monitoring and performance tracking.
- Evaluate the model on additional transaction datasets.

## Project Status

**Core model development, evaluation, explainability and Streamlit deployment completed.**

Further model improvements, performance optimization and additional validation are ongoing.
