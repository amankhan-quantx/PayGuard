\# PayGuard — Payment Fraud Scoring System



PayGuard is a machine learning project designed to identify potentially fraudulent payment transactions.



The system aims to:

\- Predict the probability of a transaction being fraudulent.

\- Assign a risk score to each transaction.

\- Classify transactions as \*\*Approve\*\*, \*\*Review\*\*, or \*\*Block\*\*.

\- Explain the factors contributing to a fraud prediction.



\## Dataset



This project uses the \[IEEE-CIS Fraud Detection dataset](https://www.kaggle.com/competitions/ieee-fraud-detection/data).



The initial development uses the first 100,000 consecutive rows from `train\_transaction.csv`.



The original dataset is not included in this repository.



\## Tech Stack



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Matplotlib and Seaborn

\- Jupyter Notebook



\## Project Structure



```text

PayGuard/

├── data/

│   └── README.md

├── notebooks/

│   └── exploration.ipynb

├── models/

├── reports/

├── src/

├── .gitignore

├── requirements.txt

└── README.md

```



\## Current Progress



\*\*Day 1 — Exploratory Data Analysis (EDA)\*\*



\- Dataset loading and initial inspection.

\- Target variable analysis.

\- Class imbalance investigation.

\- Numerical and categorical feature analysis.

\- Missing-value analysis.



\## Planned Work



\- Data preprocessing and feature engineering.

\- Random Forest model training.

\- Chronological train-test evaluation.

\- Fraud risk scoring and decision thresholds.

\- Model interpretation and explainability.



\## Project Status



Currently under development.

