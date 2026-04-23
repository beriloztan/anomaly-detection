
# Credit Card Fraud Detection

An end-to-end anomaly detection project that identifies fraudulent credit card transactions using both unsupervised and supervised machine learning techniques, with an interactive Streamlit dashboard.

## Problem
Credit card fraud is a critical issue in financial systems. With highly imbalanced data (only 0.17% fraud), traditional classification approaches fail. This project compares an unsupervised approach (Isolation Forest) with a supervised approach (Random Forest) to detect anomalies effectively.

## Dataset
- **Source:** Kaggle — Credit Card Fraud Detection (ULB Machine Learning Group)
- **Size:** 284,807 transactions, 492 fraudulent (0.17%)
- **Features:** 28 PCA-transformed features (V1–V28), Amount, Time

## Approach

### 1. Exploratory Data Analysis
- Visualized class imbalance — 99.8% normal vs 0.17% fraudulent
- Analyzed transaction amount distribution — fraudulent transactions cluster in the $0–$100 range
- Identified key statistical differences between fraud and normal transactions

### 2. Models

| Model | Type | Fraud Recall | Fraud F1 |
|---|---|---|---|
| Isolation Forest | Unsupervised | 0.27 | 0.27 |
| Random Forest | Supervised | 0.76 | 0.85 |

- **Isolation Forest** detects anomalies without using labels — useful when labeled data is unavailable
- **Random Forest** with `class_weight='balanced'` significantly outperforms, achieving 0.85 F1 on fraud class
- **Key insight:** V14 is the most important feature for fraud detection

### 3. Handling Class Imbalance
- Used `class_weight='balanced'` in Random Forest
- Used `contamination` parameter in Isolation Forest matching real fraud rate
- Evaluated with Precision, Recall, and F1 — not accuracy

## Key Findings
- Fraudulent transactions are concentrated in low amounts ($0–$100) — fraudsters avoid detection by making small transactions
- V14, V10, and V4 are the top predictors of fraud
- Random Forest catches 74 out of 98 fraudulent transactions in the test set with only 3 false alarms

## Installation

```bash
pip install -r requirements.txt
streamlit run dashboard.py
Project Structure
anomaly-detection/
├── data/
│   ├── creditcard.csv
│   └── creditcard_clean.csv
├── notebooks/
│   ├── 1_EDA.ipynb
│   └── 2_Model.ipynb
├── dashboard.py
├── requirements.txt
└── README.md
Tech Stack
Python • pandas • scikit-learn • Streamlit • Plotly