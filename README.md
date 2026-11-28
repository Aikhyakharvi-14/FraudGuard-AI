
# FraudGuard AI

## 🚀 Live Demo

**Try FraudGuard AI online:**

[Launch FraudGuard AI](https://fraudguard-ai-bz73p7c7xapp5uzhmealmsj.streamlit.app/)

Explore real-time transaction fraud detection, bulk CSV analysis, risk analytics, SHAP explainability, and prediction history.

### Intelligent Financial Transaction Fraud Detection and Risk Analytics Platform

FraudGuard AI is a machine learning-based application designed to identify potentially fraudulent financial transactions and support risk analysis through an interactive dashboard.

The project uses supervised machine learning, anomaly detection concepts, and Explainable AI to analyse transaction patterns and estimate fraud risk.

## Project Objectives
- Detect potentially fraudulent financial transactions.
- Compare multiple machine learning algorithms.
- Address class imbalance in fraud detection.
- Evaluate models using precision, recall, F1-score, ROC-AUC and PR-AUC.
- Explain model predictions using SHAP.
- Provide an interactive dashboard for transaction analysis.

## Key Features
- Interactive fraud detection dashboard.
- Single transaction fraud prediction.
- Bulk CSV transaction analysis.
- Fraud probability and risk-level classification.
- Risk analytics and visualisations.
- Model performance comparison.
- SHAP-based Explainable AI.
- SQLite prediction history.
- CSV and Excel report downloads.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- SHAP
- Streamlit
- Plotly
- Matplotlib and Seaborn
- SQLite
- Jupyter Notebook

## Machine Learning Models
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost
5. Isolation Forest

## Dataset
European Credit Card Fraud Detection dataset.

The dataset contains anonymised transaction features. Features V1 to V28 are PCA-transformed variables.

The dataset is highly imbalanced, so fraud detection performance is evaluated using fraud-class precision, recall, F1-score and PR-AUC rather than accuracy alone.

## Final Model Performance
The selected Random Forest model achieved the following results on the held-out test set:

| Metric | Result |
|---|---:|
| Precision | 81.43% |
| Recall | 77.03% |
| F1-score | 79.17% |
| ROC-AUC | 98.81% |
| PR-AUC | 81.42% |

The classification threshold was selected using a separate validation set.

## Project Structure
```text
Fraud_Guard_AI/
├── data/
├── notebooks/
├── src/
├── models/
├── reports/
├── app/
│   ├── app.py
│   └── database.py
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Application

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Ensure the trained model files are available in the models folder.
5. Run the Streamlit application:

```bash
python -m streamlit run app/app.py
```

## Important Note
This project is an academic machine learning demonstration. Its predictions are risk indicators and should not be treated as definitive proof of fraud or as a replacement for professional financial review.

## Future Enhancements
- Real-time transaction monitoring.
- Integration with secure financial data sources.
- Advanced model optimisation.
- Cloud deployment.
- User authentication and role-based access.

---
**Project:** FraudGuard AI  
**Domain:** Data Science | Machine Learning | Financial Fraud Detection
