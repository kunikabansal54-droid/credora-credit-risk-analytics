# Credora Finance — Credit Risk & Loan Approval Analytics Platform

End-to-end credit risk analytics, default prediction, and interactive lending dashboard built with *PostgreSQL, **Python (Scikit-Learn & XGBoost), and **Streamlit*.

## Architecture & Key Results
- *PostgreSQL Database (credora_risk):* Normalized relational schema (customers, credit_history, loan_applications, transactions, and scored_customers) storing 57,579+ records and 10 analytical SQL queries.
- *ML Default Prediction & 0–100 Risk Scoring (src/train_pipeline.py):* Evaluates Logistic Regression, Decision Tree, Random Forest, and XGBoost on disbursed loans; selects Logistic Regression (ROC-AUC: 0.7044, Recall: 0.6226) and classifies 3,984 borrowers into *Low Risk (0–33), **Medium Risk (34–66), and **High Risk (67–100)*.
- *Interactive BI Dashboard (dashboard/app.py):* Displays portfolio KPIs (7,500 applications, 46.4% approval rate, 23.4% default rate, ₹441.23 Cr disbursed book), 8 interactive Plotly visualizations, dynamic filters, and a High-Risk Customer Watchlist.

## How to Run
1. Load CSVs into PostgreSQL: python src/data_load.py
2. Train model & score borrowers: python src/train_pipeline.py
3. Launch dashboard: streamlit run dashboard/app.py