import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

DB_URL = "postgresql+psycopg2://postgres:admin@localhost:5432/credora_risk"

def main():
    engine = create_engine(DB_URL)
    customers = pd.read_sql("SELECT * FROM customers", engine)
    credit = pd.read_sql("SELECT * FROM credit_history", engine)
    loans = pd.read_sql("SELECT * FROM loan_applications", engine)
    txns = pd.read_sql("SELECT * FROM transactions", engine)

    # 1. Aggregate transactions to customer level (prevents row duplication)
    txns["inflow"] = np.where(txns["transaction_type"] == "Credit", txns["amount"], 0.0)
    txns["outflow"] = np.where(txns["transaction_type"] == "Debit", txns["amount"], 0.0)
    txns["emi_amt"] = np.where(txns["category"] == "EMI", txns["amount"], 0.0)

    txn_agg = txns.groupby("customer_id", as_index=False).agg(
        txn_count=("transaction_id", "count"),
        total_inflow=("inflow", "sum"),
        total_outflow=("outflow", "sum"),
        emi_outflow=("emi_amt", "sum"),
        avg_balance=("balance_after", "mean"),
    )
    txn_agg["net_cash_flow"] = txn_agg["total_inflow"] - txn_agg["total_outflow"]
    txn_agg["inflow_to_outflow_ratio"] = txn_agg["total_inflow"] / (txn_agg["total_outflow"] + 1.0)

    # 2. Merge tables on customer_id
    df = (
        loans.merge(customers, on="customer_id", how="left")
             .merge(credit.drop(columns=["as_of_date"], errors="ignore"), on="customer_id", how="left")
             .merge(txn_agg, on="customer_id", how="left")
    )

    # 3. Domain feature engineering
    df["application_date"] = pd.to_datetime(df["application_date"])
    df["customer_since"] = pd.to_datetime(df["customer_since"])
    df["tenure_months"] = ((df["application_date"] - df["customer_since"]).dt.days / 30.0).clip(lower=0)
    df["debt_to_limit_ratio"] = df["total_outstanding_debt"] / (df["total_credit_limit"] + 1.0)
    df["loan_to_income_ratio"] = df["requested_amount"] / (df["annual_income"] + 1.0)
    df["total_late_payments"] = df["num_late_payments_30d"] + df["num_late_payments_90d"]

    txn_cols = ["txn_count", "total_inflow", "total_outflow", "emi_outflow", "avg_balance", "net_cash_flow", "inflow_to_outflow_ratio"]
    df[txn_cols] = df[txn_cols].fillna(0)

    # Drop PII & post-decision leakage columns
    drop_cols = [
        "first_name", "last_name", "date_of_birth", "email", "phone",
        "credit_id", "application_date", "customer_since",
        "approval_status", "approved_amount", "decision_date", "disbursed_flag"
    ]
    model_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # 4. Train on disbursed loans where loan_default is observed
    train_data = model_df[model_df["loan_default"].notna()].copy()
    X = train_data.drop(columns=["application_id", "customer_id", "loan_default"])
    y = train_data["loan_default"].astype(int)

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=10, class_weight="balanced", random_state=42),
        "XGBoost": XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=42),
    }

    print("\n--- MODEL EVALUATION METRICS ---")
    best_auc, best_name, best_pipe = -1, None, None
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.50).astype(int)
        auc = roc_auc_score(y_test, probs)
        rec = recall_score(y_test, preds)
        print(f"{name:20s} | ROC-AUC: {auc:.4f} | Recall: {rec:.4f} | Precision: {precision_score(y_test, preds):.4f} | F1: {f1_score(y_test, preds):.4f} | Acc: {accuracy_score(y_test, preds):.4f}")
        if auc > best_auc:
            best_auc, best_name, best_pipe = auc, name, pipe

    print(f"\nChampion Model: {best_name} (ROC-AUC = {best_auc:.4f})")
    joblib.dump(best_pipe, "models/default_model.pkl")
    print("Saved model to models/default_model.pkl")

    # 5. Score all applications & generate 0-100 Risk Score
    all_X = model_df.drop(columns=["application_id", "customer_id", "loan_default"])
    df["default_prob"] = best_pipe.predict_proba(all_X)[:, 1]
    df["risk_score"] = (df["default_prob"] * 100).round().astype(int).clip(0, 100)
    df["risk_category"] = pd.cut(
        df["risk_score"], bins=[-1, 33, 66, 100], labels=["Low Risk", "Medium Risk", "High Risk"]
    ).astype(str)

    # Save customer-level risk scores back to PostgreSQL
    scored_cust = (
        df.sort_values("risk_score", ascending=False)
        .groupby("customer_id", as_index=False)
        .first()[["customer_id", "first_name", "last_name", "city", "state", "annual_income", "credit_score", "default_prob", "risk_score", "risk_category"]]
    )
    scored_cust.to_sql("scored_customers", engine, if_exists="replace", index=False)
    print(f"Saved {len(scored_cust):,} scored customers to PostgreSQL table 'scored_customers'!")

main()