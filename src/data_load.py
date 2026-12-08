import pandas as pd
from sqlalchemy import create_engine, text

engine = create_engine("postgresql+psycopg2://postgres:admin@localhost:5432/credora_risk")

def load_all():
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS transactions, loan_applications, credit_history, customers CASCADE;"))

    files = [
        ("customers", "datasets/customers.csv", "customer_id"),
        ("credit_history", "datasets/credit_history.csv", "credit_id"),
        ("loan_applications", "datasets/loan_applications.csv", "application_id"),
        ("transactions", "datasets/transactions.csv", "transaction_id"),
    ]

    for table, path, pk in files:
        df = pd.read_csv(path)
        df.to_sql(table, engine, if_exists="replace", index=False, chunksize=5000)
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table} ADD PRIMARY KEY ({pk});"))
        print(f"Loaded {len(df):,} rows into {table}")

load_all()