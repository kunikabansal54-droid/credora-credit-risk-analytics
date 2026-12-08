import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine

st.set_page_config(page_title="Credora Finance | Credit Risk Platform", layout="wide")
DB_URL = "postgresql+psycopg2://postgres:admin@localhost:5432/credora_risk"

@st.cache_data
def load_data():
    engine = create_engine(DB_URL)
    loans = pd.read_sql("SELECT * FROM loan_applications", engine)
    customers = pd.read_sql("SELECT * FROM customers", engine)
    credit = pd.read_sql("SELECT * FROM credit_history", engine)
    scored = pd.read_sql("SELECT * FROM scored_customers", engine)
    return loans, customers, credit, scored

loans, customers, credit, scored = load_data()
merged = (
    loans.merge(customers[["customer_id", "state", "city"]], on="customer_id", how="left")
         .merge(scored[["customer_id", "risk_category", "risk_score", "default_prob"]], on="customer_id", how="left")
)
merged["month"] = pd.to_datetime(merged["application_date"]).dt.to_period("M").astype(str)

st.title("Credora Finance — Credit Risk & Loan Approval Analytics Platform")

# Sidebar Portfolio Filters
st.sidebar.header("Portfolio Filters")
all_types = sorted(merged["loan_type"].dropna().unique())
all_states = sorted(merged["state"].dropna().unique())
all_risks = ["Low Risk", "Medium Risk", "High Risk"]

loan_types = st.sidebar.multiselect("Loan Type", all_types, default=all_types)
states = st.sidebar.multiselect("State / Region", all_states, default=all_states)
risk_cats = st.sidebar.multiselect("Risk Category", all_risks, default=all_risks)

f_df = merged[
    merged["loan_type"].isin(loan_types)
    & merged["state"].isin(states)
    & merged["risk_category"].isin(risk_cats)
]

# Executive KPI Row
decided = f_df[f_df["approval_status"].isin(["Approved", "Rejected"])]
disbursed = f_df[f_df["disbursed_flag"] == 1]
approval_rate = (decided["approval_status"] == "Approved").mean() * 100 if len(decided) else 0.0
default_rate = disbursed["loan_default"].mean() * 100 if len(disbursed) else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Applications", f"{len(f_df):,}")
c2.metric("Loan Approval Rate", f"{approval_rate:.1f}%")
c3.metric("Observed Default Rate", f"{default_rate:.1f}%")
c4.metric("Disbursed Book (₹ Cr)", f"₹{disbursed['approved_amount'].sum() / 1e7:.2f} Cr")

st.divider()

# Row 1: Approval Trend, Default Rate by Loan Type, Customer Risk Distribution
col1, col2, col3 = st.columns(3)
with col1:
    m_app = (
        f_df.assign(is_approved=(f_df["approval_status"] == "Approved").astype(int))
        .groupby("month", as_index=False)["is_approved"].mean()
    )
    m_app["Approval Rate (%)"] = m_app["is_approved"] * 100
    st.plotly_chart(px.line(m_app, x="month", y="Approval Rate (%)", title="1. Monthly Approval Rate Trend"), use_container_width=True)

with col2:
    d_type = disbursed.groupby("loan_type", as_index=False)["loan_default"].mean()
    d_type["Default Rate (%)"] = d_type["loan_default"] * 100
    st.plotly_chart(px.bar(d_type, x="loan_type", y="Default Rate (%)", title="2. Default Rate by Loan Type"), use_container_width=True)

with col3:
    r_dist = scored[scored["state"].isin(states) & scored["risk_category"].isin(risk_cats)]["risk_category"].value_counts().reset_index()
    r_dist.columns = ["risk_category", "count"]
    st.plotly_chart(px.pie(r_dist, names="risk_category", values="count", hole=0.45, title="3. Customer Risk Distribution"), use_container_width=True)

# Row 2: Credit Score Distribution & Geographic Volume
col4, col5 = st.columns(2)
with col4:
    st.plotly_chart(px.histogram(credit, x="credit_score", nbins=30, title="4. Bureau Credit Score Distribution (300–900)"), use_container_width=True)
with col5:
    geo = f_df.groupby("state", as_index=False)["requested_amount"].sum().sort_values("requested_amount", ascending=False)
    st.plotly_chart(px.bar(geo, x="state", y="requested_amount", title="5. Geographic Loan Volume by State (INR)"), use_container_width=True)

# Row 3: Monthly Loan Applications & Approval vs Rejection Trends
col6, col7 = st.columns(2)
with col6:
    m_vol = f_df.groupby("month", as_index=False)["application_id"].count().rename(columns={"application_id": "Applications"})
    st.plotly_chart(px.bar(m_vol, x="month", y="Applications", title="6. Monthly Loan Applications"), use_container_width=True)
with col7:
    status_m = f_df.groupby(["month", "approval_status"], as_index=False)["application_id"].count().rename(columns={"application_id": "Count"})
    st.plotly_chart(px.bar(status_m, x="month", y="Count", color="approval_status", barmode="stack", title="7. Approval vs Rejection Trends"), use_container_width=True)

st.divider()

# Row 4: High-Risk Customer Watchlist
st.subheader("8. High-Risk Customer Watchlist (0–100 Risk Score)")
watchlist = scored[scored["state"].isin(states) & scored["risk_category"].isin(risk_cats)].sort_values("risk_score", ascending=False)
st.dataframe(watchlist, use_container_width=True)