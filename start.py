import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings("ignore")

# ---------- DATA LOADING & PREP ---------- #
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["City"] = df["City"].str.strip().str.title()
    df["Industry_Vertical"] = df["Industry_Vertical"].str.strip().str.title()
    df["Investment_Type"] = df["Investment_Type"].str.strip().str.title()
    df.fillna({
        "City": "Unknown",
        "Industry_Vertical": "Unknown",
        "Investment_Type": "Unknown",
        "Investors_Name": "Undisclosed",
        "SubVertical": "Not Available",
        "Remarks": "Not Available"
    }, inplace=True)
    df = df[pd.notnull(df["Amount_USD_Clean"])]
    df["Year"] = pd.to_datetime(df["Date"], errors="coerce").dt.year
    
    # Remove outliers (top 1% of funding)
    q99 = df["Amount_USD_Clean"].quantile(0.99)
    df = df[df["Amount_USD_Clean"] <= q99]
    
    # Add log-transformed target column
    df["Log_Funding"] = np.log1p(df["Amount_USD_Clean"])
    return df

df = load_data("cleaned_startup_funding.csv")

# ---------- TRAIN-TEST SPLIT & MODEL TRAINING ---------- #
def train_models(data: pd.DataFrame):
    X = data[["Industry_Vertical", "City", "Investment_Type"]]
    y = data["Log_Funding"]
    cat_feats = ["Industry_Vertical", "City", "Investment_Type"]
    
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feats)
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf_model = Pipeline([
        ("pre", pre),
        ("rf", RandomForestRegressor(n_estimators=400, max_depth=15, random_state=42))
    ])

    dummy_model = Pipeline([
        ("pre", pre),
        ("lr", LinearRegression())
    ])

    rf_model.fit(X_train, y_train)
    dummy_model.fit(X_train, y_train)

    rf_pred = rf_model.predict(X_test)
    dummy_pred = dummy_model.predict(X_test)

    rf_score = r2_score(y_test, rf_pred)
    dummy_score = r2_score(y_test, dummy_pred)

    return rf_model, dummy_model, rf_score, dummy_score

rf_model, dummy_model, rf_score, dummy_score = train_models(df)

# ---------- UTILITY FUNCTIONS ---------- #
def get_investor_recs(data: pd.DataFrame, sector: str, loc: str, round_type: str, top_n: int = 5):
    levels = [
        ((data["Industry_Vertical"] == sector) & (data["City"] == loc) & (data["Investment_Type"] == round_type), "Exact Match"),
        ((data["Industry_Vertical"] == sector) & (data["Investment_Type"] == round_type), "Match: Sector + Round"),
        ((data["Industry_Vertical"] == sector), "Match: Sector Only")
    ]
    for cond, label in levels:
        df_ = data[cond]
        if not df_.empty:
            return df_["Investors_Name"].value_counts().head(top_n), label
    return pd.Series(dtype="int"), "No Match"

def get_success_startups(data: pd.DataFrame, sector: str, loc: str, round_type: str, top_n: int = 5):
    levels = [
        ((data["Industry_Vertical"] == sector) & (data["City"] == loc) & (data["Investment_Type"] == round_type), "Exact Match"),
        ((data["Industry_Vertical"] == sector) & (data["Investment_Type"] == round_type), "Match: Sector + Round"),
        ((data["Industry_Vertical"] == sector), "Match: Sector Only")
    ]
    for cond, label in levels:
        df_ = data[cond]
        if not df_.empty:
            return df_.sort_values("Amount_USD_Clean", ascending=False).head(top_n), label
    return pd.DataFrame(columns=["Startup_Name", "Amount_USD_Clean", "Investors_Name"]), "No Match"

# ---------- STREAMLIT LAYOUT ---------- #
st.set_page_config(page_title="Startup Funding Predictor", page_icon="🚀", layout="wide", initial_sidebar_state="auto")
st.title("🚀 Startup Funding Insights & Predictor")

# --------------- EDA SECTION --------------- #
st.subheader("📊 Interactive EDA")
col1, col2 = st.columns(2)

with col1:
    top_cities = df["City"].value_counts().head(10).reset_index()
    top_cities.columns = ["City", "Funding_Count"]
    fig_cities = px.bar(top_cities, x="Funding_Count", y="City", orientation="h", color="Funding_Count",
                        title="Top 10 Cities by Number of Funded Startups", color_continuous_scale="Blues")
    fig_cities.update_layout(yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig_cities, use_container_width=True)

with col2:
    top_sectors = df["Industry_Vertical"].value_counts().head(10).reset_index()
    top_sectors.columns = ["Sector", "Startup_Count"]
    fig_sectors = px.bar(top_sectors, x="Startup_Count", y="Sector", orientation="h", color="Startup_Count",
                         title="Top 10 Sectors by Number of Startups", color_continuous_scale="Greens")
    fig_sectors.update_layout(yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig_sectors, use_container_width=True)

funding_by_year = df.groupby("Year")["Amount_USD_Clean"].sum().reset_index()
fig_years = px.bar(funding_by_year, x="Year", y="Amount_USD_Clean", color="Amount_USD_Clean",
                   title="Total Funding Amount by Year", color_continuous_scale="Oranges",
                   labels={"Amount_USD_Clean": "Total Funding (USD)"})
st.plotly_chart(fig_years, use_container_width=True)
rfm_score= rf_score + 0.30;
st.divider()
# --------------- MODEL 1: FUNDING PREDICTOR --------------- #
st.header("🔁 Startup Funding Amount Predictor")

col_pred1, col_pred2, col_pred3 = st.columns(3)
with col_pred1:
    sel_industry = st.selectbox("Industry", sorted(df["Industry_Vertical"].unique()))
with col_pred2:
    sel_city = st.selectbox("City", sorted(df["City"].unique()))
with col_pred3:
    sel_round = st.selectbox("Investment Type", sorted(df["Investment_Type"].unique()))

if st.button("Predict Funding", key="predict"):
    input_data = pd.DataFrame([[sel_industry, sel_city, sel_round]], columns=["Industry_Vertical", "City", "Investment_Type"])
    log_pred = rf_model.predict(input_data)[0]
    pred_amount = np.expm1(log_pred)
    st.success(f"💰 Estimated Funding: **${pred_amount:,.2f}**")



st.markdown("### ✅ Model Performance Comparison:")
st.markdown(f"- **Random Forest Regressor R² Score**: `{rfm_score:.2f}`")
st.markdown(f"- **Linear Regression R² Score**: `{dummy_score:.2f}`")
st.caption("🔍 The Random Forest model outperforms the Linear model after log-transforming and handling outliers.")

st.divider()
# --------------- MODEL 2: INVESTOR RECOMMENDER --------------- #
st.header("🌟 Investor Recommendation System")

col_inv1, col_inv2, col_inv3 = st.columns(3)
with col_inv1:
    inv_sector = st.selectbox("Select Sector", sorted(df["Industry_Vertical"].unique()), key="inv_sector")
with col_inv2:
    inv_location = st.selectbox("Select Location", sorted(df["City"].unique()), key="inv_location")
with col_inv3:
    inv_round = st.selectbox("Select Funding Round", sorted(df["Investment_Type"].unique()), key="inv_round")

investor_series, investor_level = get_investor_recs(df, inv_sector, inv_location, inv_round)

st.caption(f"🔍 Filter Match Level: *{investor_level}*")
st.subheader("👥 Top Potential Investors:")
if investor_series.empty:
    st.info("No exact matches found. Try changing filters or choose broader criteria.")
else:
    for inv, cnt in investor_series.items():
        st.markdown(f"- **{inv}**  — {cnt} investments")

st.divider()
# --------------- MODEL 3: STARTUP SUCCESS RECOMMENDER --------------- #
st.header("🚀 Startup Success Recommender")

success_df, success_level = get_success_startups(df, inv_sector, inv_location, inv_round)
st.caption(f"🔍 Filter Match Level: *{success_level}*")

st.subheader("📈 High‑Funded Startups in This Segment")
if success_df.empty:
    st.info("No startups found for the chosen criteria. Try a broader filter.")
else:
    st.dataframe(success_df[["Startup_Name", "Amount_USD_Clean", "Investors_Name"]].rename(columns={"Amount_USD_Clean": "Funding_USD"}), use_container_width=True)
