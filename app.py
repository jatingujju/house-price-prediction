# =========================
# 1. IMPORT LIBRARIES
# =========================
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =========================
# 2. PAGE CONFIG
# =========================
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

# =========================
# 3. CUSTOM CSS (COLORFUL UI)
# =========================
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .title {
        font-size: 40px;
        font-weight: bold;
        color: #2c3e50;
    }
    .card {
        padding: 20px;
        border-radius: 15px;
        background: linear-gradient(135deg, #74ebd5, #ACB6E5);
        color: black;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# =========================
# 4. LOAD MODEL
# =========================
model = joblib.load("models/house_price_model.pkl")

# =========================
# 5. TITLE
# =========================
st.markdown('<p class="title">🏠 House Price Prediction App</p>', unsafe_allow_html=True)
st.write("Predict house prices using Machine Learning")

# =========================
# 6. USER INPUT
# =========================
st.sidebar.header("📌 Enter House Details")

OverallQual = st.sidebar.slider("Overall Quality", 1, 10, 5)
GrLivArea = st.sidebar.number_input("Living Area (sq ft)", 500, 5000, 1500)
GarageCars = st.sidebar.slider("Garage Capacity", 0, 4, 1)
TotalBsmtSF = st.sidebar.number_input("Basement Area", 0, 3000, 800)
FullBath = st.sidebar.slider("Bathrooms", 0, 4, 2)
YearBuilt = st.sidebar.number_input("Year Built", 1900, 2026, 2000)

# =========================
# 7. CREATE INPUT DATA
# =========================
input_df = pd.DataFrame({
    "OverallQual": [OverallQual],
    "GrLivArea": [GrLivArea],
    "GarageCars": [GarageCars],
    "TotalBsmtSF": [TotalBsmtSF],
    "FullBath": [FullBath],
    "YearBuilt": [YearBuilt]
})

# Feature Engineering
input_df["HouseAge"] = 2026 - input_df["YearBuilt"]

# =========================
# 8. MATCH TRAINING FEATURES (FIXED)
# =========================
X_train = pd.read_csv("outputs/X_train.csv")
columns = X_train.columns

# Create 1 row with all features = 0
input_processed = pd.DataFrame(
    np.zeros((1, len(columns))),
    columns=columns
)

# Fill available inputs
for col in input_df.columns:
    if col in input_processed.columns:
        input_processed[col] = input_df[col].values[0]

# =========================
# 9. PREDICTION
# =========================
if st.button("🔍 Predict Price"):

    prediction = model.predict(input_processed)[0]

    st.markdown(f"""
        <div class="card">
        <h2>💰 Predicted Price</h2>
        <h1>${prediction:,.2f}</h1>
        </div>
    """, unsafe_allow_html=True)

    # Extra insights
    if OverallQual >= 8:
        st.success("🏆 High quality house → Higher price expected")

    if GrLivArea > 2000:
        st.info("📏 Large living area increases value")

    if GarageCars >= 2:
        st.warning("🚗 Good garage capacity adds value")

# =========================
# 10. SHOW INPUT
# =========================
st.subheader("📊 Input Summary")
st.write(input_df)