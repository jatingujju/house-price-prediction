# =========================
# 1. IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# =========================
# 2. LOAD DATA
# =========================
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "houses.csv")

df = pd.read_csv(DATA_PATH)

print("✅ Data Loaded")

# =========================
# 3. DROP UNNECESSARY COLUMN
# =========================
if "Id" in df.columns:
    df.drop("Id", axis=1, inplace=True)

# =========================
# 4. TARGET VARIABLE
# =========================
y = df["SalePrice"]
X = df.drop("SalePrice", axis=1)

# =========================
# 5. HANDLE MISSING VALUES
# =========================

# Numerical columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns

# Fill numeric missing with median
X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# Categorical columns
cat_cols = X.select_dtypes(include=["object"]).columns

# Fill categorical missing with "Missing"
X[cat_cols] = X[cat_cols].fillna("Missing")

print("✅ Missing values handled")

# =========================
# 6. FEATURE ENGINEERING
# =========================

# House Age
X["HouseAge"] = 2026 - X["YearBuilt"]

# Remodel Age
X["RemodelAge"] = 2026 - X["YearRemodAdd"]

# Total Bathrooms
X["TotalBath"] = X["FullBath"] + (0.5 * X["HalfBath"])

print("✅ Feature Engineering done")

# =========================
# 7. ENCODING
# =========================

# One-hot encoding
X = pd.get_dummies(X, drop_first=True)

print("✅ Encoding done")

# =========================
# 8. FEATURE SCALING
# =========================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Save scaler
os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/scaler.pkl")

print("✅ Scaling done")

# =========================
# 9. TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("Train Shape:", X_train.shape)
print("Test Shape:", X_test.shape)

# =========================
# 10. SAVE FILES
# =========================

os.makedirs("outputs", exist_ok=True)

pd.DataFrame(X_train).to_csv("outputs/X_train.csv", index=False)
pd.DataFrame(X_test).to_csv("outputs/X_test.csv", index=False)

y_train.to_csv("outputs/y_train.csv", index=False)
y_test.to_csv("outputs/y_test.csv", index=False)

print("✅ Data saved successfully")

# =========================
# DONE
# =========================
print("🚀 Preprocessing Completed")