# =========================
# 1. IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================
# 2. LOAD DATA
# =========================

BASE_DIR = os.path.dirname(__file__)

X_train = pd.read_csv(os.path.join(BASE_DIR, "outputs", "X_train.csv"))
X_test = pd.read_csv(os.path.join(BASE_DIR, "outputs", "X_test.csv"))
y_train = pd.read_csv(os.path.join(BASE_DIR, "outputs", "y_train.csv")).values.ravel()
y_test = pd.read_csv(os.path.join(BASE_DIR, "outputs", "y_test.csv")).values.ravel()

print("✅ Data Loaded")

# =========================
# 3. LINEAR REGRESSION
# =========================

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

# =========================
# 4. RANDOM FOREST
# =========================

rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

# =========================
# 5. EVALUATION FUNCTION
# =========================

def evaluate_model(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n📊 {name} Performance:")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R2   : {r2:.4f}")

    return rmse

# =========================
# 6. EVALUATE MODELS
# =========================

rmse_lr = evaluate_model("Linear Regression", y_test, y_pred_lr)
rmse_rf = evaluate_model("Random Forest", y_test, y_pred_rf)

# =========================
# 7. SELECT BEST MODEL
# =========================

if rmse_rf < rmse_lr:
    best_model = rf
    model_name = "Random Forest"
else:
    best_model = lr
    model_name = "Linear Regression"

print(f"\n🏆 Best Model: {model_name}")

# =========================
# 8. SAVE MODEL
# =========================

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/house_price_model.pkl")

print("✅ Model saved in models/house_price_model.pkl")

# =========================
# DONE
# =========================
print("🚀 Model Training Completed")