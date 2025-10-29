# -----------------------------
# 🏠 House Price Prediction Model Trainer
# -----------------------------
import pandas as pd
import numpy as np
import joblib
import math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
print("📂 Loading dataset...")
df = pd.read_csv("housing.csv")  # Make sure your file is in the same folder
print("Dataset loaded. Shape:", df.shape)

print("\n📊 Info:")
print(df.info())

print("\n📈 Summary statistics:")
print(df.describe())

# -----------------------------
# 2️⃣ Feature Engineering
# -----------------------------
# Define features and target
X = df.drop("PRICE", axis=1)
y = df["PRICE"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n🔹 Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# -----------------------------
# 3️⃣ Scale Features
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 4️⃣ Define Helper Function
# -----------------------------
def print_metrics(y_true, y_pred, model_name):
    """Print regression evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)  # FIXED ✅ - works in all sklearn versions
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n📊 {model_name} Performance:")
    print(f"MAE  : {mae:.3f}")
    print(f"RMSE : {rmse:.3f}")
    print(f"R²   : {r2:.3f}")

# -----------------------------
# 5️⃣ Train Linear Regression
# -----------------------------
print("\n🚀 Training Linear Regression model (baseline)...")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)
print_metrics(y_test, y_pred_lr, "Linear Regression")

# -----------------------------
# 6️⃣ Train Random Forest
# -----------------------------
print("\n🌲 Training Random Forest Regressor...")
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
print_metrics(y_test, y_pred_rf, "Random Forest Regressor")

# -----------------------------
# 7️⃣ Save Model
# -----------------------------
model_path = "house_price_model_rf.pkl"
joblib.dump(rf_model, model_path)
print(f"\n✅ Model saved successfully as '{model_path}'")

# Save scaler too (optional for Streamlit)
scaler_path = "scaler.pkl"
joblib.dump(scaler, scaler_path)
print(f"✅ Scaler saved as '{scaler_path}'")

print("\n🎯 Training completed successfully!")
