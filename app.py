import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

# -----------------------------------------------------
# 1️⃣  Load trained model
# -----------------------------------------------------
MODEL_PATH = "house_price_model_rf.pkl"

st.set_page_config(page_title="🏠 House Price Prediction App", layout="wide")

st.title("🏠 House Price Prediction App")
st.markdown("Upload dataset or enter values manually to predict house prices.")

# Check for model file
if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found! Please run `house.py` first to train and save the model.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Failed to load model file: {e}")
    st.stop()

# -----------------------------------------------------
# 2️⃣  Define input features (same order as training)
# -----------------------------------------------------
feature_names = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM",
    "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"
]

st.sidebar.header("🔧 Enter Feature Values Manually")

def user_input_features():
    data = {}
    for col in feature_names:
        data[col] = st.sidebar.number_input(f"{col}", value=0.0, format="%.4f")
    return pd.DataFrame([data])

# Manual input or file upload
option = st.radio("Choose input method:", ["Manual Entry", "Upload CSV File"])

if option == "Manual Entry":
    input_df = user_input_features()
else:
    uploaded_file = st.file_uploader("Upload your CSV file (must contain all 13 columns)", type=["csv"])
    if uploaded_file:
        input_df = pd.read_csv(uploaded_file)
        st.write("✅ Uploaded dataset preview:")
        st.dataframe(input_df.head())
    else:
        st.warning("Please upload a file to continue.")
        st.stop()

# -----------------------------------------------------
# 3️⃣  Predict prices
# -----------------------------------------------------
if st.button("💡 Predict House Prices"):
    try:
        predictions = model.predict(input_df)
        input_df["Predicted_PRICE"] = predictions
        st.success("✅ Predictions completed!")
        st.dataframe(input_df)

        # -----------------------------------------------------
        # 4️⃣  Visualization
        # -----------------------------------------------------
        st.subheader("📊 Price Prediction Visualization")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(predictions, bins=20, color="skyblue", edgecolor="black")
        ax.set_title("Distribution of Predicted Prices")
        ax.set_xlabel("Predicted Price ($1000s)")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    except Exception as e:
        st.error(f"❌ Error during prediction: {e}")

# -----------------------------------------------------
# 5️⃣  Footer
# -----------------------------------------------------
st.markdown("---")
st.caption("Developed by **Sindhu Metti** | 💻 House Price Prediction using Random Forest Regressor")
