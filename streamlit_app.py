from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# تحديد مكان المشروع
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# مكان الموديل المحفوظ
MODEL_PATH = PROJECT_ROOT / "models" / "car_price_model.joblib"


# إعدادات الصفحة
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered",
)


st.title("Car Price Predictor")
st.write("Predict the selling price of a used car.")


# التأكد من وجود الموديل
if not MODEL_PATH.exists():
    st.error("Model file was not found. Run: python src/train.py")
    st.stop()


# تحميل الموديل
model = joblib.load(MODEL_PATH)


st.subheader("Enter car details")


# نستخدم form حتى يتم التوقع بعد الضغط على الزر فقط
with st.form("car_prediction_form"):
    year = st.number_input(
        "Year",
        min_value=1980,
        max_value=2030,
        value=2016,
        step=1,
    )

    present_price = st.number_input(
        "Present Price",
        min_value=0.0,
        value=6.0,
        step=0.1,
    )

    kms_driven = st.number_input(
        "Kms Driven",
        min_value=0,
        value=30000,
        step=1000,
    )

    owner = st.selectbox(
        "Owner",
        options=[0, 1, 2, 3],
    )

    fuel_type = st.selectbox(
        "Fuel Type",
        options=["Petrol", "Diesel", "CNG"],
    )

    seller_type = st.selectbox(
        "Seller Type",
        options=["Dealer", "Individual"],
    )

    transmission = st.selectbox(
        "Transmission",
        options=["Manual", "Automatic"],
    )

    predict_button = st.form_submit_button("Predict Selling Price")


# تنفيذ التوقع بعد الضغط على الزر
if predict_button:
    input_data = pd.DataFrame(
        [
            {
                "Year": year,
                "Present_Price": present_price,
                "Kms_Driven": kms_driven,
                "Owner": owner,
                "Fuel_Type": fuel_type,
                "Seller_Type": seller_type,
                "Transmission": transmission,
            }
        ]
    )

    prediction = model.predict(input_data)[0]

    st.success(f"Estimated Selling Price: {prediction:.2f} lakh")
