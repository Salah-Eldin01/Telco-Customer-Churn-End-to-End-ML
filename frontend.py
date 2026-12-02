import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📊", layout="centered")

artifacts = joblib.load("churn_model.pkl")
model = artifacts["model"]
scaler = artifacts["scaler"]
model_columns = artifacts["columns"]

st.title("📊 Telco Customer Churn Prediction")
st.write("أدخل بيانات العميل لتوقع احتمالية تركه للشركة واقتراح الإجراء المناسب فوراً.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    tenure = st.number_input("مدة الاشتراك بالشهور (Tenure)", min_value=0, max_value=100, value=2)
    monthly_charges = st.number_input("الفاتورة الشهرية (Monthly Charges $)", min_value=0.0, max_value=200.0, value=95.5)
    total_charges = st.number_input("إجمالي المدفوعات (Total Charges $)", min_value=0.0, max_value=10000.0, value=191.0)

with col2:
    contract = st.selectbox("نوع العقد (Contract)", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("نوع الإنترنت (Internet Service)", ["Fiber optic", "DSL", "No"])
    total_services = st.slider("عدد الخدمات الإضافية (Total Services)", min_value=0, max_value=6, value=1)

st.divider()

if st.button("🔍 توقع حالة العميل (Predict Churn)", use_container_width=True):
    charge_ratio = monthly_charges / (total_charges + 1)
    input_dict = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Contract": contract,
        "InternetService": internet_service,
        "TotalServices": total_services,
        "ChargeRatio": charge_ratio,
    }

    df_input = pd.DataFrame([input_dict])
    df_input = pd.get_dummies(df_input)
    df_input = df_input.reindex(columns=model_columns, fill_value=0)

    scaled_data = scaler.transform(df_input)
    prediction = model.predict(scaled_data)[0]
    probability = model.predict_proba(scaled_data)[0][1]

    if prediction == 1:
        st.error("🚨 **تحذير: العميل معرض لترك الشركة (High Risk)**")
        st.metric(label="نسبة احتمالية المغادرة", value=f"{probability * 100:.2f}%")
        st.warning("💡 **التوصية:** ابعتله عرض خصم أو باقة ترقية فوراً للحفاظ عليه!")
    else:
        st.success("✅ **الوضع آمن: العميل مستمر مع الشركة (Safe)**")
        st.metric(label="نسبة احتمالية المغادرة", value=f"{probability * 100:.2f}%")
        st.info("💡 **التوصية:** العميل مستقر، لا حاجة لإجراء عاجل.")