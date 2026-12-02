from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

app = FastAPI(title="Telco Customer Churn Prediction API")

artifacts = joblib.load("churn_model.pkl")
model = artifacts["model"]
scaler = artifacts["scaler"]
model_columns = artifacts["columns"]


class CustomerData(BaseModel):
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    Contract: str
    InternetService: str
    TotalServices: int


@app.get("/")
def home():
    return {"message": "Telco Churn API is Running! Go to /docs to test it."}


@app.post("/predict")
def predict_churn(data: CustomerData):
    input_dict = data.model_dump()
    input_dict["ChargeRatio"] = input_dict["MonthlyCharges"] / (input_dict["TotalCharges"] + 1)

    df_input = pd.DataFrame([input_dict])
    df_input = pd.get_dummies(df_input)
    df_input = df_input.reindex(columns=model_columns, fill_value=0)

    scaled_data = scaler.transform(df_input)
    prediction = model.predict(scaled_data)[0]
    probability = model.predict_proba(scaled_data)[0][1]

    return {
        "churn_prediction": "Yes (High Risk)" if prediction == 1 else "No (Safe)",
        "churn_probability": f"{round(probability * 100, 2)}%",
        "recommendation": "Send retention discount offer immediately!" if prediction == 1 else "No action needed."
    }