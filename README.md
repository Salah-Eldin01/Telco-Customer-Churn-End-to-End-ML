# 📊 Telco Customer Churn Prediction (End-to-End ML App)

An end-to-end Machine Learning solution that predicts customer churn in the telecommunications industry—taking the workflow from raw data exploration and feature engineering all the way to a **FastAPI REST API** and an interactive **Streamlit Web Application**.

## 🚀 Project Pipeline
1. **Data Cleaning & EDA:** Handled missing values in `TotalCharges`, analyzed churn drivers across contract types, tenure, and monthly charges using **Matplotlib** & **Seaborn**.
2. **Feature Engineering:** Created domain-specific features (`TotalServices` and `ChargeRatio`) that ranked among the top predictors in the final model.
3. **Model Benchmarking & Imbalance Handling:** Compared **Decision Tree**, **SVM (RBF)**, **Random Forest**, and **Gradient Boosting**. Applied `class_weight='balanced'` to address the 26.5% churn imbalance, boosting **Churn Recall from 50% to 77.3%** (**0.843 ROC-AUC**).
4. **Deployment:**
   - **Backend API (`app.py`):** Built a real-time `/predict` endpoint using **FastAPI** and **Pydantic**.
   - **Interactive UI (`frontend.py`):** Built a user-friendly web dashboard using **Streamlit** for instant risk assessment and retention recommendations.

## 📈 Model Performance Comparison
| Model | Accuracy | Recall (Churn) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Decision Tree (`max_depth=5`) | 79.56% | 52.14% | 0.575 | 0.829 |
| SVM (`RBF Kernel`) | 79.21% | 48.40% | 0.553 | 0.799 |
| Random Forest | 80.34% | 50.00% | 0.575 | 0.842 |
| Gradient Boosting | 80.48% | 52.67% | 0.589 | 0.847 |
| **Random Forest (Balanced)** | **76.08%** | **77.27%** | **0.632** | **0.843** |

## 🛠️ How to Run Locally
```bash
# Install dependencies
pip install -r requirements.txt

# Run the Streamlit Web App
streamlit run frontend.py

# Or run the FastAPI Server
uvicorn app:app --reload
