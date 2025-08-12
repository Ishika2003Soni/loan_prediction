import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import sqlite3
import os
from datetime import datetime

# Load models
MODELS = {
    'Random Forest': joblib.load('rf_model.pkl'),
    'Gradient Boosting': joblib.load('gb_model.pkl'),
    'Logistic Regression': joblib.load('lg_model.pkl'),
    'Support Vector Machine': joblib.load('svc_model.pkl')
}
scaler = joblib.load('scaler.pkl')

# SQLite setup
if not os.path.exists("prediction_history.db"):
    conn = sqlite3.connect("prediction_history.db")
    conn.execute("""
        CREATE TABLE history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            model TEXT,
            input_data TEXT,
            prediction TEXT,
            confidence REAL
        );
    """)
    conn.commit()
else:
    conn = sqlite3.connect("prediction_history.db")

# Helper to predict from input
def predict_loan(model_name, input_df):
    model = MODELS[model_name]
    scaled_input = input_df.copy()
    scaled_input[['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term']] = scaler.transform(
        scaled_input[['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term']]
    )
    pred = model.predict(scaled_input)[0]
    proba = model.predict_proba(scaled_input)[0][1]
    return pred, proba

# Input form
def user_input_form():
    gender = st.selectbox("Gender", ['Male', 'Female'])
    married = st.selectbox("Married", ['Yes', 'No'])
    dependents = st.selectbox("Dependents", ['0', '1', '2', '3+'])
    education = st.selectbox("Education", ['Graduate', 'Not Graduate'])
    self_employed = st.selectbox("Self Employed", ['Yes', 'No'])
    applicant_income = st.number_input("Applicant Income", min_value=0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
    loan_amount = st.number_input("Loan Amount (in 1000s)", min_value=0)
    loan_term = st.selectbox("Loan Term (Months)", [12, 36, 60, 84, 120, 180, 240, 300, 360, 480])
    credit_history = st.selectbox("Credit History", ['Yes', 'No'])
    property_area = st.selectbox("Property Area", ['Urban', 'Semiurban', 'Rural'])

    user_data = {
        'Gender': 1 if gender == 'Male' else 0,
        'Married': 1 if married == 'Yes' else 0,
        'Dependents': 4 if dependents == '3+' else int(dependents),
        'Education': 1 if education == 'Graduate' else 0,
        'Self_Employed': 1 if self_employed == 'Yes' else 0,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term,
        'Credit_History': 1 if credit_history == 'Yes' else 0,
        'Property_Area': {'Rural': 0, 'Urban': 1, 'Semiurban': 2}[property_area]
    }

    return pd.DataFrame([user_data])

# UI Layout
st.set_page_config(page_title="Loan Prediction System", layout="wide")
st.title("💸 Loan Approval Prediction System")

tabs = st.tabs(["📊 Dashboard", "🔍 Predict One", "📁 Predict from CSV", "📂 History"])

# Tab 1 - Dashboard
with tabs[0]:
    st.subheader("📈 Loan Dataset Visualization")
    try:
        df = pd.read_csv("loan_prediction.csv")

        fig1 = px.histogram(df, x='Education', color='Loan_Status', barmode='group', title="Loan Status by Education")
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = px.box(df, x='Property_Area', y='LoanAmount', color='Loan_Status', title="Loan Amount by Property Area")
        st.plotly_chart(fig2, use_container_width=True)

        fig3 = px.pie(df, names='Property_Area', title='Property Area Distribution')
        st.plotly_chart(fig3, use_container_width=True)

    except Exception as e:
        st.error(f"📁 Error loading dataset: {e}")

# Tab 2 - Predict One
with tabs[1]:
    st.subheader("🧠 Predict a Single Application")
    selected_model = st.selectbox("Choose ML Model", list(MODELS.keys()))
    input_df = user_input_form()
    
    if st.button("Predict"):
        pred, proba = predict_loan(selected_model, input_df)
        result = "✅ Approved" if pred == 1 else "❌ Rejected"
        st.success(f"Prediction: {result} ({proba*100:.2f}% confidence)")

        # Log to SQLite
        conn.execute("INSERT INTO history (timestamp, model, input_data, prediction, confidence) VALUES (?, ?, ?, ?, ?)", 
                     (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), selected_model, str(input_df.to_dict('records')), result, float(proba)))
        conn.commit()

# Tab 3 - Predict from CSV
with tabs[2]:
    st.subheader("📤 Bulk Prediction from CSV File")
    csv_file = st.file_uploader("Upload Loan Application CSV", type=["csv"])
    selected_model_csv = st.selectbox("Choose ML Model for Bulk Prediction", list(MODELS.keys()), key='csv_model')

    if csv_file:
        try:
            df_csv = pd.read_csv(csv_file)
            df_csv['Dependents'].replace('3+', 4, inplace=True)
            df_csv = df_csv.replace({
                'Male': 1, 'Female': 0,
                'Yes': 1, 'No': 0,
                'Graduate': 1, 'Not Graduate': 0,
                'Urban': 1, 'Rural': 0, 'Semiurban': 2
            })

            scaled = df_csv.copy()
            scaled[['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term']] = scaler.transform(
                scaled[['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term']]
            )

            model = MODELS[selected_model_csv]
            preds = model.predict(scaled)
            probs = model.predict_proba(scaled)[:,1]

            df_csv['Prediction'] = ['Approved' if p == 1 else 'Rejected' for p in preds]
            df_csv['Confidence'] = [f"{round(p*100,2)}%" for p in probs]

            st.success("✅ Predictions completed!")
            st.dataframe(df_csv)

            csv_download = df_csv.to_csv(index=False).encode()
            st.download_button("📥 Download Results", csv_download, "loan_predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Error processing CSV: {e}")

# Tab 4 - History
with tabs[3]:
    st.subheader("📂 Prediction History")
    history_df = pd.read_sql_query("SELECT * FROM history ORDER BY timestamp DESC", conn)
    st.dataframe(history_df)
