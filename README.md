##Loan Approval Prediction System
A Streamlit-based web application that predicts whether a loan application will be approved or rejected using multiple machine learning models. The app supports single predictions, bulk predictions from CSV, visualizations, and prediction history logging using SQLite.
Features
- Multiple ML Models: Random Forest, Gradient Boosting, Logistic Regression, Support Vector Machine
- Interactive Dashboard with Plotly visualizations
- Single Loan Prediction via form input
- Bulk Prediction from CSV upload
- Prediction History stored in SQLite
- Confidence Score for each prediction
Project Structure

##Loan-Prediction-System
 ┣ app.py                # Main Streamlit app
 ┣ loan_prediction.csv   # Dataset (for dashboard)
 ┣ rf_model.pkl          # Random Forest trained model
 ┣ gb_model.pkl          # Gradient Boosting trained model
 ┣ lg_model.pkl          # Logistic Regression trained model
 ┣ svc_model.pkl         # Support Vector Machine trained model
 ┣ scaler.pkl            # Feature scaler
 ┣ requirements.txt      # Python dependencies
 ┣ README.md             # Project documentation
 ┗ prediction_history.db # SQLite database (auto-created)

##Installation
1. Clone the repository:
git clone https://github.com/yourusername/loan-prediction-system.git
cd loan-prediction-system
2. Install dependencies:
pip install -r requirements.txt
3. Run the app:
streamlit run loan_prediction.py

CSV Format for Bulk Prediction

The CSV should contain the following columns:
Gender,Married,Dependents,Education,Self_Employed,ApplicantIncome,
CoapplicantIncome,LoanAmount,Loan_Amount_Term,Credit_History,Property_Area

Example:

Gender,Married,Dependents,Education,Self_Employed,ApplicantIncome,CoapplicantIncome,LoanAmount,Loan_Amount_Term,Credit_History,Property_Area
Male,Yes,0,Graduate,No,5000,0,128,360,Yes,Urban
Female,No,1,Not Graduate,Yes,3000,1500,100,120,No,Semiurban



