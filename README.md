Triage+ PRO is an intelligent medical-support application that predicts diseases from user-provided symptoms and provides appropriate triage guidance.
It combines LightGBM, calibration, and explainability (SHAP) to deliver accurate and interpretable predictions.

⚠️ This system is for educational use only and is not a medical diagnostic tool.

📁 Project Structure
Your submission includes the following files:

triage_plus_pro.py              # Main Streamlit app
Training.csv                    # Symptom-disease training dataset
Testing.csv                     # Test dataset for accuracy evaluation
disease_description.csv         # Description of each disease
symptom_precaution.csv          # Preventive care recommendations
symptom_severity.csv            # Severity score for symptoms
triage_knowledge.csv            # Urgency, specialist, advice mapping
README.md                       # Documentation (this file)

All CSV files must remain in the same folder as triage_plus_pro.py.

🚀 How to Install and Run the Application

1. Install Required Packages

Run this in the terminal:

pip install streamlit lightgbm scikit-learn pandas numpy plotly shap

(These are the only required dependencies.)

2. Run the Application

From inside the project folder:

streamlit run triage_plus_pro.py


This will open the web app in a browser at:
http://localhost:8501/

🧠 How the System Works

1. User enters symptoms
Example:
fever, headache, nausea, vomiting

2. LightGBM model predicts disease

Converts symptoms → binary vector
Computes probability for all diseases
Displays top predicted disease + confidence bar

3. Triage recommendation
Using triage_knowledge.csv, the system shows:
Urgency level (🔴 Urgent, 🟡 Moderate, 🟢 Self-healing)
Recommended specialist
Medical advice

4. Additional Features

Top-5 disease probability chart
Symptom information viewer
Disease information browser
Severity map
Global SHAP explainability
📊 Model Performance (Displayed in Sidebar)
Accuracy
Macro F1 Score
Number of diseases modeled
Model: LightGBM (balanced)
This gives quick insight into system reliability.

📦 Datasets Used
Training.csv — main symptom–disease dataset
Testing.csv — used for validation
disease_description.csv — text descriptions
symptom_precaution.csv — precautions per disease
symptom_severity.csv — numerical severity scores
triage_knowledge.csv — urgency, specialist, advice mapping
All datasets are required for full functionality.