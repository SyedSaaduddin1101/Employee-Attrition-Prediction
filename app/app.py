import streamlit as st
import streamlit_authenticator as stauth
import yaml
from yaml.loader import SafeLoader
import pandas as pd
import numpy as np
import sys
import os
import shap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import AttritionPredictor

# ========== PAGE CONFIG ==========
st.set_page_config(page_title="Employee Attrition Predictor", page_icon="👥", layout="wide")

# ========== AUTHENTICATION SETUP ==========
# Load configuration
with open('config/auth_config.yaml') as file:
    config = yaml.load(file, Loader=SafeLoader)

# Create authenticator object
authenticator = stauth.Authenticate(
    config['credentials'],
    config['cookie']['name'],
    config['cookie']['key'],
    config['cookie']['expiry_days']
)

# ========== VERSION‑SAFE LOGIN ==========
# Clear any stale session state
if 'authentication_status' not in st.session_state:
    st.session_state['authentication_status'] = None

try:
    # Try modern API (v0.4.0+) using fields parameter
    name, authentication_status, username = authenticator.login(
        location='main',
        fields={
            'Form name': 'Login',
            'Username': 'Username',
            'Password': 'Password',
            'Login': 'Login'
        },
        key='login_form'
    )
except TypeError:
    try:
        # Try intermediate API (v0.3.x) – location only
        name, authentication_status, username = authenticator.login(location='main', key='login_form')
    except TypeError:
        try:
            # Try old API (v0.2.x) – two positional arguments
            name, authentication_status, username = authenticator.login('Login', 'main')
        except TypeError:
            # Fallback: use session state directly (some versions don't return a tuple)
            name = st.session_state.get('name')
            authentication_status = st.session_state.get('authentication_status')
            username = st.session_state.get('username')

# ========== HANDLE AUTHENTICATION STATES ==========
if authentication_status is False:
    st.error("❌ Username/password is incorrect")
    st.stop()
elif authentication_status is None:
    st.warning("🔐 Please enter your username and password")
    st.stop()

# ========== SIDEBAR LOGOUT ==========
with st.sidebar:
    st.write(f"👋 Welcome, *{name or username}*")
    try:
        authenticator.logout('Logout', location='sidebar', key='logout_btn')
    except TypeError:
        try:
            authenticator.logout('Logout', 'sidebar')
        except TypeError:
            # Fallback for very old versions
            if st.button("Logout"):
                for key in ['authentication_status', 'username', 'name', 'logout']:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()

# ========== MAIN APP CONTENT ==========
st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 600; margin-bottom: 0.5rem; }
    .sub-header { font-size: 1.2rem; color: #555; margin-bottom: 2rem; }
    .feature-card { background: #f0f4f8; padding: 1rem; border-radius: 12px; margin: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return AttritionPredictor("models/attrition_model.pkl", 
                              "models/label_encoders.pkl",
                              "models/feature_names.pkl")

if not os.path.exists("models/attrition_model.pkl"):
    st.error("❌ Model not found. Please run `python run_pipeline.py` first.")
    st.stop()

predictor = load_model()

mode = st.sidebar.radio("Choose Mode", ["Single Prediction", "What-If Analysis", "Batch Prediction (CSV)"])

# ========== SINGLE PREDICTION MODE ==========
if mode == "Single Prediction":
    st.markdown('<div class="main-header">👥 Employee Attrition Risk Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Enter employee details below → Get retention risk score + SHAP explanation</div>', unsafe_allow_html=True)
    
    with st.form("attrition_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age (years)", 18, 70, 30)
            monthly_income = st.number_input("Monthly Income (USD)", 1500, 25000, 5000, step=500)
            years_at_company = st.number_input("Years at Current Company", 0, 40, 5)
            total_working_years = st.number_input("Total Working Experience", 0, 50, 10)
            num_companies_worked = st.number_input("Previous Companies", 0, 20, 2)
        with col2:
            job_satisfaction = st.slider("Job Satisfaction (1=Low → 4=High)", 1, 4, 3)
            overtime = st.radio("Overtime", ["No", "Yes"], horizontal=True)
            department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
            job_role = st.selectbox("Job Role", [
                'Sales Executive', 'Research Scientist', 'Laboratory Technician',
                'Manufacturing Director', 'Healthcare Representative', 'Manager',
                'Sales Representative', 'Research Director', 'Human Resources'
            ])
        
        st.markdown("### Work Environment")
        col3, col4 = st.columns(2)
        with col3:
            work_life_balance = st.slider("Work-Life Balance (1=Bad → 4=Excellent)", 1, 4, 2)
            environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
            relationship_satisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
        with col4:
            years_since_promotion = st.number_input("Years Since Last Promotion", 0, 20, 2)
            stock_option_level = st.selectbox("Stock Option Level (0-3)", [0,1,2,3], index=1)
            training_times = st.number_input("Training Sessions (last year)", 0, 10, 2)
        
        submitted = st.form_submit_button("🔍 Predict Attrition Risk", use_container_width=True)
    
    if submitted:
        employee = {
            'Age': age, 'MonthlyIncome': monthly_income, 'JobSatisfaction': job_satisfaction,
            'OverTime': overtime, 'YearsAtCompany': years_at_company, 'TotalWorkingYears': total_working_years,
            'Department': department, 'JobRole': job_role, 'NumCompaniesWorked': num_companies_worked,
            'YearsSinceLastPromotion': years_since_promotion, 'WorkLifeBalance': work_life_balance,
            'EnvironmentSatisfaction': environment_satisfaction, 'RelationshipSatisfaction': relationship_satisfaction,
            'StockOptionLevel': stock_option_level, 'TrainingTimesLastYear': training_times,
            # Defaults
            'DailyRate': 800, 'DistanceFromHome': 10, 'Education': 3, 'EducationField': 'Life Sciences',
            'Gender': 'Male', 'HourlyRate': 65, 'JobInvolvement': 3, 'JobLevel': 2, 'MaritalStatus': 'Single',
            'MonthlyRate': 10000, 'PercentSalaryHike': 15, 'PerformanceRating': 3, 'BusinessTravel': 'Travel_Rarely',
            'YearsInCurrentRole': 2, 'YearsWithCurrManager': 2
        }
        
        prob, shap_vals = predictor.predict(employee)
        st.markdown("---")
        st.markdown("## 📊 Prediction Result")
        st.progress(float(prob), text=f"{prob*100:.1f}% probability of leaving")
        
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if prob > 0.5:
                st.error(f"⚠️ **High Risk** – {prob*100:.1f}% chance of attrition")
            else:
                st.success(f"✅ **Low Risk** – {prob*100:.1f}% chance of attrition")
        with col_r2:
            st.info(f"**Confidence**: {(1 - abs(prob-0.5)*2)*100:.0f}%")
        
        st.markdown("#### 🔍 Why this prediction? (SHAP explanation)")
        feature_names = predictor.feature_names
        importance = np.abs(shap_vals)
        top_idx = np.argsort(importance)[-6:][::-1]
        
        for i in top_idx:
            impact = shap_vals[i]
            color = "#e74c3c" if impact > 0 else "#2ecc71"
            arrow = "⬆️ increases risk" if impact > 0 else "⬇️ decreases risk"
            st.markdown(f"""
            <div class="feature-card">
                <strong>{feature_names[i]}</strong><br>
                <span style="color:{color};">{arrow} by {abs(impact):.3f}</span>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("#### 💡 Recommended Actions")
        if prob > 0.5:
            st.warning("Review compensation, career path, and work-life balance.")
        else:
            st.success("Maintain engagement with regular feedback and growth opportunities.")

# ========== WHAT-IF ANALYSIS MODE ==========
elif mode == "What-If Analysis":
    st.markdown('<div class="main-header">🎛️ What-If Analysis</div>', unsafe_allow_html=True)
    st.markdown("Adjust the sliders and see how attrition risk changes in real time.")
    
    col_w1, col_w2 = st.columns(2)
    with col_w1:
        base_age = st.number_input("Age", 18, 70, 30)
        base_income = st.number_input("Monthly Income (USD)", 2000, 20000, 5000)
        base_years_company = st.number_input("Years at Company", 0, 40, 5)
        base_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
        base_overtime = st.radio("Overtime", ["No", "Yes"], index=0)
    with col_w2:
        base_promo_years = st.number_input("Years Since Last Promotion", 0, 20, 2)
        base_work_life = st.slider("Work-Life Balance", 1, 4, 2)
        base_env_sat = st.slider("Environment Satisfaction", 1, 4, 3)
        base_rel_sat = st.slider("Relationship Satisfaction", 1, 4, 3)
        base_training = st.number_input("Training Sessions", 0, 10, 2)
    
    baseline = {
        'Age': base_age, 'MonthlyIncome': base_income, 'JobSatisfaction': base_satisfaction,
        'OverTime': base_overtime, 'YearsAtCompany': base_years_company,
        'TotalWorkingYears': base_age - 20, 'Department': 'Sales', 'JobRole': 'Sales Executive',
        'NumCompaniesWorked': 2, 'YearsSinceLastPromotion': base_promo_years,
        'WorkLifeBalance': base_work_life, 'EnvironmentSatisfaction': base_env_sat,
        'RelationshipSatisfaction': base_rel_sat, 'StockOptionLevel': 1,
        'TrainingTimesLastYear': base_training, 'DailyRate': 800, 'DistanceFromHome': 10,
        'Education': 3, 'EducationField': 'Life Sciences', 'Gender': 'Male', 'HourlyRate': 65,
        'JobInvolvement': 3, 'JobLevel': 2, 'MaritalStatus': 'Single', 'MonthlyRate': 10000,
        'PercentSalaryHike': 15, 'PerformanceRating': 3, 'BusinessTravel': 'Travel_Rarely',
        'YearsInCurrentRole': 2, 'YearsWithCurrManager': 2
    }
    
    prob_base, _ = predictor.predict(baseline)
    
    st.markdown("---")
    st.markdown("### Adjust a single variable to see its effect")
    variable = st.selectbox("Choose variable to change", 
                           ["Job Satisfaction", "Work-Life Balance", "Years Since Last Promotion", 
                            "Monthly Income", "Overtime", "Training Sessions"])
    
    if variable == "Job Satisfaction":
        new_value = st.slider("New Job Satisfaction", 1, 4, 3)
        baseline['JobSatisfaction'] = new_value
    elif variable == "Work-Life Balance":
        new_value = st.slider("New Work-Life Balance", 1, 4, 2)
        baseline['WorkLifeBalance'] = new_value
    elif variable == "Years Since Last Promotion":
        new_value = st.slider("New Years Since Promotion", 0, 20, 2)
        baseline['YearsSinceLastPromotion'] = new_value
    elif variable == "Monthly Income":
        new_value = st.number_input("New Monthly Income", 2000, 20000, 5000)
        baseline['MonthlyIncome'] = new_value
    elif variable == "Overtime":
        new_value = st.radio("New Overtime Status", ["No", "Yes"], index=0)
        baseline['OverTime'] = new_value
    elif variable == "Training Sessions":
        new_value = st.slider("New Training Sessions", 0, 10, 2)
        baseline['TrainingTimesLastYear'] = new_value
    
    prob_new, _ = predictor.predict(baseline)
    
    st.markdown("### 📈 Risk Comparison")
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.metric("Baseline Risk", f"{prob_base*100:.1f}%")
    with col_m2:
        delta = (prob_new - prob_base) * 100
        st.metric("New Risk", f"{prob_new*100:.1f}%", delta=f"{delta:+.1f}%")
    
    if prob_new > prob_base:
        st.warning(f"Increasing {variable} raised risk by {delta:.1f} percentage points.")
    else:
        st.success(f"Improving {variable} lowered risk by {abs(delta):.1f} percentage points.")

# ========== BATCH PREDICTION MODE ==========
elif mode == "Batch Prediction (CSV)":
    st.markdown('<div class="main-header">📂 Batch Prediction</div>', unsafe_allow_html=True)
    st.markdown("Upload a CSV file with employee data.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview:")
        st.dataframe(df.head())
        
        required_cols = ['Age', 'MonthlyIncome', 'JobSatisfaction', 'OverTime', 'YearsAtCompany']
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            if st.button("Run Batch Prediction"):
                with st.spinner("Predicting..."):
                    for col in predictor.feature_names:
                        if col not in df.columns:
                            df[col] = 0
                    probas = predictor.predict_batch(df)
                    df['Attrition_Probability'] = probas
                    df['Risk_Level'] = np.where(probas > 0.5, 'High', 'Low')
                    st.success("Done!")
                    st.dataframe(df[['Attrition_Probability', 'Risk_Level'] + list(df.columns[:5])])
                    csv_output = df.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download", data=csv_output, file_name="predictions.csv", mime="text/csv")