import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Page Configuration
st.set_page_config(
    page_title="ABC Tech - Salary Prediction",
    page_icon="💼",
    layout="wide"
)

# 2. CSS Styling for Dark Theme & Streamlit Elements
st.markdown("""
    <style>
    /* Force Dark Navy Canvas */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #0d1b2a !important;
        color: #ffffff !important;
    }

    /* Hide Sidebar */
    [data-testid="stSidebar"] { display: none !important; }

    /* Section Subheaders */
    h2, h3, .stSubheader {
        font-size: 2.2rem !important;
        color: #ffffff !important;
        font-weight: 700 !important;
    }

    /* Input Field Labels */
    label, [data-testid="stWidgetLabel"] p {
        font-size: 1.4rem !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }

    /* Force Dropdown and Input Boxes to stay dark & high-contrast */
    div[data-baseweb="input"], div[data-baseweb="select"] {
        background-color: #1b263b !important;
        border: 2px solid #415a77 !important;
        border-radius: 10px !important;
        min-height: 52px !important;
    }

    /* Dropdown Options Text & Input Text Color */
    div[data-baseweb="input"] input, 
    div[data-baseweb="select"] *, 
    [data-baseweb="popover"] * {
        color: #ffffff !important;
        font-size: 1.3rem !important;
        background-color: #1b263b !important;
    }

    /* Primary Button Styling */
    button[kind="primary"] {
        background-color: #2563eb !important;
        border-radius: 10px !important;
        height: 65px !important;
    }
    
    button[kind="primary"] p { 
        font-size: 1.6rem !important; 
        font-weight: bold !important; 
        color: #ffffff !important;
    }

    /* Metric Values (Salary & Experience Big Numbers) */
    [data-testid="stMetricValue"] * { 
        font-size: 3.0rem !important; 
        color: #00f5d4 !important; 
        font-weight: 800 !important; 
    }

    [data-testid="stMetricLabel"] * { 
        font-size: 1.4rem !important; 
        color: #e0e1dd !important; 
    }

    /* Body Text & Summaries */
    p, span, li, div { 
        color: #ffffff;
        font-size: 1.3rem; 
    }

    /* Info Recommendation Alert Box */
    .stAlert {
        background-color: #1b263b !important;
        border: 1px solid #415a77 !important;
        border-radius: 10px !important;
    }
    
    .stAlert * { 
        font-size: 1.3rem !important; 
        color: #ffffff !important; 
    }
    </style>
""", unsafe_allow_html=True)

# 3. Model Assets Loading
@st.cache_resource
def load_model_assets():
    model = joblib.load("salary_prediction.pkl")
    columns = joblib.load("feature_columns.pkl")
    return model, columns

try:
    model, feature_columns = load_model_assets()
except Exception as e:
    st.error(f"⚠️ Error loading model files (`salary_prediction.pkl` / `feature_columns.pkl`). Ensure they are in the same folder as `app.py`.\n\nDetails: {e}")
    st.stop()

# Helper Functions
def get_experience_tier(exp):
    if exp < 2:
        return "Fresher / Junior"
    elif 2 <= exp <= 5:
        return "Mid-Level"
    elif 5 < exp <= 10:
        return "Senior"
    else:
        return "Executive / Director"

def get_hr_recommendation(tier):
    recs = {
        "Fresher / Junior": "Offer standard entry-level compensation with mandatory 6-month probation and structured mentorship.",
        "Mid-Level": "Offer competitive package based on market benchmarks. Include bi-annual performance bonuses.",
        "Senior": "High-tier compensation package recommended. Consider offering sign-on bonus and stock options.",
        "Executive / Director": "Executive package tier. Subject to Compensation Committee / C-Suite review."
    }
    return recs.get(tier, "Standard review process required.")

# 4. DIRECT HTML CUSTOM HEADER (Guarantees Huge Size & White/Bright Color)
st.markdown("""
    <div style="margin-bottom: 25px;">
        <h1 style="color: #ffffff !important; font-size: 70px !important; font-weight: 900 !important; margin: 0; padding: 0; line-height: 1.1;">
            💼 Employee Salary Prediction
        </h1>
        <p style="color: #cbd5e1 !important; font-size: 28px !important; font-weight: 500 !important; margin-top: 10px; margin-bottom: 0;">
            ABC Technologies Salary Prediction System
        </p>
    </div>
""", unsafe_allow_html=True)

st.divider()

# 5. Inputs
st.subheader("📋 Candidate Profile")

col_in1, col_in2 = st.columns(2)

with col_in1:
    age = st.number_input("Age", min_value=18, max_value=65, value=20, step=1)
    gender = st.selectbox("Gender", ["Male", "Female"])
    education = st.selectbox("Education Level", ["Bachelor's", "Master's", "PhD"])

with col_in2:
    experience = st.number_input("Years of Experience", min_value=0.0, max_value=40.0, value=0.0, step=0.5)
    
    job_titles = [
        "Software Engineer", "Data Analyst", "Data Scientist", 
        "Senior Software Engineer", "Product Manager", "HR Manager",
        "Financial Analyst", "Marketing Manager", "Sales Associate"
    ]
    job_title = st.selectbox("Job Title", job_titles)

st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("🚀 Predict Salary", type="primary", use_container_width=True)

# 6. Prediction Outputs
if predict_btn:
    raw_input = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Education Level': education,
        'Years of Experience': experience,
        'Job Title': job_title
    }])

    encoded_input = pd.get_dummies(raw_input)
    final_features = encoded_input.reindex(columns=feature_columns, fill_value=0)

    predicted_val = model.predict(final_features)[0]
    predicted_val = max(0, round(predicted_val, 2))

    exp_tier = get_experience_tier(experience)
    hr_rec = get_hr_recommendation(exp_tier)

    st.success("Prediction Completed Successfully!")
    
    st.subheader("Prediction Result")
    
    res_col1, res_col2, res_col3 = st.columns([1, 1, 2])
    
    with res_col1:
        st.metric(label="💰 Predicted Salary", value=f"₹ {predicted_val:,.2f}")
        
    with res_col2:
        st.metric(label="Experience Tier", value=exp_tier)
        
    with res_col3:
        st.markdown("**HR Recommendation**")
        st.info(hr_rec)

    st.divider()

    st.subheader("Employee Summary")
    
    sum_col1, sum_col2 = st.columns(2)
    with sum_col1:
        st.markdown(f"**Age:** {age}")
        st.markdown(f"**Gender:** {gender}")
        st.markdown(f"**Education:** {education}")
    with sum_col2:
        st.markdown(f"**Experience:** {experience} Years")
        st.markdown(f"**Job Title:** {job_title}")
    
    res_col1, res_col2, res_col3 = st.columns([1, 1, 2])
    
    with res_col1:
        st.metric(label="💰 Predicted Salary", value=f"₹ {predicted_val:,.2f}")
        
    with res_col2:
        st.metric(label="Experience Tier", value=exp_tier)
        
    with res_col3:
        st.markdown("**HR Recommendation**")
        st.info(hr_rec)

    st.divider()

    st.subheader("Employee Summary")
    
    sum_col1, sum_col2 = st.columns(2)
    with sum_col1:
        st.markdown(f"**Age:** {age}")
        st.markdown(f"**Gender:** {gender}")
        st.markdown(f"**Education:** {education}")
    with sum_col2:
        st.markdown(f"**Experience:** {experience} Years")
        st.markdown(f"**Job Title:** {job_title}")
