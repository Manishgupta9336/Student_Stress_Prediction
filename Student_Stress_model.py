import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Student Stress Predictor",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------------
# Custom CSS styling — Dark glassmorphism theme
# ---------------------------------------------------------------
st.markdown("""
<style>
    /* Page background */
    .stApp {
        background: radial-gradient(circle at 20% 20%, #1e1b4b 0%, #0f0c29 45%, #0a0a1a 100%);
        background-attachment: fixed;
    }

    /* Make default text light */
    html, body, [class*="css"] {
        color: #e5e7eb;
    }

    /* Hero header */
    .hero {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 2.4rem 2rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 1.8rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    .hero h1 {
        font-size: 2.1rem;
        margin-bottom: 0.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #a78bfa, #f472b6, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-size: 200% auto;
    }
    .hero p {
        font-size: 1rem;
        color: #cbd5e1;
        margin: 0;
    }

    /* Section labels */
    .section-label {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f472b6;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
        letter-spacing: 0.3px;
    }

    /* Glass input card */
    .input-card {
        background: rgba(255, 255, 255, 0.06);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 18px;
        padding: 1.6rem 1.8rem 0.8rem 1.8rem;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
        margin-bottom: 1.4rem;
    }

    /* Inputs */
    div[data-baseweb="select"] > div, .stNumberInput input {
        background-color: rgba(255,255,255,0.07) !important;
        color: #f1f5f9 !important;
        border-radius: 8px !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
    }

    label, .stSlider label, .stNumberInput label, .stSelectbox label {
        color: #e2e8f0 !important;
        font-weight: 500;
    }

    /* Predict button */
    div.stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #7c3aed, #db2777, #2563eb);
        background-size: 200% auto;
        color: white;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.75rem 0;
        border-radius: 12px;
        border: none;
        margin-top: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.4);
    }
    div.stButton > button:hover {
        background-position: right center;
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0 8px 26px rgba(219, 39, 119, 0.5);
        color: white;
    }

    /* Result cards */
    .result-card {
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin-top: 1.6rem;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        animation: fadeIn 0.5s ease-in;
    }
    .result-high {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(248, 113, 113, 0.4);
        box-shadow: 0 8px 28px rgba(239, 68, 68, 0.25);
    }
    .result-low {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(52, 211, 153, 0.4);
        box-shadow: 0 8px 28px rgba(16, 185, 129, 0.25);
    }
    .result-title {
        font-size: 1.5rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }
    .result-high .result-title { color: #fca5a5; }
    .result-low .result-title { color: #6ee7b7; }

    .result-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# Load model artifacts
# ---------------------------------------------------------------
model = joblib.load('Student_stress_model.pkl')
scaler = joblib.load('scaler.pkl')

# ---------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🧠 Student Stress Level Predictor</h1>
    <p>Fill in the details below to estimate a student's stress level</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# Input form
# ---------------------------------------------------------------
st.markdown('<div class="input-card">', unsafe_allow_html=True)

st.markdown('<div class="section-label">👤 Student Profile</div>', unsafe_allow_html=True)
student_type = st.selectbox("Student Type", ["School", "College", "Working_Student"])

st.markdown('<div class="section-label">😴 Daily Habits</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    sleep_hours = st.number_input("Average Sleep Hours per Night", 0, 12, 7)
    social_media_hours = st.number_input("Average Social Media Usage Hours per Day", 0, 15, 2)
with col2:
    study_hours = st.number_input("Average Study Hours per Day", 0, 15, 4)
    attendance = st.number_input("Average Attendance Percentage", 0, 100, 90)

st.markdown('<div class="section-label">📊 Academic & Emotional Factors</div>', unsafe_allow_html=True)
exam_pressure = st.slider("Average Exam Pressure (1-10)", 1, 10, 5)
family_support = st.slider("Average Family Support (1-10)", 1, 10, 5)

st.markdown('</div>', unsafe_allow_html=True)

student_type_mapping = {
    "School": 0,
    "College": 1,
    "Working_Student": 2
}

student_type = student_type_mapping[student_type]

# ---------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------
predict_clicked = st.button("🔮 Predict Stress Level")

if predict_clicked:
    input_data = pd.DataFrame({
        'Student_Type': [student_type],
        'Sleep_Hours': [sleep_hours],
        'Study_Hours': [study_hours],
        'Social_Media_Hours': [social_media_hours],
        'Attendance': [attendance],
        'Exam_Pressure': [exam_pressure],
        'Family_Support': [family_support]
    })

    new_student_scaled = scaler.transform(input_data)

    prediction = model.predict(new_student_scaled)

    probability = model.predict_proba(new_student_scaled)

    if prediction[0] == 1:
        prob_val = probability[0][1]
        st.markdown(f"""
        <div class="result-card result-high">
            <div class="result-title">⚠️ High Stress Level</div>
            <div class="result-sub">Predicted with a probability of {prob_val:.2%}</div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(float(prob_val))
    else:
        prob_val = probability[0][0]
        st.markdown(f"""
        <div class="result-card result-low">
            <div class="result-title">✅ Low Stress Level</div>
            <div class="result-sub">Predicted with a probability of {prob_val:.2%}</div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(float(prob_val))

    # -----------------------------------------------------------
    # Visualization dashboard: Risk Gauge + Probability Bar + Factor Radar
    # -----------------------------------------------------------
    low_prob = probability[0][0]
    high_prob = probability[0][1]
    risk_pct = high_prob * 100

    st.markdown('<div class="section-label">📈 Prediction Insights</div>', unsafe_allow_html=True)

    # --- Gauge: overall stress risk meter ---
    gauge_color = "#f87171" if risk_pct >= 50 else "#34d399"
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_pct,
        number={'suffix': "%", 'font': {'size': 42, 'color': '#e5e7eb'}},
        title={'text': "Stress Risk Meter", 'font': {'size': 16, 'color': '#e5e7eb'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#94a3b8', 'tickfont': {'color': '#cbd5e1'}},
            'bar': {'color': gauge_color, 'thickness': 0.28},
            'bgcolor': 'rgba(255,255,255,0.05)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 33], 'color': 'rgba(16,185,129,0.18)'},
                {'range': [33, 66], 'color': 'rgba(250,204,21,0.18)'},
                {'range': [66, 100], 'color': 'rgba(239,68,68,0.18)'}
            ],
            'threshold': {
                'line': {'color': gauge_color, 'width': 4},
                'thickness': 0.85,
                'value': risk_pct
            }
        }
    ))
    fig_gauge.update_layout(
        height=280,
        margin=dict(l=25, r=25, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e5e7eb")
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    # --- Horizontal bar: Low vs High probability ---
    fig_bar = go.Figure(go.Bar(
        x=[low_prob, high_prob],
        y=["Low Stress", "High Stress"],
        orientation='h',
        marker=dict(color=["#34d399", "#f87171"], line=dict(color="rgba(255,255,255,0.1)", width=1)),
        text=[f"{low_prob:.1%}", f"{high_prob:.1%}"],
        textposition="outside",
        textfont=dict(size=14, color="#e5e7eb"),
        width=0.5
    ))
    fig_bar.update_layout(
        title=dict(text="Probability Breakdown", font=dict(size=16, color="#e5e7eb")),
        xaxis=dict(title="Probability", range=[0, 1], tickformat=".0%",
                   gridcolor="rgba(255,255,255,0.1)", color="#cbd5e1"),
        yaxis=dict(title="", color="#cbd5e1"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=240,
        margin=dict(l=10, r=40, t=50, b=40),
        showlegend=False
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # --- Radar chart: normalized input factor profile ---
    radar_categories = ["Sleep", "Study", "Social Media", "Attendance", "Exam Pressure", "Family Support"]
    radar_values = [
        sleep_hours / 12,
        study_hours / 15,
        social_media_hours / 15,
        attendance / 100,
        exam_pressure / 10,
        family_support / 10
    ]
    radar_categories_closed = radar_categories + [radar_categories[0]]
    radar_values_closed = radar_values + [radar_values[0]]

    fig_radar = go.Figure(go.Scatterpolar(
        r=radar_values_closed,
        theta=radar_categories_closed,
        fill='toself',
        line=dict(color="#a78bfa", width=2),
        fillcolor="rgba(167, 139, 250, 0.3)",
        marker=dict(size=6, color="#f472b6")
    ))
    fig_radar.update_layout(
        title=dict(text="Your Input Profile", font=dict(size=16, color="#e5e7eb")),
        polar=dict(
            bgcolor="rgba(255,255,255,0.03)",
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False,
                            gridcolor="rgba(255,255,255,0.15)"),
            angularaxis=dict(color="#e5e7eb", gridcolor="rgba(255,255,255,0.15)")
        ),
        showlegend=False,
        height=340,
        margin=dict(l=50, r=50, t=60, b=30),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ---------------------------------------------------------------
# Footer credit
# ---------------------------------------------------------------
st.markdown("""
<div style="text-align:center; margin-top:2.2rem; padding-top:1rem;
            border-top:1px solid rgba(255,255,255,0.12); color:#94a3b8; font-size:0.85rem;">
    Developed by <strong style="color:#f472b6;">Manish Gupta</strong>
</div>
""", unsafe_allow_html=True)
