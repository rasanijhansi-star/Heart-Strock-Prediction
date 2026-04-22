import streamlit as st
import pandas as pd
import joblib

st.markdown("""
    <style>
    body {
        background: linear-gradient(120deg, #1f4037, #99f2c8);
        color: white;
    }
    .stButton>button {
        background: linear-gradient(45deg, #ff6a00, #ee0979);
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 18px;
    }
    .box {
        padding: 20px;
        border-radius: 15px;
        background: rgba(255,255,255,0.1);
        backdrop-filter: blur(10px);
    }
    </style>
    """, unsafe_allow_html=True)

# ----------- LOAD MODEL -----------
model = joblib.load('ls_model.joblib')   # your trained ML model
df = pd.read_csv("cleaned_data.csv")

# ----------- SIDEBAR -----------
with st.sidebar:
    st.title("🩺 Heart Disease Predictor")
    st.image("https://cdn-icons-png.flaticon.com/512/2966/2966327.png")
    st.markdown("### Enter patient details to predict risk")

# ----------------- HEADER -----------------
st.markdown("<h1 style='text-align:center;'>❤️ Heart Disease Risk Prediction</h1>", unsafe_allow_html=True)

# ----------------- INPUT SECTION -----------------
with st.container():
    st.markdown("<div class='box'>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age")
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.selectbox("💢 Chest Pain Type", sorted(df["Chest pain type"].unique()))
        bp = st.slider("🩸 Blood Pressure", 80, 200, 120)
        chol = st.slider("🥓 Cholesterol", 100, 600, 200)
        
    with col2:
        fbs = st.selectbox("🍬 Fasting Blood Sugar > 120", [0, 1])
        ekg = st.selectbox("📈 EKG Results", sorted(df["EKG results"].unique()))
        max_hr = st.slider("🏃 Max Heart Rate", 70, 210, 150)
        ex_angina = st.selectbox("🏋️ Exercise Angina", [0, 1])
        st_depression = st.slider("📉 ST Depression", 0.0, 6.5, 1.0)
        
    st.markdown("</div>", unsafe_allow_html=True)

# --- PREDICTION ---
if st.button("🔮 Predict Risk"):
    # Prepare input data
    sex_val = 1 if sex == "Male" else 0
    inp_data = [[age, sex_val, cp, bp, chol, fbs, ekg, max_hr, ex_angina, st_depression,0,0,0]]
    pred = model.predict(inp_data)[0]

    # --- OUTPUT ---
    if pred == 1:
        st.error("⚠️ High Risk: Heart Disease Present")
    else:
        st.success("✅ Low Risk: No Heart Disease")
    
    # --- CHART ---
    chart_data = pd.DataFrame({
        "Feature": ["Age", "BP", "Cholesterol", "Max HR"],
        "Value": [age, bp, chol, max_hr]
    })
    st.bar_chart(chart_data.set_index("Feature"))
    st.toast("Prediction complete!")





