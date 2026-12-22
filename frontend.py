"""
Crop Recommendation System — Frontend (Streamlit)
=================================================
Connects to the Flask backend (backend.py) and shows the UI.
from backend import train_model, recommend_crop
Run BOTH:
    Terminal 1:  python backend.py          (needs to be running first)
    Terminal 2:  streamlit run frontend.py

If your backend runs somewhere else (e.g. deployed), change API_URL below.
"""

import streamlit as st
import requests

API_URL = "http://127.0.0.1:5000/predict"

st.set_page_config(page_title="Crop Recommendation System", page_icon="🌱", layout="centered")

st.title("🌱 Crop Recommendation System")
st.caption("KNN & Decision Tree | BCA AI & Machine Learning Project")

st.markdown(
    "Enter your soil and climate values below, then click **Recommend Crop**. "
    "The prediction comes from the Flask backend model."
)

with st.form("crop_form"):
    st.subheader("Soil Nutrients")
    c1, c2, c3 = st.columns(3)
    with c1:
        N = st.number_input("Nitrogen (N)", 0.0, 200.0, 90.0, 1.0)
    with c2:
        P = st.number_input("Phosphorus (P)", 0.0, 200.0, 45.0, 1.0)
    with c3:
        K = st.number_input("Potassium (K)", 0.0, 200.0, 40.0, 1.0)

    st.subheader("Climate & Soil Conditions")
    c4, c5, c6 = st.columns(3)
    with c4:
        temperature = st.number_input("Temperature (°C)", -10.0, 60.0, 27.0, 0.5)
    with c5:
        rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 200.0, 1.0)
    with c6:
        ph = st.number_input("Soil pH", 0.0, 14.0, 6.2, 0.1)

    model_choice = st.selectbox("Model", ["Default (best model)", "KNN", "Decision Tree"])
    submitted = st.form_submit_button("Recommend Crop")

if submitted:
    payload = {"N": N, "P": P, "K": K, "temperature": temperature, "rainfall": rainfall, "ph": ph}
    if model_choice != "Default (best model)":
        payload["model"] = model_choice

    try:
        r = requests.post(API_URL, json=payload, timeout=10)
        if r.status_code == 200:
            result = r.json()
            st.success(f"Recommended Crop: **{result['crop'].title()}**")
            st.info(f"Predicted using: {result['model']} model")
        else:
            st.error(f"Backend error ({r.status_code}): {r.json().get('error', 'Unknown error')}")
    except requests.exceptions.ConnectionError:
        st.error("Could not reach the backend. Start it with `python backend.py` first.")
    except Exception as e:
        st.error(f"Something went wrong: {e}")

st.divider()
st.caption(
    "⚠️ Academic project notice: The dataset is synthetic and for educational "
    "purposes only. Do not use these predictions for real farming decisions."
)
