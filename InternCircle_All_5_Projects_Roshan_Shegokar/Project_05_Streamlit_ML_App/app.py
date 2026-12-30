import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Predictor | InternCircle ML App",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "titanic_model.joblib")
    return joblib.load(model_path)

model = load_model()

st.title("🚢 Titanic Survival Predictor")
st.markdown(
    "Interactive Machine Learning Web App built with **Streamlit** and **Scikit-Learn** "
    "for **InternCircle Data Science & AI Internship (Project 05)** by *Roshan Shegokar*."
)

st.divider()

st.subheader("Passenger Details")
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Ticket Class (pclass)",
        options=[1, 2, 3],
        format_func=lambda x: {1: "1st Class (Upper)", 2: "2nd Class (Middle)", 3: "3rd Class (Lower)"}[x]
    )
    sex_label = st.radio("Gender", options=["Female", "Male"], horizontal=True)
    sex = 1 if sex_label == "Female" else 0
    age = st.slider("Age (Years)", min_value=1, max_value=80, value=28)

with col2:
    fare = st.slider("Ticket Fare ($)", min_value=0.0, max_value=300.0, value=32.0, step=1.0)
    sibsp = st.slider("Siblings / Spouses Aboard", min_value=0, max_value=5, value=0)
    parch = st.slider("Parents / Children Aboard", min_value=0, max_value=5, value=0)

input_df = pd.DataFrame([{
    "pclass": pclass,
    "sex": sex,
    "age": age,
    "sibsp": sibsp,
    "parch": parch,
    "fare": fare
}])

st.divider()

if st.button("Predict Survival", type="primary", use_container_width=True):
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    survive_prob = probabilities[1] * 100

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        if prediction == 1:
            st.success("### Outcome: Likely Survived")
        else:
            st.error("### Outcome: Likely Did Not Survive")
    with res_col2:
        st.metric(label="Survival Probability", value=f"{survive_prob:.1f}%")

    st.progress(int(survive_prob))

    with st.expander("View Model Input Features"):
        st.dataframe(input_df, use_container_width=True)
