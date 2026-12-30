import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Titanic Survival Predictor | InternCircle ML App",
    page_icon="🚢",
    layout="centered"
)

def build_fallback_model():
    np.random.seed(42)
    n = 891
    pclass = np.random.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
    sex = np.random.choice([0, 1], size=n, p=[0.65, 0.35])
    age = np.clip(np.random.normal(29.7, 13.0, size=n), 0.5, 80.0)
    sibsp = np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.68, 0.23, 0.04, 0.03, 0.02])
    parch = np.random.choice([0, 1, 2, 3], size=n, p=[0.76, 0.13, 0.09, 0.02])
    fare = np.where(pclass == 1, np.random.uniform(30, 250, n),
           np.where(pclass == 2, np.random.uniform(12, 45, n),
                    np.random.uniform(6, 22, n)))
    logit = -1.2 + 2.4 * sex - 0.9 * (pclass - 1) - 0.025 * (age - 25) + 0.004 * fare - 0.25 * sibsp
    y = (np.random.rand(n) < (1 / (1 + np.exp(-logit)))).astype(int)
    X = pd.DataFrame({
        "pclass": pclass, "sex": sex, "age": np.round(age, 1),
        "sibsp": sibsp, "parch": parch, "fare": np.round(fare, 2)
    })
    clf = DecisionTreeClassifier(max_depth=4, min_samples_split=10, random_state=42)
    clf.fit(X, y)
    return clf

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "titanic_model.joblib")
    try:
        return joblib.load(model_path)
    except Exception:
        clf = build_fallback_model()
        joblib.dump(clf, "/tmp/titanic_model.joblib")
        return joblib.load("/tmp/titanic_model.joblib")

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
