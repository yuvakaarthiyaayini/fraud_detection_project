import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fraud Detection App", layout="wide")

st.title("💳 Fraud Detection System")
st.markdown("Machine Learning based Credit Card Fraud Detection")

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Fraud vs Non-Fraud Distribution")
    
    if "Class" in df.columns:
        fraud_count = df["Class"].value_counts()

        fig, ax = plt.subplots()
        fraud_count.plot(kind="bar", ax=ax)
        ax.set_xticklabels(["Non-Fraud", "Fraud"], rotation=0)
        ax.set_ylabel("Count")
        st.pyplot(fig)

        st.write("Total Transactions:", len(df))
        st.write("Fraud Transactions:", fraud_count.get(1, 0))
        st.write("Non-Fraud Transactions:", fraud_count.get(0, 0))
    else:
        st.warning("Column 'Class' not found in dataset.")

st.subheader("Manual Fraud Prediction")

col1, col2 = st.columns(2)

with col1:
    amount = st.number_input("Transaction Amount", min_value=0.0)
    feature1 = st.number_input("Feature 1")
    feature2 = st.number_input("Feature 2")

with col2:
    feature3 = st.number_input("Feature 3")
    feature4 = st.number_input("Feature 4")
    feature5 = st.number_input("Feature 5")

if st.button("Predict Fraud"):
    input_data = np.array([[amount, feature1, feature2, feature3, feature4, feature5]])
    
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.error("Fraudulent Transaction Detected!")
    else:
        st.success("Legitimate Transaction")

    st.write("Fraud Probability:", round(probability[0][1] * 100, 2), "%")

st.markdown("---")

