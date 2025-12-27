import streamlit as st
import numpy as np
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

st.set_page_config(page_title="Breast Cancer Prediction", layout="centered")

# ---------------- MODEL ---------------- #
def train_model():
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=10000)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))

    with open("model.pkl", "wb") as f:
        pickle.dump((model, acc), f)

if not os.path.exists("model.pkl"):
    train_model()

with open("model.pkl", "rb") as f:
    model, accuracy = pickle.load(f)

# ---------------- UI ---------------- #
st.title("🩺 Breast Cancer Prediction System")
st.write("Predict whether a tumor is **Benign** or **Malignant** using ML.")

st.sidebar.header("Input Features")

data = load_breast_cancer()
features = []

for feature in data.feature_names:
    value = st.sidebar.slider(
        feature,
        float(data.data[:, data.feature_names.tolist().index(feature)].min()),
        float(data.data[:, data.feature_names.tolist().index(feature)].max())
    )
    features.append(value)

# ---------------- PREDICTION ---------------- #
if st.button("🔍 Predict"):
    input_data = np.array(features).reshape(1, -1)
    prediction = model.predict(input_data)

    st.subheader("Result")
    if prediction[0] == 0:
        st.error("⚠️ Malignant Tumor Detected")
    else:
        st.success("✅ Benign Tumor (No Cancer)")

st.markdown("---")
st.write(f"📊 **Model Accuracy:** `{accuracy * 100:.2f}%`")

st.caption("Developed using Streamlit & Machine Learning")
