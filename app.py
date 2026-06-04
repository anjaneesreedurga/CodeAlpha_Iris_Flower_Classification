import streamlit as st
import joblib

# Load trained model
model = joblib.load("iris_model.pkl")

st.title("🌸 Iris Flower Classification App")

st.write("Enter the flower measurements below:")

sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.5)
sepal_width = st.slider("Sepal Width", 2.0, 5.0, 3.0)
petal_length = st.slider("Petal Length", 1.0, 7.0, 4.0)
petal_width = st.slider("Petal Width", 0.1, 3.0, 1.0)

if st.button("Predict Species"):

    import pandas as pd

    input_data = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=[
            "SepalLengthCm",
            "SepalWidthCm",
            "PetalLengthCm",
            "PetalWidthCm"
        ]
    )

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    st.success(f"Predicted Species: {prediction[0]}")

    confidence = max(probability[0]) * 100

    st.info(f"Confidence Score: {confidence:.2f}%")