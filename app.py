
import streamlit as st
import joblib
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()

# Application heading
st.title("🏠 California House Price Predictor")

st.write(
    "Enter the housing details below to estimate "
    "the median house value in California."
)

st.divider()

# Input fields
st.subheader("Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    longitude = st.number_input(
        "Longitude",
        min_value=-125.0,
        max_value=-114.0,
        value=-121.0
    )

    housing_median_age = st.number_input(
        "Housing Median Age",
        min_value=1.0,
        max_value=52.0,
        value=20.0
    )

    total_bedrooms = st.number_input(
        "Total Bedrooms",
        min_value=0.0,
        value=400.0
    )

    households = st.number_input(
        "Households",
        min_value=0.0,
        value=350.0
    )

with col2:
    latitude = st.number_input(
        "Latitude",
        min_value=32.0,
        max_value=42.0,
        value=37.0
    )

    total_rooms = st.number_input(
        "Total Rooms",
        min_value=0.0,
        value=2000.0
    )

    population = st.number_input(
        "Population",
        min_value=0.0,
        value=1000.0
    )

    median_income = st.number_input(
        "Median Income",
        min_value=0.0,
        value=4.0
    )

st.divider()

# Prediction button
if st.button("Predict House Price", type="primary"):

    input_data = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed!")

    st.subheader("Estimated Median House Value")

    st.metric(
        label="Predicted Value",
        value=f"${prediction:,.2f}"
    )

    st.caption(
        "This is a model estimate based on the "
        "California housing dataset, not an exact "
        "market valuation of an individual property."
    )

st.divider()

# Model information
st.subheader("Model Information")

st.write("**Algorithm:** Multiple Linear Regression")
st.write("**Dataset:** California Housing Prices")
st.write("**Training Split:** 80%")
st.write("**Testing Split:** 20%")
st.write("**R² Score:** 0.6139")
