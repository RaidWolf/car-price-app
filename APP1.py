import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.formula.api import ols

st.title("🚗 Car Price Prediction App")

# Upload file
uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx"])

if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)

    st.subheader("Dataset Preview")
    st.write(df.head())

    # Preprocessing
    df['seller_type_Dealer'] = np.where(df['seller_type'] == 'Dealer', 1, 0)

    # Sidebar inputs
    st.sidebar.header("Enter Car Details")

    vehicle_age = st.sidebar.slider("Vehicle Age", 0, 20, 5)
    mileage = st.sidebar.slider("Mileage", 5, 40, 15)
    seller_type = st.sidebar.selectbox("Seller Type", ["Dealer", "Individual"])
    transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])

    seller_type_Dealer = 1 if seller_type == "Dealer" else 0
    transmission_Manual = 1 if transmission == "Manual" else 0

    # Model
    model = ols(
        'selling_price ~ vehicle_age + mileage + seller_type_Dealer',
        data=df
    ).fit()

    st.subheader("Model Summary")
    st.text(model.summary())

    # Prediction
    input_data = pd.DataFrame({
        'vehicle_age': [vehicle_age],
        'mileage': [mileage],
        'seller_type_Dealer': [seller_type_Dealer]
    })

    prediction = model.predict(input_data)

    st.subheader("💰 Predicted Selling Price")
    st.success(f"₹ {prediction.values[0]:,.2f}")

    # Visualization
    st.subheader("📊 Price vs Vehicle Age")
    fig, ax = plt.subplots()
    sns.scatterplot(x=df['vehicle_age'], y=df['selling_price'])
    plt.xlabel("Vehicle Age")
    plt.ylabel("Selling Price")
    st.pyplot(fig)

else:
    st.warning("Please upload your dataset to proceed.")
    