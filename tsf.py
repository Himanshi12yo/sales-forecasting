import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

st.set_page_config(page_title="Sales Forecasting", layout="wide")
st.title("📊 Sales Forecasting using XGBoost")

# File uploader
uploaded_file = st.file_uploader("Upload your sales CSV file", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)

    # Convert 'Order Date' to datetime
    try:
        data['Order Date'] = pd.to_datetime(data['Order Date'], format='%d/%m/%Y')
    except Exception as e:
        st.error("Date format should be DD/MM/YYYY. Error: " + str(e))
        st.stop()

    # Preview data
    st.subheader("📁 Uploaded Data")
    st.write(data.head())

    # Sales trend plot
    sales_by_date = data.groupby('Order Date')['Sales'].sum().reset_index()
    st.subheader("📈 Sales Trend")
    fig1, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(sales_by_date['Order Date'], sales_by_date['Sales'], color='red', label='Sales')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Sales')
    ax1.set_title('Sales Over Time')
    ax1.grid(True)
    ax1.legend()
    st.pyplot(fig1)

    # Sidebar for model parameters
    st.sidebar.header("⚙️ Model Parameters")
    lag = st.sidebar.slider("Lag Value", 1, 30, 5)
    n_estimators = st.sidebar.slider("Number of Estimators", 50, 500, 100, step=50)
    learning_rate = st.sidebar.slider("Learning Rate", 0.01, 0.5, 0.1)
    max_depth = st.sidebar.slider("Max Tree Depth", 1, 10, 5)

    # Create lagged features
    def create_lagged_features(data, lag=1):
        lagged_data = data.copy()
        for i in range(1, lag+1):
            lagged_data[f'lag_{i}'] = lagged_data['Sales'].shift(i)
        return lagged_data

    sales_with_lags = create_lagged_features(data[['Order Date', 'Sales']], lag)
    sales_with_lags = sales_with_lags.dropna()
    X = sales_with_lags.drop(columns=['Order Date', 'Sales'])
    y = sales_with_lags['Sales']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # Train model
    model_xgb = xgb.XGBRegressor(objective='reg:squarederror',
                                 n_estimators=n_estimators,
                                 learning_rate=learning_rate,
                                 max_depth=max_depth)
    model_xgb.fit(X_train, y_train)
    predictions_xgb = model_xgb.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions_xgb))

    st.subheader("📉 Model Performance")
    st.success(f"RMSE: {rmse:.2f}")

    # Actual vs Predicted plot
    st.subheader("🔍 Actual vs Predicted Sales")
    fig2, ax2 = plt.subplots(figsize=(12, 5))
    ax2.plot(y_test.index, y_test, label='Actual Sales', color='red')
    ax2.plot(y_test.index, predictions_xgb, label='Predicted Sales', color='green')
    ax2.set_title("Forecasted Sales")
    ax2.set_xlabel("Index")
    ax2.set_ylabel("Sales")
    ax2.grid(True)
    ax2.legend()
    st.pyplot(fig2)
else:
    st.info("📂 Please upload a CSV file to begin.")

