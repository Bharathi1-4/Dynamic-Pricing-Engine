import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("Dynamic Pricing Engine")
st.write("Enter product details to predict the best price")

np.random.seed(42)
n = 1000
demand_data = np.random.randint(10, 500, n)
competitor_price_data = np.random.uniform(100, 1000, n)
stock_data = np.random.randint(5, 200, n)
season_data = np.random.randint(0, 2, n)
discount_data = np.random.uniform(0, 30, n)

price_data = 200 + demand_data * 1.5 + competitor_price_data * 0.4 - stock_data * 0.8 + season_data * 150 - discount_data * 2

data = pd.DataFrame({
    "demand": demand_data,
    "competitor_price": competitor_price_data,
    "stock": stock_data,
    "season": season_data,
    "discount": discount_data,
    "price": price_data
})

X = data[["demand", "competitor_price", "stock", "season", "discount"]]
y = data["price"]

model = LinearRegression()
model.fit(X, y)

demand = st.slider("Demand", 10, 500, 350)
competitor_price = st.slider("Competitor Price", 100, 1000, 750)
stock = st.slider("Stock Available", 5, 200, 50)
season = st.selectbox("Season", ["Normal", "Festival"])
discount = st.slider("Discount Percentage", 0, 30, 10)

season_value = 1 if season == "Festival" else 0

if st.button("Predict Price"):
    new_product = pd.DataFrame([{
        "demand": demand,
        "competitor_price": competitor_price,
        "stock": stock,
        "season": season_value,
        "discount": discount
    }])
    predicted_price = model.predict(new_product)[0]
    st.success(f"Predicted Dynamic Price: Rs. {predicted_price:.2f}")
