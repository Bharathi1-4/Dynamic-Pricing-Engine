import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Create sample product pricing data
np.random.seed(42)
n = 1000

demand = np.random.randint(10, 500, n)
competitor_price = np.random.uniform(100, 1000, n)
stock = np.random.randint(5, 200, n)
season = np.random.randint(0, 2, n)  # 0 = Normal, 1 = Festival
discount = np.random.uniform(0, 30, n)

# Price depends on demand, competitor price, stock and season
price = (
    200
    + demand * 1.5
    + competitor_price * 0.4
    - stock * 0.8
    + season * 150
    - discount * 2
    + np.random.normal(0, 20, n)
)

data = pd.DataFrame({
    "demand": demand,
    "competitor_price": competitor_price,
    "stock": stock,
    "season": season,
    "discount": discount,
    "price": price
})

print("Sample Data:")
print(data.head())

X = data[["demand", "competitor_price", "stock", "season", "discount"]]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nModel Performance:")
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Predict price for a new product
new_product = pd.DataFrame([{
    "demand": 350,
    "competitor_price": 750,
    "stock": 50,
    "season": 1,
    "discount": 10
}])

predicted_price = model.predict(new_product)[0]
print("\nPredicted Dynamic Price: Rs.", round(predicted_price, 2))
