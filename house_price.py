from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

data = fetch_california_housing(as_frame=True)
df = data.frame

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Scale features
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# Cross validation
cv_scores = cross_val_score(
    model, scaler.fit_transform(X),
    y, cv=5, scoring='r2'
)
print(f"CV R² scores : {cv_scores}")
print(f"Mean CV R²   : {cv_scores.mean():.4f}")
print(f"Std CV R²    : {cv_scores.std():.4f}")
model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)
print(f"Model trained successfully!")
print(f"Mean Squared Error: {mse:.2f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.3, color='steelblue')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.tight_layout()
plt.savefig("results.png")
print("Chart saved as results.png")
