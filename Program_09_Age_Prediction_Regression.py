"""
Program 9
Question: Design and demonstrate a regression model to predict the age of a person
and evaluate the performance of the model.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)
n_samples = 200

height = np.random.normal(165, 10, n_samples)
weight = np.random.normal(65, 12, n_samples)
exercise = np.random.normal(1, 0.5, n_samples)

age = (0.3 * height) + (0.2 * weight) - (5 * exercise) + np.random.normal(0, 10, n_samples)

df = pd.DataFrame({
    "Height": height,
    "Weight": weight,
    "Exercise": exercise,
    "Age": age
})

print(df.head())

X = df[["Height", "Weight", "Exercise"]]
y = df["Age"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("
Model Performance:")
print("Mean Squared Error (MSE):", round(mse, 2))
print("R² Score:", round(r2, 2))

print("
Regression Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef:.2f}")
print("Intercept:", round(model.intercept_, 2))

plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Age")
plt.ylabel("Predicted Age")
plt.title("Actual vs Predicted Age")
plt.show()
