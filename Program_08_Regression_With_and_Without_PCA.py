"""
Program 8
Question: Implement a regression model and compare the performance of the model
with dimensionality reduction and without dimensionality reduction.
"""

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score

data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred1 = lr.predict(X_test)

mse1 = mean_squared_error(y_test, y_pred1)
r2_1 = r2_score(y_test, y_pred1)

print("Model WITHOUT PCA:")
print("Mean Squared Error:", mse1)
print("R2 Score:", r2_1)

pca = PCA(n_components=5)
X_pca = pca.fit_transform(X_scaled)

X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

lr_pca = LinearRegression()
lr_pca.fit(X_train_pca, y_train_pca)
y_pred2 = lr_pca.predict(X_test_pca)

mse2 = mean_squared_error(y_test_pca, y_pred2)
r2_2 = r2_score(y_test_pca, y_pred2)

print("
Model WITH PCA (5 components):")
print("Mean Squared Error:", mse2)
print("R2 Score:", r2_2)

print("
Performance Comparison:")
print(f"Without PCA -> MSE: {mse1:.2f}, R2: {r2_1:.2f}")
print(f"With PCA -> MSE: {mse2:.2f}, R2: {r2_2:.2f}")
