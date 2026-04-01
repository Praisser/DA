"""
Program 14
Question: Implement an ARIMA model on a time-series dataset and evaluate its performance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error

np.random.seed(42)
time = pd.date_range(start='2020-01-01', periods=60, freq='M')
sales = 100 + 2 * np.arange(60) + np.random.normal(0, 10, 60)

df = pd.DataFrame({'Month': time, 'Sales': sales}).set_index('Month')
df.plot(title="Monthly Sales Data", figsize=(8, 4))
plt.show()

result = adfuller(df['Sales'])
print('ADF Statistic:', result[0])
print('p-value:', result[1])

df_diff = df['Sales'].diff().dropna()

result_diff = adfuller(df_diff)
print('ADF Statistic (after differencing):', result_diff[0])
print('p-value:', result_diff[1])

df_diff.plot(title="Differenced Series", figsize=(8, 4))
plt.show()

plot_acf(df_diff)
plot_pacf(df_diff)
plt.show()

train = df['Sales'][:-10]
test = df['Sales'][-10:]

model = ARIMA(train, order=(1, 1, 1))
model_fit = model.fit()

print(model_fit.summary())

forecast = model_fit.forecast(steps=10)
error = mean_squared_error(test, forecast)
print("Test MSE:", round(error, 2))

plt.figure(figsize=(8, 4))
plt.plot(train.index, train, label='Train')
plt.plot(test.index, test, label='Test')
plt.plot(test.index, forecast, label='ARIMA Forecast')
plt.legend()
plt.title('ARIMA(1,1,1) Forecast')
plt.show()
