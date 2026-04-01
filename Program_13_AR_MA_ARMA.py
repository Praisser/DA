"""
Program 13
Question: Implement AutoRegressive (AR), Moving Average (MA), and ARMA models
and compare their performance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

np.random.seed(42)
time = pd.date_range(start='2020-01-01', periods=50, freq='M')
sales = 50 + 2 * np.arange(50) + np.random.normal(0, 10, 50)

df = pd.DataFrame({'Month': time, 'Sales': sales}).set_index('Month')
df.plot(title="Monthly Sales Data", figsize=(8, 4))
plt.show()

train, test = df['Sales'][:-10], df['Sales'][-10:]

model_ar = AutoReg(train, lags=3)
model_ar_fit = model_ar.fit()
predictions_ar = model_ar_fit.predict(start=len(train), end=len(train) + len(test) - 1, dynamic=False)
error_ar = mean_squared_error(test, predictions_ar)
print("AR Model MSE:", round(error_ar, 2))

model_ma = ARIMA(train, order=(0, 0, 2))
model_ma_fit = model_ma.fit()
predictions_ma = model_ma_fit.forecast(steps=10)
error_ma = mean_squared_error(test, predictions_ma)
print("MA Model MSE:", round(error_ma, 2))

model_arma = ARIMA(train, order=(2, 0, 2))
model_arma_fit = model_arma.fit()
predictions_arma = model_arma_fit.forecast(steps=10)
error_arma = mean_squared_error(test, predictions_arma)
print("ARMA Model MSE:", round(error_arma, 2))

plt.figure(figsize=(8, 4))
plt.plot(train.index, train, label='Train')
plt.plot(test.index, test, label='Test')
plt.plot(test.index, predictions_ar, label='AR Forecast')
plt.plot(test.index, predictions_ma, label='MA Forecast')
plt.plot(test.index, predictions_arma, label='ARMA Forecast')
plt.legend()
plt.title('AR, MA, and ARMA Forecast Comparison')
plt.show()
