"""
Program 2
Question: Apply data pre-processing techniques like handling missing values,
data transformation, and data integration on a given dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Sample dataset with missing values
df1 = pd.DataFrame({
    'ID': [1, 2, 3, 4],
    'Name': ['ram', 'suresh', 'shiva', 'geetha'],
    'Age': [25, np.nan, 30, 40],
    'Salary': [50000, 54000, np.nan, 62000]
})

# Second dataset for integration
df2 = pd.DataFrame({
    'ID': [1, 2, 3, 4],
    'Department': ['HR', 'IT', 'Finance', 'Marketing']
})

print("Original DataFrame 1:")
print(df1)
print("
Original DataFrame 2:")
print(df2)

# Handle missing values
df1['Age'] = df1['Age'].fillna(df1['Age'].mean())
df1['Salary'] = df1['Salary'].fillna(df1['Salary'].median())

# Data transformation using Min-Max Scaling
scaler = MinMaxScaler()
df1[['Age', 'Salary']] = scaler.fit_transform(df1[['Age', 'Salary']])

# Data integration
final_df = pd.merge(df1, df2, on='ID')

print("
Final Preprocessed and Integrated DataFrame:")
print(final_df)
