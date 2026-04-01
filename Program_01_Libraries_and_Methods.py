"""
Program 1
Question: Demonstrate commonly used Data Analytics libraries and basic methods in Python.
"""

import numpy as np
import pandas as pd

print("=== NumPy Methods ===")
arr1 = np.array([1, 2, 3])
arr2 = np.zeros((2, 2))
arr3 = np.ones((1, 3))
print("Array 1:", arr1)
print("Zeros Array:
", arr2)
print("Ones Array:
", arr3)

arr = np.array([1, 2, 3])
print("Sum:", np.sum(arr))
print("Mean:", np.mean(arr))
print("Max:", np.max(arr))

arr = np.array([[1, 2], [3, 4]])
print("First row:", arr[0])
print("Second column:", arr[:, 1])

arr = np.array([[1, 2, 3], [4, 5, 6]])
print("Shape before reshape:", arr.shape)
arr = arr.reshape(3, 2)
print("Reshaped array:
", arr)

print("
=== Pandas Methods ===")
df = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
print("DataFrame:
", df)
print("Head:
", df.head())
print("Describe:
", df.describe())
print("Column A:
", df['A'])
print("Row 0 using loc:
", df.loc[0])
print("Element at [0,1] using iloc:", df.iloc[0, 1])

df2 = pd.DataFrame({'Group': ['A', 'A', 'B'], 'Val': [1, 2, 3]})
print("
Grouped Sum:
", df2.groupby('Group').sum())
