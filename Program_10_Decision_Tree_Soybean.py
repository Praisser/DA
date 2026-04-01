"""
Program 10
Question: Implement Decision Tree Classification model on Soybean dataset.
Estimate accuracy of the model.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Replace the file name below with the correct Soybean dataset path
# Example: df = pd.read_csv('soybean_sample.csv')
df = pd.read_csv('soybean_sample.csv')

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

X = df.drop(columns=['class'])
y = df['class']

X = pd.get_dummies(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

dt_model = DecisionTreeClassifier(criterion='entropy', random_state=42)
dt_model.fit(X_train, y_train)

y_pred = dt_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("
Classification Report:
", classification_report(y_test, y_pred))
print("
Confusion Matrix:
", confusion_matrix(y_test, y_pred))
