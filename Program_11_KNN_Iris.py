"""
Program 11
Question: Implement the K-Nearest Neighbor classification technique on Iris dataset.
Estimate the accuracy of the model.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

iris = load_iris()
X = iris.data
y = iris.target

print("Dataset shape:", X.shape)
print("Target classes:", iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("KNN Accuracy:", acc)
print("
Classification Report:
", classification_report(y_test, y_pred, target_names=iris.target_names))
print("
Confusion Matrix:
", confusion_matrix(y_test, y_pred))
