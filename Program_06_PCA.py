"""
Program 6
Question: Implement Principal Component Analysis (PCA) in Python and display the
reduced data and explained variance.
"""

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = {
    'Math': [90, 85, 70, 60, 95],
    'Physics': [88, 82, 65, 63, 92]
}
df = pd.DataFrame(data)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

pca = PCA(n_components=1)
X_pca = pca.fit_transform(X_scaled)

print("Original Data:
", df)
print("
Reduced Data (1D after PCA):
", X_pca)
print("
Explained Variance Ratio:", pca.explained_variance_ratio_)
