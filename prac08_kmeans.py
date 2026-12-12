import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Iris dataset
iris = load_iris()
X = iris.data

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create K-Means model
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
# Fit model and predict clusters
clusters = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(8, 5))
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=clusters,
    cmap='viridis',
    s=50
)
plt.xlabel('Sepal Length (Scaled)')
plt.ylabel('Sepal Width (Scaled)')
plt.title('K-Means Clustering on Iris Dataset')
plt.show()


from sklearn.metrics import adjusted_rand_score, silhouette_score
# Compare clusters with actual species
ari = adjusted_rand_score(iris.target, clusters)
# Measure cluster quality
silhouette = silhouette_score(X_scaled, clusters)

print("\nActual Species:")
print(iris.target)

print("\nPredicted Clusters:")
print(clusters)


#diff k
for k in range(2, 6):
    model = KMeans(n_clusters=k, random_state=42,n_init=10)
    labels = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print("Clusters:", k, "Silhouette Score:", score)


