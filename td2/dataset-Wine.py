import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

# Charger le dataset Wine
wine = load_wine()
X = wine.data # On prend toutes les caractéristiques
feature_names = wine.feature_names

# Sélection de 2 caractéristiques avec des échelles très différentes
X_selected = X[:, [0, 10]] # Alcohol (0) et Proline (10)

# Appliquer KMeans AVANT StandardScaler
kmeans_original = KMeans(n_clusters=3, random_state=42)
y_pred_original = kmeans_original.fit_predict(X_selected)

# Appliquer StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)

# Appliquer KMeans APRÈS StandardScaler
kmeans_scaled = KMeans(n_clusters=3, random_state=42)
y_pred_scaled = kmeans_scaled.fit_predict(X_scaled)

# Afficher les résultats
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Avant StandardScaler
ax[0].scatter(X_selected[:, 0], X_selected[:, 1],
c=y_pred_original, cmap='viridis', edgecolors='k')
ax[0].scatter(kmeans_original.cluster_centers_[:, 0],
kmeans_original.cluster_centers_[:, 1],
s=200, c='red', marker='X', label="Centroids")
ax[0].set_xlabel(feature_names[0]) # Alcohol
ax[0].set_ylabel(feature_names[10]) # Proline
ax[0].set_title("K-Means AVANT StandardScaler")

# Après StandardScaler
ax[1].scatter(X_scaled[:, 0], X_scaled[:, 1],
c=y_pred_scaled, cmap='viridis', edgecolors='k')
ax[1].scatter(kmeans_scaled.cluster_centers_[:, 0],
kmeans_scaled.cluster_centers_[:, 1],
s=200, c='red', marker='X', label="Centroids")
ax[1].set_xlabel(feature_names[0]) # Alcohol
ax[1].set_ylabel(feature_names[10]) # Proline
ax[1].set_title("K-Means APRÈS StandardScaler")

plt.legend()
plt.show()
