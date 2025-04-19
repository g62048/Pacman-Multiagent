import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.cluster import KMeans


# -----------------------------
# Implémentation K-means++
# -----------------------------

def euclidean_distance(a, b):
    return np.linalg.norm(a - b)


def initialize_centroids_kmeanspp(X, K):
    n_samples, _ = X.shape
    centroids = []
    first_idx = np.random.randint(n_samples)
    centroids.append(X[first_idx])

    for _ in range(1, K):
        distances = np.array([
            min([euclidean_distance(x, c) ** 2 for c in centroids])
            for x in X
        ])
        probabilities = distances / distances.sum()
        cumulative_probs = np.cumsum(probabilities)
        r = np.random.rand()
        next_idx = np.searchsorted(cumulative_probs, r)
        centroids.append(X[next_idx])

    return np.array(centroids)


def kmeans(X, K, max_iter=100, tol=1e-4):
    centroids = initialize_centroids_kmeanspp(X, K)

    for _ in range(max_iter):
        labels = np.array([
            np.argmin([euclidean_distance(x, c) for c in centroids])
            for x in X
        ])
        new_centroids = np.array([
            X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
            for k in range(K)
        ])
        if np.linalg.norm(new_centroids - centroids) < tol:
            break
        centroids = new_centroids

    return centroids, labels


# -----------------------------
# Chargement des données
# -----------------------------

iris = load_iris()
X = iris.data
y_true = iris.target
X = StandardScaler().fit_transform(X)

# -----------------------------
# Notre K-means++ custom
# -----------------------------

K = 3
centroids_custom, labels_custom = kmeans(X, K)

inertie_custom = sum(np.min([[euclidean_distance(x, c) ** 2 for c in centroids_custom] for x in X], axis=1))
silhouette_custom = silhouette_score(X, labels_custom)
ari_custom = adjusted_rand_score(y_true, labels_custom)

# -----------------------------
# K-means++ de scikit-learn
# -----------------------------

kmeans_sk = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=42)
labels_sk = kmeans_sk.fit_predict(X)

inertie_sk = kmeans_sk.inertia_
silhouette_sk = silhouette_score(X, labels_sk)
ari_sk = adjusted_rand_score(y_true, labels_sk)

# -----------------------------
# Affichage des métriques
# -----------------------------

print("---- K-means++ fait maison ----")
print(f"Inertie: {inertie_custom:.2f}")
print(f"Silhouette score: {silhouette_custom:.2f}")
print(f"Adjusted Rand Index: {ari_custom:.2f}")

print("\n---- K-means++ sklearn ----")
print(f"Inertie: {inertie_sk:.2f}")
print(f"Silhouette score: {silhouette_sk:.2f}")
print(f"Adjusted Rand Index: {ari_sk:.2f}")

# -----------------------------
# Visualisation 2D PCA
# -----------------------------

from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.title("K-means++ (custom)")
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_custom, cmap="viridis")
plt.xlabel("PC1");
plt.ylabel("PC2")

plt.subplot(1, 2, 2)
plt.title("K-means++ (sklearn)")
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_sk, cmap="plasma")
plt.xlabel("PC1");
plt.ylabel("PC2")

plt.tight_layout()
plt.show()
