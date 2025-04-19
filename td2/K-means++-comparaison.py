import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.datasets import load_iris, load_wine, load_breast_cancer

def evaluate_kmeans(X, y_true, init_method):
    print(f"\n--- KMeans ({init_method}) ---")
    distortions = []
    silhouettes = []
    K_range = range(2, 11)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, init=init_method, n_init=10, random_state=0)
        kmeans.fit(X)
        distortions.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X, kmeans.labels_))

    best_k = K_range[np.argmax(silhouettes)]
    print(f"Meilleur K (Silhouette): {best_k}")

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(K_range, distortions, marker='o')
    plt.title(f"Courbe du coude ({init_method})")
    plt.xlabel('Nombre de clusters')
    plt.ylabel('Inertie')

    plt.subplot(1, 2, 2)
    plt.plot(K_range, silhouettes, marker='o')
    plt.title(f"Score de silhouette ({init_method})")
    plt.xlabel('Nombre de clusters')
    plt.ylabel('Silhouette')
    plt.tight_layout()
    plt.show()

    # Appliquer KMeans avec le meilleur K
    kmeans_final = KMeans(n_clusters=best_k, init=init_method, n_init=10, random_state=0)
    y_pred = kmeans_final.fit_predict(X)

    # Évaluation
    ari = adjusted_rand_score(y_true, y_pred)
    silhouette = silhouette_score(X, y_pred)
    print(f"Adjusted Rand Index: {ari:.4f}")
    print(f"Inertie: {kmeans_final.inertia_:.2f}")
    print(f"Score de silhouette: {silhouette:.4f}")

    # Visualisation PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    plt.figure()
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_pred, palette="Set2", legend='full')
    plt.title(f"Clustering avec {init_method} (PCA)")
    plt.show()

    return best_k, ari, silhouette

def process_dataset(name, dataset):
    print(f"\n{'='*20} {name} Dataset {'='*20}")
    X = dataset.data
    y = dataset.target
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # KMeans classique
    k1, ari1, sil1 = evaluate_kmeans(X_scaled, y, init_method="random")
    # KMeans++
    k2, ari2, sil2 = evaluate_kmeans(X_scaled, y, init_method="k-means++")

    print(f"\nComparaison {name}:")
    print(f"KMeans random → K={k1}, ARI={ari1:.4f}, Silhouette={sil1:.4f}")
    print(f"KMeans++     → K={k2}, ARI={ari2:.4f}, Silhouette={sil2:.4f}")

# Chargement et traitement des datasets
datasets = {
    "Iris": load_iris(),
    "Wine": load_wine(),
    "Breast Cancer": load_breast_cancer()
}

for name, ds in datasets.items():
    process_dataset(name, ds)
