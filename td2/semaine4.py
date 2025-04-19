import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_breast_cancer, load_wine
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def run_clustering(dataset_name, data, target):
    print(f"\n=== {dataset_name.upper()} ===")

    # Normalisation
    X = StandardScaler().fit_transform(data)

    inertias = []
    silhouettes = []
    K_range = range(2, 11)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X, kmeans.labels_))

    # Méthode du coude
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(K_range, inertias, marker='o')
    plt.title(f"Elbow Method – {dataset_name}")
    plt.xlabel("Nombre de clusters (K)")
    plt.ylabel("Inertie")

    # Méthode silhouette
    plt.subplot(1, 2, 2)
    plt.plot(K_range, silhouettes, marker='o', color='green')
    plt.title(f"Silhouette Score – {dataset_name}")
    plt.xlabel("Nombre de clusters (K)")
    plt.ylabel("Silhouette")

    plt.tight_layout()
    plt.show()

    # Choix d’un K optimal (ex: celui avec le meilleur score silhouette)
    best_k = K_range[np.argmax(silhouettes)]
    model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    y_pred = model.fit_predict(X)

    # Évaluation
    ari = adjusted_rand_score(target, y_pred)
    silhouette = silhouette_score(X, y_pred)
    inertia = model.inertia_

    print(f"Meilleur K : {best_k}")
    print(f"Adjusted Rand Index : {ari:.3f}")
    print(f"Silhouette Score : {silhouette:.3f}")
    print(f"Inertie : {inertia:.2f}")


# === IRIS ===
iris = load_iris()
run_clustering("Iris", iris.data, iris.target)

# === BREAST CANCER ===
cancer = load_breast_cancer()
run_clustering("Breast Cancer", cancer.data, cancer.target)

# === WINE ===
wine = load_wine()
run_clustering("Wine", wine.data, wine.target)
