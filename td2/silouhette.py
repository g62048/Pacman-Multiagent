from pyexpat import model
from sklearn.metrics import adjusted_rand_score, silhouette_score

from Iris import y_true, y_kmeans, X

ari = adjusted_rand_score(y_true, y_kmeans)
print(f"Adjusted Rand Index: {ari}")

# Calcul du score de silhouette
silhouette = silhouette_score(X, model.labels_)
print(f"Score de silhouette : {silhouette:.2f}")

# Valeur de l'inertie
print(f"Inertie : {model.inertia_:.2f}")