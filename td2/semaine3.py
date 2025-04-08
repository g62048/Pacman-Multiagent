import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_breast_cancer

# Charger le dataset Iris
iris = load_iris()
iris_df = pd.DataFrame(data=np.c_[iris['data'], iris['target']],
                       columns=iris['feature_names'] + ['target'])
X_iris = iris_df.drop('target', axis=1)
y_iris = iris_df['target']

# Charger le dataset Wine
url_wine = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data"
wine_columns = ['target', 'alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium',
                'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins',
                'color_intensity', 'hue', 'od280_od315', 'proline']
wine_df = pd.read_csv(url_wine, header=None, names=wine_columns)
X_wine = wine_df.drop('target', axis=1)
y_wine = wine_df['target']

# Charger le dataset Breast Cancer
cancer = load_breast_cancer()
cancer_df = pd.DataFrame(data=np.c_[cancer['data'], cancer['target']],
                         columns=list(cancer['feature_names']) + ['target'])
X_cancer = cancer_df.drop('target', axis=1)
y_cancer = cancer_df['target']

# Charger le dataset Mall_Customers
df_mall = pd.read_csv("Mall_Customers.csv")

df_mall.drop(columns=['CustomerID'], inplace=True)
df_mall.loc[5:10, "Age"] = np.nan  # Introduire des valeurs manquantes
df_mall.loc[15:20, "Annual Income (k$)"] = np.nan

# Imputation des valeurs manquantes
imputer = SimpleImputer(strategy="mean")
df_mall[['Age', 'Annual Income (k$)']] = imputer.fit_transform(df_mall[['Age', 'Annual Income (k$)']])
X_mall = df_mall[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]


# Fonction d'application du clustering K-Means
def apply_kmeans(X, y, dataset_name, k_values=[2, 3]):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=0, n_init=10)
        model.fit(X_scaled)
        y_pred = model.labels_

        ari = adjusted_rand_score(y, y_pred)
        print(f"{dataset_name} - K={k} - ARI: {ari:.4f} - Inertie: {model.inertia_:.2f}")

        plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_pred, cmap='viridis', s=50)
        plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], s=100, c='red', label='Centroids')
        plt.title(f'K-Means Clustering ({dataset_name}, K={k})')
        plt.xlabel('Feature 1 (standardized)')
        plt.ylabel('Feature 2 (standardized)')
        plt.legend()
        plt.show()


# Appliquer K-Means aux datasets
apply_kmeans(X_iris, y_iris, "Iris")
apply_kmeans(X_wine, y_wine, "Wine")
apply_kmeans(X_cancer, y_cancer, "Breast Cancer")
apply_kmeans(X_mall, None, "Mall Customers", k_values=[3, 5])
