import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Exercice 1: Création des matrices
matrix1 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
matrix2 = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
print(matrix1)
print(matrix2)

# Exercice 2: Tableau d'entiers de 0 à 9
arr = np.arange(10)
print(arr)

# Exercice 3: Les 5 premiers éléments
print(arr[:5])

# Exercice 4: Éléments après le 5
print(arr[6:])

# Exercice 5: Éléments de 4 à 7
print(arr[4:8])

# Exercice 6: Éléments pairs
print(arr[::2])

# Exercice 7: Éléments impairs (sans zéro)
print(arr[1::2])

# Exercice 8: Les trois derniers éléments
print(arr[-3:])

# Exercice 9: Ordre inverse
print(arr[::-1])

# Exercice 10: Les 5 premiers en ordre inverse
print(arr[5::-1])

# Exercice 11: Sélection complète avec slicing
print(arr[:])

# Exercice 12: Tester élément par élément pour NaN
test_nan = np.array([1, np.nan, 3, np.nan, 5])
print(np.isnan(test_nan))

# Exercice 13: Trouver le nombre de lignes et colonnes d'une matrice
matrix = np.random.randint(10, size=(4, 5))
print("Matrice:", matrix)
print("Lignes:", matrix.shape[0], "Colonnes:", matrix.shape[1])

# Exercice 14: Trouver les données manquantes
data = np.array([[1, 2, np.nan], [4, np.nan, 6], [7, 8, 9]])
print("Données manquantes:", np.isnan(data))

# Tracé d'une courbe sinusoïdale
x = np.arange(0, 3 * np.pi, 0.2)
y = np.sin(x)
plt.plot(x, y)
plt.show()

x = np.linspace(0, 10, 100)
plt.plot(x, np.sin(x), '-')
plt.plot(x, np.cos(x), '--')
plt.show()

# Méthode du coude et indice de silhouette
plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
plt.title('Méthode du coude (WCSS)', fontsize=14)
plt.xlabel('Nombre de clusters (k)', fontsize=12)
plt.ylabel('WCSS (inertie)', fontsize=12)

plt.subplot(1, 2, 2)
plt.title('Indice de silhouette moyen', fontsize=14)
plt.xlabel('Nombre de clusters (k)', fontsize=12)
plt.ylabel('Indice de silhouette', fontsize=12)
plt.tight_layout()
plt.show()

# Exercices Pandas
print(pd.__version__)

ar = np.array([[1.1, 2, 3.3, 4], [2.7, 10, 5.4, 7], [5.3, 9, 1.5, 15]])
df = pd.DataFrame(ar, index=['a1', 'a2', 'a3'], columns=['A', 'B', 'C', 'D'])
print(df)

data = [['Alex', 10], ['Bob', 12]]
df = pd.DataFrame(data, columns=['Name', 'Age'])
print(df)

exam_data = {
    'name': ['Anastasia', 'Dima', 'Katherine', 'James', 'Emily',
             'Michael', 'Matthew', 'Laura', 'Kevin', 'Jonas'],
    'score': [12.5, 9, 16.5, np.nan, 9, 20, 14.5, np.nan, 8, 19],
    'attempts': [1, 3, 2, 3, 2, 3, 1, 1, 2, 1],
    'qualify': ['yes', 'no', 'yes', 'no', 'no', 'yes', 'yes', 'no', 'no', 'yes']
}
df = pd.DataFrame(exam_data)
print("Original DataFrame")
print(df)
print(df.shape)
print(df.head())

df = df.dropna()
print(df)
