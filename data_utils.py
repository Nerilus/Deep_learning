"""
Module utilitaire pour charger et préprocesser les données MNIST
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import tensorflow as tf


def load_mnist_data():
    """
    Charge les données MNIST depuis TensorFlow/Keras
    
    Returns:
        tuple: (X_train, y_train), (X_test, y_test)
    """
    print("Chargement des données MNIST...")
    
    # Charger les données MNIST depuis Keras
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    print(f"Forme des données d'entraînement: {X_train.shape}")
    print(f"Forme des données de test: {X_test.shape}")
    
    return (X_train, y_train), (X_test, y_test)


def preprocess_data(X_train, X_test, y_train, y_test, 
                   normalize=True, flatten=True, 
                   use_pca=False, n_components=None):
    """
    Prépare les données pour l'entraînement
    
    Args:
        X_train, X_test: Images d'entraînement et de test
        y_train, y_test: Labels d'entraînement et de test
        normalize: Si True, normalise les données
        flatten: Si True, aplatit les images en vecteurs 1D
        use_pca: Si True, applique PCA pour réduire la dimensionnalité
        n_components: Nombre de composantes pour PCA
    
    Returns:
        tuple: Données préprocessées (X_train_processed, X_test_processed, 
               y_train, y_test, scaler, pca)
    """
    print("Préprocessing des données...")
    
    # Aplatir les images si demandé
    if flatten:
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        print(f"Images aplaties: {X_train_flat.shape}")
    else:
        X_train_flat = X_train
        X_test_flat = X_test
    
    # Normalisation
    scaler = None
    if normalize:
        scaler = StandardScaler()
        X_train_flat = scaler.fit_transform(X_train_flat)
        X_test_flat = scaler.transform(X_test_flat)
        print("Données normalisées avec StandardScaler")
    
    # PCA pour réduire la dimensionnalité
    pca = None
    if use_pca:
        if n_components is None:
            n_components = min(50, X_train_flat.shape[1])
        
        pca = PCA(n_components=n_components)
        X_train_flat = pca.fit_transform(X_train_flat)
        X_test_flat = pca.transform(X_test_flat)
        
        print(f"PCA appliqué: {X_train_flat.shape[1]} composantes")
        print(f"Variance expliquée: {pca.explained_variance_ratio_.sum():.3f}")
    
    return X_train_flat, X_test_flat, y_train, y_test, scaler, pca


def visualize_data(X, y, n_samples=16, title="Échantillons de données", save_dir="plots", save_plot=True):
    """
    Visualise des échantillons des données MNIST
    
    Args:
        X: Images (peuvent être aplaties ou non)
        y: Labels correspondants
        n_samples: Nombre d'échantillons à afficher
        title: Titre du graphique
        save_dir: Répertoire de sauvegarde
        save_plot: Si True, sauvegarde le graphique
    """
    # Si les images sont aplaties, les remettre en forme 28x28
    if len(X.shape) == 2:
        X = X.reshape(-1, 28, 28)
    
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    axes = axes.ravel()
    
    for i in range(min(n_samples, len(X))):
        axes[i].imshow(X[i], cmap='gray')
        axes[i].set_title(f'Label: {y[i]}')
        axes[i].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    # Sauvegarder le graphique
    if save_plot:
        import os
        from datetime import datetime
        
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        title_clean = title.replace(' ', '_').replace(':', '').replace('/', '_')
        filename = f"data_samples_{title_clean}_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Graphique des échantillons de données sauvegardé dans: {filepath}")
    
    plt.show()


def create_sample_data(X, y, sample_size=1000):
    """
    Crée un échantillon plus petit des données pour des tests rapides
    
    Args:
        X: Données d'entrée
        y: Labels
        sample_size: Taille de l'échantillon
    
    Returns:
        tuple: (X_sample, y_sample)
    """
    indices = np.random.choice(len(X), sample_size, replace=False)
    return X[indices], y[indices]


def get_class_distribution(y):
    """
    Affiche la distribution des classes
    
    Args:
        y: Labels
    """
    unique, counts = np.unique(y, return_counts=True)
    distribution = dict(zip(unique, counts))
    
    print("Distribution des classes:")
    for class_label, count in distribution.items():
        percentage = (count / len(y)) * 100
        print(f"Classe {class_label}: {count} échantillons ({percentage:.1f}%)")
    
    return distribution
