"""
Utilitaires pour le traitement des données
Fonctions d'aide pour la manipulation des données
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_mnist_data():
    """Charge les données MNIST"""
    try:
        from tensorflow.keras.datasets import mnist
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        
        # Normaliser et aplatir
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        
        X_train = X_train.reshape(-1, 784)
        X_test = X_test.reshape(-1, 784)
        
        return X_train, y_train, X_test, y_test
    except ImportError:
        print("TensorFlow non disponible, generation de donnees aleatoires...")
        return generate_random_data()

def generate_random_data():
    """Génère des données aléatoires pour les tests"""
    np.random.seed(42)
    
    # Générer des données aléatoires
    X_train = np.random.rand(60000, 784)
    y_train = np.random.randint(0, 10, 60000)
    X_test = np.random.rand(10000, 784)
    y_test = np.random.randint(0, 10, 10000)
    
    return X_train, y_train, X_test, y_test

def preprocess_data(X, y=None, normalize=True, flatten=True):
    """Preprocess les données"""
    if normalize:
        X = X.astype('float32') / 255.0
    
    if flatten and len(X.shape) > 2:
        X = X.reshape(X.shape[0], -1)
    
    if y is not None:
        return X, y
    return X

def split_data(X, y, test_size=0.2, random_state=42):
    """Divise les données en train/test"""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def normalize_data(X_train, X_test):
    """Normalise les données avec StandardScaler"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def extract_digits_from_image(image_path, target_size=(28, 28)):
    """Extrait les chiffres d'une image"""
    # Charger l'image
    image = cv2.imread(image_path)
    if image is None:
        return None, None
    
    # Convertir en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Seuillage adaptatif
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY_INV, 11, 2)
    
    # Trouver les contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digits = []
    positions = []
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filtrer par taille
        if 20 < w < 100 and 30 < h < 120:
            digit_img = thresh[y:y+h, x:x+w]
            
            # Redimensionner
            digit_resized = cv2.resize(digit_img, target_size)
            
            # Normaliser
            digit_normalized = digit_resized.astype(np.float32) / 255.0
            
            digits.append(digit_normalized.flatten())
            positions.append((x, y, w, h))
    
    return np.array(digits), positions

def visualize_data_samples(X, y, n_samples=10, title="Echantillons de donnees"):
    """Visualise des échantillons de données"""
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(min(n_samples, len(X))):
        img = X[i].reshape(28, 28)
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'Chiffre: {y[i]}')
        axes[i].axis('off')
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig

def create_data_distribution(y, title="Distribution des donnees"):
    """Crée un graphique de distribution des données"""
    unique, counts = np.unique(y, return_counts=True)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(unique, counts, color='skyblue', edgecolor='navy', alpha=0.7)
    
    # Ajouter les valeurs sur les barres
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Chiffre')
    plt.ylabel('Nombre d\'echantillons')
    plt.grid(True, alpha=0.3)
    plt.xticks(unique)
    
    return plt.gcf()

def augment_data(X, y, rotation_range=15, zoom_range=0.2, noise_factor=0.1):
    """Augmente les données avec des transformations"""
    from scipy.ndimage import rotate, zoom
    import random
    
    augmented_X = []
    augmented_y = []
    
    for i in range(len(X)):
        # Données originales
        augmented_X.append(X[i])
        augmented_y.append(y[i])
        
        # Rotation
        if random.random() < 0.5:
            angle = random.uniform(-rotation_range, rotation_range)
            img = X[i].reshape(28, 28)
            rotated = rotate(img, angle, reshape=False)
            augmented_X.append(rotated.flatten())
            augmented_y.append(y[i])
        
        # Zoom
        if random.random() < 0.5:
            zoom_factor = random.uniform(1 - zoom_range, 1 + zoom_range)
            img = X[i].reshape(28, 28)
            zoomed = zoom(img, zoom_factor)
            # Recadrer à 28x28
            if zoomed.shape != (28, 28):
                zoomed = cv2.resize(zoomed, (28, 28))
            augmented_X.append(zoomed.flatten())
            augmented_y.append(y[i])
        
        # Bruit
        if random.random() < 0.5:
            noise = np.random.normal(0, noise_factor, X[i].shape)
            noisy = np.clip(X[i] + noise, 0, 1)
            augmented_X.append(noisy)
            augmented_y.append(y[i])
    
    return np.array(augmented_X), np.array(augmented_y)

def save_data(X, y, filepath):
    """Sauvegarde les données"""
    np.savez(filepath, X=X, y=y)
    print(f"Donnees sauvegardees: {filepath}")

def load_data(filepath):
    """Charge les données"""
    data = np.load(filepath)
    return data['X'], data['y']
