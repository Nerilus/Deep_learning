"""
Utilitaires pour le traitement des données
Fonctions d'aide pour la manipulation des données

Ce module contient toutes les fonctions utilitaires pour :
- Charger les données (MNIST ou spécifiques)
- Préprocessing (normalisation, reshape)
- Augmentation de données (rotation, zoom, bruit)
- Extraction de chiffres depuis images
- Visualisation des données
- Sauvegarde/chargement des données
"""
# numpy : bibliothèque fondamentale pour calculs numériques
# Utilisé pour : arrays, opérations mathématiques, manipulation de données
# Pourquoi numpy ? Plus rapide que listes Python, optimisé pour calculs scientifiques
import numpy as np
# cv2 (OpenCV) : bibliothèque de vision par ordinateur
# Utilisé pour : traitement d'images, redimensionnement, seuillage, contours
# Pourquoi OpenCV ? Standard pour traitement d'images, très performant
import cv2
# matplotlib.pyplot : bibliothèque de visualisation
# Utilisé pour : graphiques, affichage d'images, visualisations
# Pourquoi matplotlib ? Standard Python pour visualisation, intégré avec NumPy
import matplotlib.pyplot as plt
# StandardScaler : normalise les données (moyenne=0, écart-type=1)
# Utilisé pour : normalisation des features avant entraînement
# Pourquoi StandardScaler ? Améliore les performances de nombreux modèles ML
from sklearn.preprocessing import StandardScaler
# train_test_split : divise les données en train/test
# Utilisé pour : séparation des données d'entraînement et de test
# Pourquoi scikit-learn ? Fonction standard, gère stratification automatiquement
from sklearn.model_selection import train_test_split

def load_mnist_data():
    """
    Charge les données MNIST
    
    MNIST : dataset standard de 70,000 images de chiffres manuscrits
    - 60,000 pour entraînement
    - 10,000 pour test
    - Images 28x28 pixels en niveaux de gris
    - Labels : chiffres 0-9
    
    Returns:
        Tuple : (X_train, y_train, X_test, y_test)
            X_train : (60000, 784) - images d'entraînement aplaties
            y_train : (60000,) - labels d'entraînement
            X_test : (10000, 784) - images de test aplaties
            y_test : (10000,) - labels de test
    
    Pourquoi cette fonction ?
    - Centralise le chargement MNIST
    - Gère le fallback si TensorFlow non disponible
    - Alternative : Charger directement dans chaque script, mais moins maintenable
    """
    # Bloc try/except pour gérer l'absence de TensorFlow
    try:
        # Import local de mnist depuis TensorFlow
        # Pourquoi local ? Évite d'importer TensorFlow si pas nécessaire
        from tensorflow.keras.datasets import mnist
        # .load_data() : télécharge et charge MNIST depuis internet (première fois)
        # Puis charge depuis cache (~/.keras/datasets/mnist.npz)
        # Retourne : ((X_train, y_train), (X_test, y_test))
        # X : images (uint8, 0-255), shape (n_samples, 28, 28)
        # y : labels (uint8, 0-9), shape (n_samples,)
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        
        # Normaliser et aplatir
        # .astype('float32') : convertit en float32 (nécessaire pour division)
        # Pourquoi float32 ? Précision suffisante, moins de mémoire que float64
        # / 255.0 : normalise de 0-255 à 0.0-1.0
        # Pourquoi normaliser ? Améliore convergence des modèles ML
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        
        # .reshape(-1, 784) : aplatit les images 2D (28,28) en 1D (784,)
        # -1 : dimension automatique (calcule n_samples)
        # 784 : 28 * 28 = 784 pixels
        # Pourquoi aplatir ? La plupart des modèles ML attendent des features 1D
        X_train = X_train.reshape(-1, 784)
        X_test = X_test.reshape(-1, 784)
        
        # Retourne les 4 arrays
        return X_train, y_train, X_test, y_test
    except ImportError:
        # Si TensorFlow n'est pas disponible, génère des données aléatoires
        # Pourquoi fallback ? Permet de tester le code même sans TensorFlow
        print("TensorFlow non disponible, generation de donnees aleatoires...")
        return generate_random_data()

def generate_random_data():
    """
    Génère des données aléatoires pour les tests
    
    Cette fonction crée des données factices pour tester le code
    quand MNIST n'est pas disponible.
    
    Returns:
        Tuple : (X_train, y_train, X_test, y_test) avec données aléatoires
    
    Note : Ces données ne sont pas réalistes, juste pour tester le pipeline
    """
    # np.random.seed(42) : fixe la graine pour reproductibilité
    # Pourquoi 42 ? Convention en programmation (référence "Hitchhiker's Guide")
    # Alternative : N'importe quel nombre fixe, mais 42 est standard
    np.random.seed(42)
    
    # Générer des données aléatoires
    # np.random.rand(60000, 784) : génère array de shape (60000, 784) avec valeurs [0, 1)
    # 60000 : même taille que MNIST train
    # 784 : même taille que MNIST (28x28 aplati)
    X_train = np.random.rand(60000, 784)
    # np.random.randint(0, 10, 60000) : génère 60000 entiers aléatoires entre 0 et 9
    # 0, 10 : range [0, 10) donc 0-9
    y_train = np.random.randint(0, 10, 60000)
    # Même principe pour test (10000 échantillons)
    X_test = np.random.rand(10000, 784)
    y_test = np.random.randint(0, 10, 10000)
    
    return X_train, y_train, X_test, y_test

def preprocess_data(X, y=None, normalize=True, flatten=True):
    """
    Preprocess les données
    
    Cette fonction applique les transformations de base :
    - Normalisation (0-255 → 0-1)
    - Aplatissement (2D → 1D)
    
    Args:
        X : Features (images) - peut être 2D (n, 28, 28) ou 1D (n, 784)
        y : Labels (optionnel)
        normalize : Si True, normalise de 0-255 à 0-1
        flatten : Si True, aplatit les images 2D en 1D
    
    Returns:
        X (et y si fourni) après preprocessing
    
    Pourquoi cette fonction ?
    - Centralise le preprocessing
    - Paramètres configurables (normalize, flatten)
    - Alternative : Préprocessing inline, mais moins réutilisable
    """
    # Normalisation si demandée
    if normalize:
        # Convertit en float32 et divise par 255
        # .astype('float32') : nécessaire car division peut donner float
        X = X.astype('float32') / 255.0
    
    # Aplatissement si demandé et si X est 2D ou plus
    # len(X.shape) > 2 : vérifie si X a plus de 2 dimensions (ex: (n, 28, 28))
    if flatten and len(X.shape) > 2:
        # .reshape(X.shape[0], -1) : garde première dimension, aplatit le reste
        # X.shape[0] : nombre d'échantillons
        # -1 : dimension automatique (calcule le produit des autres dimensions)
        # Exemple : (1000, 28, 28) → (1000, 784)
        X = X.reshape(X.shape[0], -1)
    
    # Retourne X et y si y fourni, sinon seulement X
    if y is not None:
        return X, y
    return X

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Divise les données en train/test
    
    Args:
        X : Features
        y : Labels
        test_size : Proportion pour test (0.2 = 20%)
        random_state : Graine pour reproductibilité
    
    Returns:
        Tuple : (X_train, X_test, y_train, y_test)
    
    Pourquoi train_test_split ?
    - Fonction standard scikit-learn
    - Gère stratification automatiquement (même proportion de classes dans train/test)
    - Alternative : Division manuelle, mais moins robuste
    """
    # train_test_split : divise les données
    # stratify=y : assure même proportion de chaque classe dans train et test
    # Pourquoi stratify ? Évite déséquilibre (ex: tous les 0 dans train, tous les 1 dans test)
    # random_state : pour reproductibilité
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def normalize_data(X_train, X_test):
    """
    Normalise les données avec StandardScaler
    
    StandardScaler : normalise pour avoir moyenne=0 et écart-type=1
    Formule : (x - mean) / std
    
    Args:
        X_train : Features d'entraînement
        X_test : Features de test
    
    Returns:
        Tuple : (X_train_scaled, X_test_scaled, scaler)
            scaler : StandardScaler entraîné (à sauvegarder pour nouvelles données)
    
    Pourquoi StandardScaler ?
    - Améliore performances de nombreux modèles (SVM, Logistic Regression, etc.)
    - Alternative : MinMaxScaler (0-1), mais StandardScaler est plus standard
    
    Important : fit sur train, transform sur test
    - fit() : calcule mean et std sur X_train
    - transform() : applique la même transformation à X_test
    - Pourquoi ? Évite data leakage (ne pas utiliser info du test pour normaliser)
    """
    # Crée un StandardScaler
    scaler = StandardScaler()
    # fit_transform : calcule mean/std sur X_train ET applique la transformation
    # Équivalent à : scaler.fit(X_train) puis scaler.transform(X_train)
    X_train_scaled = scaler.fit_transform(X_train)
    # transform : applique la transformation (utilise mean/std calculés sur train)
    # Important : ne pas faire fit() sur test !
    X_test_scaled = scaler.transform(X_test)
    # Retourne les données normalisées et le scaler (pour sauvegarde)
    return X_train_scaled, X_test_scaled, scaler

def extract_digits_from_image(image_path, target_size=(28, 28)):
    """
    Extrait les chiffres d'une image
    
    Cette fonction :
    1. Charge l'image
    2. Convertit en niveaux de gris
    3. Applique seuillage adaptatif
    4. Trouve les contours (régions de chiffres)
    5. Filtre par taille
    6. Redimensionne à 28x28
    7. Normalise
    
    Args:
        image_path : Chemin vers l'image
        target_size : Taille cible (28, 28) pour MNIST
    
    Returns:
        Tuple : (digits, positions)
            digits : Array numpy des chiffres extraits (n, 784)
            positions : Liste des positions (x, y, w, h) de chaque chiffre
    
    Pourquoi cette fonction ?
    - Utile pour extraire plusieurs chiffres d'une image (ex: tableau de nombres)
    - Alternative : Traiter image entière, mais extraction permet meilleure précision
    """
    # Charger l'image
    # cv2.imread() : charge l'image en BGR (Blue, Green, Red)
    # Retourne None si fichier introuvable ou invalide
    image = cv2.imread(image_path)
    if image is None:
        # Retourne None si image non chargée
        return None, None
    
    # Convertir en niveaux de gris
    # cv2.cvtColor() : convertit entre espaces de couleurs
    # COLOR_BGR2GRAY : BGR → niveaux de gris (1 canal au lieu de 3)
    # Pourquoi grayscale ? MNIST est en niveaux de gris, simplifie le traitement
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Seuillage adaptatif
    # cv2.adaptiveThreshold() : seuillage qui s'adapte localement
    # 255 : valeur maximale (blanc)
    # ADAPTIVE_THRESH_GAUSSIAN_C : utilise moyenne pondérée gaussienne
    # THRESH_BINARY_INV : inverse (fond blanc → noir, chiffre noir → blanc)
    # 11 : taille du voisinage pour calculer le seuil
    # 2 : constante soustraite de la moyenne
    # Pourquoi adaptatif ? Meilleur que seuillage global si éclairage variable
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY_INV, 11, 2)
    
    # Trouver les contours
    # cv2.findContours() : trouve les contours (frontières) des régions blanches
    # thresh : image binaire (noir et blanc)
    # RETR_EXTERNAL : ne garde que les contours externes (ignore les trous)
    # CHAIN_APPROX_SIMPLE : compresse les contours (garde seulement les points essentiels)
    # Retourne : (contours, hierarchy)
    # contours : liste de contours (chaque contour = liste de points)
    # _ : hierarchy (non utilisé ici)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Listes pour stocker les chiffres extraits
    digits = []
    positions = []
    
    # Itère sur chaque contour trouvé
    for contour in contours:
        # cv2.boundingRect() : trouve le rectangle englobant du contour
        # Retourne : (x, y, w, h)
        # x, y : coin supérieur gauche
        # w, h : largeur et hauteur
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filtrer par taille
        # 20 < w < 100 : largeur entre 20 et 100 pixels
        # 30 < h < 120 : hauteur entre 30 et 120 pixels
        # Pourquoi filtrer ? Élimine les petits bruits et les très grands objets
        if 20 < w < 100 and 30 < h < 120:
            # Extraire la région du chiffre
            # thresh[y:y+h, x:x+w] : slice numpy pour extraire la région
            digit_img = thresh[y:y+h, x:x+w]
            
            # Redimensionner à 28x28 (taille standard MNIST)
            # cv2.resize() : redimensionne l'image
            # target_size : (28, 28) - taille cible
            # Pourquoi 28x28 ? Format standard MNIST
            digit_resized = cv2.resize(digit_img, target_size)
            
            # Normaliser de 0-255 à 0-1
            # .astype(np.float32) : convertit en float32
            # / 255.0 : normalise
            digit_normalized = digit_resized.astype(np.float32) / 255.0
            
            # Ajouter à la liste (aplati en 1D)
            # .flatten() : aplatit 2D (28, 28) → 1D (784,)
            digits.append(digit_normalized.flatten())
            # Sauvegarder la position pour référence
            positions.append((x, y, w, h))
    
    # Convertir en array numpy et retourner
    # np.array(digits) : convertit liste en array numpy
    return np.array(digits), positions

def visualize_data_samples(X, y, n_samples=10, title="Echantillons de donnees"):
    """
    Visualise des échantillons de données
    
    Affiche une grille 2x5 d'images avec leurs labels.
    
    Args:
        X : Features (images aplaties)
        y : Labels
        n_samples : Nombre d'échantillons à afficher (max 10)
        title : Titre du graphique
    
    Returns:
        matplotlib.figure.Figure : Figure créée
    
    Pourquoi cette fonction ?
    - Permet de visualiser rapidement les données
    - Utile pour debug et présentation
    """
    # plt.subplots() : crée une grille de sous-graphiques
    # 2, 5 : 2 lignes, 5 colonnes (total 10 emplacements)
    # figsize=(12, 6) : taille de la figure en pouces (largeur, hauteur)
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    # .ravel() : aplatit le tableau 2D d'axes en 1D pour itération facile
    # Exemple : (2, 5) → (10,) pour itérer linéairement
    axes = axes.ravel()
    
    # Itère sur les échantillons (max n_samples ou len(X))
    for i in range(min(n_samples, len(X))):
        # .reshape(28, 28) : reconvertit 1D (784,) → 2D (28, 28) pour affichage
        img = X[i].reshape(28, 28)
        # .imshow() : affiche l'image
        # cmap='gray' : colormap niveaux de gris (noir=0, blanc=1)
        axes[i].imshow(img, cmap='gray')
        # .set_title() : ajoute un titre avec le label
        # f-string : format moderne
        axes[i].set_title(f'Chiffre: {y[i]}')
        # .axis('off') : désactive les axes (plus propre visuellement)
        axes[i].axis('off')
    
    # .suptitle() : titre principal de la figure (au-dessus de tous les sous-graphiques)
    # fontsize=16 : taille de police
    # fontweight='bold' : gras
    plt.suptitle(title, fontsize=16, fontweight='bold')
    # .tight_layout() : ajuste automatiquement l'espacement pour éviter chevauchement
    plt.tight_layout()
    return fig

def create_data_distribution(y, title="Distribution des donnees"):
    """
    Crée un graphique de distribution des données
    
    Affiche un graphique en barres montrant le nombre d'échantillons par classe.
    
    Args:
        y : Labels
        title : Titre du graphique
    
    Returns:
        matplotlib.figure.Figure : Figure créée
    
    Pourquoi cette fonction ?
    - Permet de vérifier l'équilibre des classes
    - Détecte les déséquilibres (certaines classes sous-représentées)
    """
    # np.unique() : trouve les valeurs uniques et leurs comptages
    # y : array de labels
    # return_counts=True : retourne aussi le nombre d'occurrences de chaque valeur
    # Retourne : (unique, counts)
    # unique : array des valeurs uniques [0, 1, 2, ..., 9]
    # counts : array du nombre d'occurrences de chaque valeur
    unique, counts = np.unique(y, return_counts=True)
    
    # Crée une nouvelle figure
    # figsize=(10, 6) : taille en pouces
    plt.figure(figsize=(10, 6))
    # .bar() : crée un graphique en barres
    # unique : positions des barres (chiffres 0-9)
    # counts : hauteurs des barres (nombre d'échantillons)
    # color='skyblue' : couleur des barres
    # edgecolor='navy' : couleur des bordures
    # alpha=0.7 : transparence (0.7 = 70% opaque)
    bars = plt.bar(unique, counts, color='skyblue', edgecolor='navy', alpha=0.7)
    
    # Ajouter les valeurs sur les barres
    # zip() : itère sur bars et counts simultanément
    for bar, count in zip(bars, counts):
        # .text() : ajoute du texte sur le graphique
        # bar.get_x() + bar.get_width()/2 : position x (centre de la barre)
        # bar.get_height() + 0.5 : position y (au-dessus de la barre)
        # str(count) : texte à afficher (le nombre)
        # ha='center' : alignement horizontal centré
        # va='bottom' : alignement vertical en bas
        # fontweight='bold' : gras
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # Titre, labels, grille
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Chiffre')
    plt.ylabel('Nombre d\'echantillons')
    # .grid() : ajoute une grille
    # alpha=0.3 : transparence de la grille
    plt.grid(True, alpha=0.3)
    # .xticks() : définit les positions des ticks sur l'axe x
    # unique : positions (chiffres 0-9)
    plt.xticks(unique)
    
    # .gcf() : Get Current Figure (retourne la figure actuelle)
    return plt.gcf()

def augment_data(X, y, rotation_range=15, zoom_range=0.2, noise_factor=0.1):
    """
    Augmente les données avec des transformations
    
    Data augmentation : technique pour augmenter artificiellement le dataset
    en appliquant des transformations aléatoires aux images.
    Utile quand on a peu de données.
    
    Transformations appliquées :
    - Rotation : -15° à +15°
    - Zoom : 0.8x à 1.2x
    - Bruit gaussien : σ=0.1
    
    Args:
        X : Features (images)
        y : Labels
        rotation_range : Angle max de rotation en degrés
        zoom_range : Facteur de zoom (0.2 = ±20%)
        noise_factor : Intensité du bruit (écart-type)
    
    Returns:
        Tuple : (X_augmented, y_augmented) - données augmentées
    
    Pourquoi data augmentation ?
    - Augmente artificiellement la taille du dataset
    - Améliore la robustesse (modèle voit plus de variations)
    - Alternative : Collecter plus de données, mais plus coûteux
    """
    # Import local de scipy (pour rotation et zoom)
    # Pourquoi local ? Évite d'importer si fonction non utilisée
    from scipy.ndimage import rotate, zoom
    import random
    
    # Listes pour stocker les données augmentées
    augmented_X = []
    augmented_y = []
    
    # Itère sur chaque échantillon
    for i in range(len(X)):
        # Données originales (toujours incluses)
        augmented_X.append(X[i])
        augmented_y.append(y[i])
        
        # Rotation (50% de chance d'être appliquée)
        # random.random() : nombre aléatoire [0, 1)
        # < 0.5 : 50% de chance
        if random.random() < 0.5:
            # random.uniform() : angle aléatoire entre -rotation_range et +rotation_range
            angle = random.uniform(-rotation_range, rotation_range)
            # .reshape(28, 28) : reconvertit en 2D pour rotation
            img = X[i].reshape(28, 28)
            # rotate() : rotation de l'image
            # angle : angle en degrés
            # reshape=False : garde la même taille (28, 28)
            rotated = rotate(img, angle, reshape=False)
            # Aplatit et ajoute
            augmented_X.append(rotated.flatten())
            augmented_y.append(y[i])
        
        # Zoom (50% de chance)
        if random.random() < 0.5:
            # Facteur de zoom aléatoire
            # 1 - zoom_range à 1 + zoom_range : ex. 0.8 à 1.2
            zoom_factor = random.uniform(1 - zoom_range, 1 + zoom_range)
            img = X[i].reshape(28, 28)
            # zoom() : agrandit/rétrécit l'image
            zoomed = zoom(img, zoom_factor)
            # Recadrer à 28x28 si nécessaire (zoom peut changer la taille)
            if zoomed.shape != (28, 28):
                # cv2.resize() : redimensionne à 28x28
                zoomed = cv2.resize(zoomed, (28, 28))
            augmented_X.append(zoomed.flatten())
            augmented_y.append(y[i])
        
        # Bruit (50% de chance)
        if random.random() < 0.5:
            # np.random.normal() : génère bruit gaussien
            # 0 : moyenne
            # noise_factor : écart-type (0.1 = bruit faible)
            # X[i].shape : même forme que l'image
            noise = np.random.normal(0, noise_factor, X[i].shape)
            # Ajoute le bruit et s'assure que les valeurs restent entre 0 et 1
            # np.clip() : limite les valeurs entre 0 et 1
            noisy = np.clip(X[i] + noise, 0, 1)
            augmented_X.append(noisy)
            augmented_y.append(y[i])
    
    # Convertit en arrays numpy et retourne
    return np.array(augmented_X), np.array(augmented_y)

def save_data(X, y, filepath):
    """
    Sauvegarde les données
    
    Utilise le format .npz (NumPy compressé) qui peut stocker plusieurs arrays.
    
    Args:
        X : Features
        y : Labels
        filepath : Chemin du fichier (.npz)
    
    Pourquoi .npz ?
    - Format NumPy standard pour plusieurs arrays
    - Compression automatique (plus petit que .npy séparés)
    - Alternative : .npy séparés, mais .npz est plus pratique
    """
    # np.savez() : sauvegarde plusieurs arrays dans un fichier .npz
    # X=X, y=y : nomme les arrays (clés pour chargement)
    np.savez(filepath, X=X, y=y)
    print(f"Donnees sauvegardees: {filepath}")

def load_data(filepath):
    """
    Charge les données
    
    Args:
        filepath : Chemin du fichier .npz
    
    Returns:
        Tuple : (X, y) - features et labels
    
    Pourquoi cette fonction ?
    - Centralise le chargement
    - Gère le format .npz
    """
    # np.load() : charge le fichier .npz
    # Retourne un objet avec les arrays nommés
    data = np.load(filepath)
    # Accède aux arrays par leur nom (clés utilisées dans savez)
    return data['X'], data['y']
