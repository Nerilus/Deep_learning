"""
Module utilitaire pour les modèles et la visualisation des résultats
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import tensorflow as tf
from tensorflow import keras
import pickle
import os
from datetime import datetime


def create_sklearn_models():
    """
    Crée une collection de modèles scikit-learn pour comparaison
    
    Returns:
        dict: Dictionnaire des modèles
    """
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            random_state=42,
            multi_class='ovr'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        'SVM': SVC(
            kernel='rbf',
            random_state=42,
            probability=True
        )
    }
    return models


def create_tensorflow_model(input_shape, num_classes=10):
    """
    Crée un modèle de réseau de neurones avec TensorFlow/Keras
    
    Args:
        input_shape: Forme des données d'entrée
        num_classes: Nombre de classes (10 pour MNIST)
    
    Returns:
        tf.keras.Model: Modèle compilé
    """
    model = keras.Sequential([
        keras.layers.Dense(128, activation='relu', input_shape=(input_shape,)),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_sklearn_models(models, X_train, y_train, X_test, y_test):
    """
    Entraîne les modèles scikit-learn et retourne les résultats
    
    Args:
        models: Dictionnaire des modèles
        X_train, y_train: Données d'entraînement
        X_test, y_test: Données de test
    
    Returns:
        dict: Résultats des modèles
    """
    results = {}
    
    for name, model in models.items():
        print(f"\nEntraînement de {name}...")
        
        # Entraînement
        model.fit(X_train, y_train)
        
        # Prédictions
        y_pred = model.predict(X_test)
        y_pred_proba = None
        
        # Probabilités si disponibles
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)
        
        # Calcul de l'accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'accuracy': accuracy
        }
        
        print(f"Accuracy de {name}: {accuracy:.4f}")
    
    return results


def train_tensorflow_model(model, X_train, y_train, X_test, y_test, 
                          epochs=10, batch_size=32, validation_split=0.1):
    """
    Entraîne le modèle TensorFlow
    
    Args:
        model: Modèle TensorFlow
        X_train, y_train: Données d'entraînement
        X_test, y_test: Données de test
        epochs: Nombre d'époques
        batch_size: Taille des batches
        validation_split: Proportion des données pour validation
    
    Returns:
        tuple: (history, y_pred, accuracy)
    """
    print("\nEntraînement du modèle TensorFlow...")
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        )
    ]
    
    # Entraînement
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1
    )
    
    # Évaluation
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    print(f"Accuracy TensorFlow: {test_accuracy:.4f}")
    
    return history, y_pred, test_accuracy, y_pred_proba


def plot_training_history(history, save_dir="plots", save_plot=True):
    """
    Affiche l'historique d'entraînement du modèle TensorFlow
    
    Args:
        history: Historique d'entraînement de Keras
        save_dir: Répertoire de sauvegarde
        save_plot: Si True, sauvegarde le graphique
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Accuracy du modèle')
    ax1.set_xlabel('Époque')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    # Loss
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Loss du modèle')
    ax2.set_xlabel('Époque')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    
    # Sauvegarder le graphique
    if save_plot:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"training_history_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Graphique d'historique d'entraînement sauvegardé dans: {filepath}")
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, model_name, class_names=None, save_dir="plots", save_plot=True):
    """
    Affiche la matrice de confusion
    
    Args:
        y_true: Vraies étiquettes
        y_pred: Prédictions
        model_name: Nom du modèle
        class_names: Noms des classes
        save_dir: Répertoire de sauvegarde
        save_plot: Si True, sauvegarde le graphique
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Matrice de confusion - {model_name}')
    plt.xlabel('Prédictions')
    plt.ylabel('Vraies étiquettes')
    
    # Sauvegarder le graphique
    if save_plot:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name_clean = model_name.replace(' ', '_').replace(':', '').replace('/', '_')
        filename = f"confusion_matrix_{model_name_clean}_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Matrice de confusion sauvegardée dans: {filepath}")
    
    plt.show()


def compare_models(results_dict, tf_accuracy=None, save_dir="plots", save_plot=True):
    """
    Compare les performances de tous les modèles
    
    Args:
        results_dict: Résultats des modèles scikit-learn
        tf_accuracy: Accuracy du modèle TensorFlow
        save_dir: Répertoire de sauvegarde
        save_plot: Si True, sauvegarde le graphique
    """
    model_names = list(results_dict.keys())
    accuracies = [results_dict[name]['accuracy'] for name in model_names]
    
    if tf_accuracy is not None:
        model_names.append('TensorFlow')
        accuracies.append(tf_accuracy)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies)
    plt.title('Comparaison des performances des modèles')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    # Ajouter les valeurs sur les barres
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Sauvegarder le graphique
    if save_plot:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"models_comparison_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Graphique de comparaison des modèles sauvegardé dans: {filepath}")
    
    plt.show()


def print_detailed_results(results_dict, y_test, tf_results=None):
    """
    Affiche les résultats détaillés de tous les modèles
    
    Args:
        results_dict: Résultats des modèles scikit-learn
        y_test: Vraies étiquettes de test
        tf_results: Résultats du modèle TensorFlow (y_pred, accuracy)
    """
    print("\n" + "="*50)
    print("RÉSULTATS DÉTAILLÉS")
    print("="*50)
    
    for name, results in results_dict.items():
        print(f"\n{name}:")
        print(f"Accuracy: {results['accuracy']:.4f}")
        print("\nRapport de classification:")
        print(classification_report(y_test, results['y_pred']))
    
    if tf_results is not None:
        tf_y_pred, tf_accuracy = tf_results
        print(f"\nTensorFlow:")
        print(f"Accuracy: {tf_accuracy:.4f}")
        print("\nRapport de classification:")
        print(classification_report(y_test, tf_y_pred))


def visualize_predictions(X_test, y_test, y_pred, model_name, n_samples=16, save_dir="plots", save_plot=True):
    """
    Visualise des prédictions avec les vraies étiquettes
    
    Args:
        X_test: Images de test
        y_test: Vraies étiquettes
        y_pred: Prédictions
        model_name: Nom du modèle
        n_samples: Nombre d'échantillons à afficher
        save_dir: Répertoire de sauvegarde
        save_plot: Si True, sauvegarde le graphique
    """
    # Remettre les images en forme si elles sont aplaties
    if len(X_test.shape) == 2:
        X_test = X_test.reshape(-1, 28, 28)
    
    # Sélectionner des échantillons aléatoires
    indices = np.random.choice(len(X_test), n_samples, replace=False)
    
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()
    
    for i, idx in enumerate(indices):
        axes[i].imshow(X_test[idx], cmap='gray')
        
        # Couleur selon si la prédiction est correcte
        color = 'green' if y_test[idx] == y_pred[idx] else 'red'
        axes[i].set_title(f'Vrai: {y_test[idx]}, Prédit: {y_pred[idx]}', 
                         color=color)
        axes[i].axis('off')
    
    plt.suptitle(f'Prédictions - {model_name}\n'
                f'Vert=Correct, Rouge=Incorrect', fontsize=14)
    plt.tight_layout()
    
    # Sauvegarder le graphique
    if save_plot:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name_clean = model_name.replace(' ', '_').replace(':', '').replace('/', '_')
        filename = f"predictions_{model_name_clean}_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Graphique des prédictions sauvegardé dans: {filepath}")
    
    plt.show()


# ==================== FONCTIONS DE SAUVEGARDE ====================

def save_sklearn_models(models_results, save_dir="models"):
    """
    Sauvegarde tous les modèles scikit-learn entraînés
    
    Args:
        models_results: Dictionnaire des résultats des modèles
        save_dir: Répertoire de sauvegarde
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for model_name, results in models_results.items():
        # Nom du fichier avec timestamp
        filename = f"{model_name.replace(' ', '_')}_{timestamp}.pkl"
        filepath = os.path.join(save_dir, filename)
        
        # Sauvegarder le modèle
        with open(filepath, 'wb') as f:
            pickle.dump(results['model'], f)
        
        print(f"Modèle {model_name} sauvegardé dans: {filepath}")


def save_tensorflow_model(model, save_dir="models", model_name="tensorflow_model"):
    """
    Sauvegarde le modèle TensorFlow
    
    Args:
        model: Modèle TensorFlow à sauvegarder
        save_dir: Répertoire de sauvegarde
        model_name: Nom du modèle
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Sauvegarder en format .keras (recommandé)
    keras_filename = f"{model_name}_{timestamp}.keras"
    keras_filepath = os.path.join(save_dir, keras_filename)
    model.save(keras_filepath)
    print(f"Modèle TensorFlow (.keras) sauvegardé dans: {keras_filepath}")
    
    # Sauvegarder aussi en format .h5 pour compatibilité
    h5_filename = f"{model_name}_{timestamp}.h5"
    h5_filepath = os.path.join(save_dir, h5_filename)
    model.save(h5_filepath)
    print(f"Modèle TensorFlow (.h5) sauvegardé dans: {h5_filepath}")


def save_test_data(X_test, y_test, save_dir="saved_data"):
    """
    Sauvegarde les données de test pour réutilisation
    
    Args:
        X_test: Données de test
        y_test: Étiquettes de test
        save_dir: Répertoire de sauvegarde
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Sauvegarder les données
    np.save(os.path.join(save_dir, f"X_test_{timestamp}.npy"), X_test)
    np.save(os.path.join(save_dir, f"y_test_{timestamp}.npy"), y_test)
    
    print(f"Données de test sauvegardées dans: {save_dir}")


def save_preprocessing_objects(scaler, pca, save_dir="saved_data"):
    """
    Sauvegarde les objets de préprocessing (StandardScaler, PCA)
    
    Args:
        scaler: Objet StandardScaler
        pca: Objet PCA
        save_dir: Répertoire de sauvegarde
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if scaler is not None:
        with open(os.path.join(save_dir, f"scaler_{timestamp}.pkl"), 'wb') as f:
            pickle.dump(scaler, f)
        print(f"StandardScaler sauvegardé dans: {save_dir}")
    
    if pca is not None:
        with open(os.path.join(save_dir, f"pca_{timestamp}.pkl"), 'wb') as f:
            pickle.dump(pca, f)
        print(f"PCA sauvegardé dans: {save_dir}")


def save_results_summary(sklearn_results, tf_accuracy, save_dir="saved_data"):
    """
    Sauvegarde un résumé des résultats d'entraînement
    
    Args:
        sklearn_results: Résultats des modèles scikit-learn
        tf_accuracy: Accuracy du modèle TensorFlow
        save_dir: Répertoire de sauvegarde
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(save_dir, f"results_summary_{timestamp}.txt")
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("RÉSUMÉ DES RÉSULTATS D'ENTRAÎNEMENT\n")
        f.write("="*50 + "\n\n")
        
        f.write("Performance des modèles scikit-learn:\n")
        for name, results in sklearn_results.items():
            f.write(f"  {name}: {results['accuracy']:.4f}\n")
        
        f.write(f"\nPerformance du modèle TensorFlow: {tf_accuracy:.4f}\n")
        
        # Meilleur modèle
        all_accuracies = [(name, results['accuracy']) for name, results in sklearn_results.items()]
        all_accuracies.append(('TensorFlow', tf_accuracy))
        best_model_name, best_accuracy = max(all_accuracies, key=lambda x: x[1])
        f.write(f"\nMeilleur modèle: {best_model_name} avec une accuracy de {best_accuracy:.4f}\n")
    
    print(f"Résumé des résultats sauvegardé dans: {filepath}")


# ==================== FONCTIONS DE CHARGEMENT ====================

def load_sklearn_model(filepath):
    """
    Charge un modèle scikit-learn sauvegardé
    
    Args:
        filepath: Chemin vers le fichier du modèle
    
    Returns:
        Modèle chargé
    """
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    print(f"Modèle chargé depuis: {filepath}")
    return model


def load_tensorflow_model(filepath):
    """
    Charge un modèle TensorFlow sauvegardé
    
    Args:
        filepath: Chemin vers le fichier du modèle (.keras ou .h5)
    
    Returns:
        Modèle TensorFlow chargé
    """
    model = keras.models.load_model(filepath)
    print(f"Modèle TensorFlow chargé depuis: {filepath}")
    return model


def load_test_data(save_dir="saved_data", timestamp=None):
    """
    Charge les données de test sauvegardées
    
    Args:
        save_dir: Répertoire de sauvegarde
        timestamp: Timestamp spécifique (optionnel)
    
    Returns:
        tuple: (X_test, y_test)
    """
    if timestamp is None:
        # Trouver le fichier le plus récent
        test_files = [f for f in os.listdir(save_dir) if f.startswith("X_test_")]
        if not test_files:
            raise FileNotFoundError("Aucune donnée de test trouvée")
        
        # Extraire le timestamp du fichier le plus récent
        latest_file = sorted(test_files)[-1]
        timestamp = latest_file.replace("X_test_", "").replace(".npy", "")
    
    X_test = np.load(os.path.join(save_dir, f"X_test_{timestamp}.npy"))
    y_test = np.load(os.path.join(save_dir, f"y_test_{timestamp}.npy"))
    
    print(f"Données de test chargées depuis: {save_dir}")
    return X_test, y_test


def load_preprocessing_objects(save_dir="saved_data", timestamp=None):
    """
    Charge les objets de préprocessing sauvegardés
    
    Args:
        save_dir: Répertoire de sauvegarde
        timestamp: Timestamp spécifique (optionnel)
    
    Returns:
        tuple: (scaler, pca)
    """
    if timestamp is None:
        # Trouver les fichiers les plus récents
        scaler_files = [f for f in os.listdir(save_dir) if f.startswith("scaler_")]
        pca_files = [f for f in os.listdir(save_dir) if f.startswith("pca_")]
        
        scaler_timestamp = None
        pca_timestamp = None
        
        if scaler_files:
            latest_scaler = sorted(scaler_files)[-1]
            scaler_timestamp = latest_scaler.replace("scaler_", "").replace(".pkl", "")
        
        if pca_files:
            latest_pca = sorted(pca_files)[-1]
            pca_timestamp = latest_pca.replace("pca_", "").replace(".pkl", "")
    else:
        scaler_timestamp = timestamp
        pca_timestamp = timestamp
    
    # Charger StandardScaler
    scaler = None
    if scaler_timestamp:
        scaler_path = os.path.join(save_dir, f"scaler_{scaler_timestamp}.pkl")
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            print(f"StandardScaler chargé depuis: {scaler_path}")
    
    # Charger PCA
    pca = None
    if pca_timestamp:
        pca_path = os.path.join(save_dir, f"pca_{pca_timestamp}.pkl")
        if os.path.exists(pca_path):
            with open(pca_path, 'rb') as f:
                pca = pickle.load(f)
            print(f"PCA chargé depuis: {pca_path}")
    
    return scaler, pca


def list_saved_models(save_dir="models"):
    """
    Liste tous les modèles sauvegardés
    
    Args:
        save_dir: Répertoire de sauvegarde
    
    Returns:
        list: Liste des fichiers de modèles
    """
    if not os.path.exists(save_dir):
        print(f"Le répertoire {save_dir} n'existe pas.")
        return []
    
    files = os.listdir(save_dir)
    model_files = [f for f in files if f.endswith(('.pkl', '.keras', '.h5'))]
    
    print(f"Modèles sauvegardés dans {save_dir}:")
    for file in sorted(model_files):
        print(f"  - {file}")
    
    return model_files


def list_saved_data(save_dir="saved_data"):
    """
    Liste toutes les données sauvegardées
    
    Args:
        save_dir: Répertoire de sauvegarde
    
    Returns:
        list: Liste des fichiers de données
    """
    if not os.path.exists(save_dir):
        print(f"Le répertoire {save_dir} n'existe pas.")
        return []
    
    files = os.listdir(save_dir)
    
    print(f"Données sauvegardées dans {save_dir}:")
    for file in sorted(files):
        print(f"  - {file}")
    
    return files


def list_saved_plots(plots_dir="plots"):
    """
    Liste tous les graphiques sauvegardés
    
    Args:
        plots_dir: Répertoire des graphiques
    
    Returns:
        list: Liste des fichiers de graphiques
    """
    if not os.path.exists(plots_dir):
        print(f"Le répertoire {plots_dir} n'existe pas.")
        return []
    
    files = os.listdir(plots_dir)
    plot_files = [f for f in files if f.endswith('.png')]
    
    print(f"Graphiques sauvegardés dans {plots_dir}:")
    for file in sorted(plot_files):
        print(f"  - {file}")
    
    return plot_files
