"""
Utilitaires pour les modèles
Fonctions d'aide pour la création et l'évaluation des modèles
"""
import numpy as np
import pickle
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def create_logistic_regression():
    """Crée un modèle de régression logistique"""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(random_state=42, max_iter=1000)

def create_random_forest():
    """Crée un modèle de forêt aléatoire"""
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=100, random_state=42)

def create_svm():
    """Crée un modèle SVM"""
    from sklearn.svm import SVC
    return SVC(random_state=42)

def create_tensorflow_model(input_shape=784, num_classes=10):
    """Crée un modèle TensorFlow"""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(512, activation='relu', input_shape=(input_shape,)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model(model, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=128):
    """Entraîne un modèle"""
    if hasattr(model, 'fit'):
        # Modèle scikit-learn
        model.fit(X_train, y_train)
        return model
    else:
        # Modèle TensorFlow
        validation_data = (X_val, y_val) if X_val is not None else None
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            verbose=0
        )
        return model, history

def evaluate_model(model, X_test, y_test):
    """Évalue un modèle"""
    if hasattr(model, 'predict'):
        # Modèle scikit-learn
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        return accuracy, y_pred
    else:
        # Modèle TensorFlow
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        accuracy = accuracy_score(y_test, y_pred)
        return accuracy, y_pred

def save_model(model, filepath):
    """Sauvegarde un modèle"""
    if filepath.endswith('.pkl'):
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
    elif filepath.endswith('.keras') or filepath.endswith('.h5'):
        model.save(filepath)
    else:
        raise ValueError("Format de fichier non supporte")

def load_model(filepath):
    """Charge un modèle"""
    if filepath.endswith('.pkl'):
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    elif filepath.endswith('.keras') or filepath.endswith('.h5'):
        return tf.keras.models.load_model(filepath)
    else:
        raise ValueError("Format de fichier non supporte")

def create_confusion_matrix(y_true, y_pred, model_name, save_path=None):
    """Crée une matrice de confusion"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.title(f'Matrice de Confusion - {model_name}', fontsize=16, fontweight='bold')
    plt.xlabel('Prediction')
    plt.ylabel('Vraie Valeur')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Matrice de confusion sauvegardee: {save_path}")
    
    plt.close()
    return cm

def create_classification_report(y_true, y_pred, model_name, save_path=None):
    """Crée un rapport de classification"""
    report = classification_report(y_true, y_pred, output_dict=True)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(f"Rapport de Classification - {model_name}\n")
            f.write("="*50 + "\n\n")
            f.write(classification_report(y_true, y_pred))
            f.write(f"\nAccuracy globale: {report['accuracy']:.3f}\n")
        print(f"Rapport de classification sauvegarde: {save_path}")
    
    return report

def plot_training_history(history, save_path=None):
    """Affiche l'historique d'entraînement"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    if 'val_accuracy' in history.history:
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss
    ax2.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Historique d'entrainement sauvegarde: {save_path}")
    
    plt.close()

def compare_models(results, save_path=None):
    """Compare les performances de plusieurs modèles"""
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    plt.figure(figsize=(12, 8))
    bars = plt.bar(model_names, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    plt.title('Comparaison des Performances des Modeles', fontsize=16, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Ajouter les valeurs sur les barres
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparaison des modeles sauvegardee: {save_path}")
    
    plt.close()

def get_model_summary(model):
    """Obtient un résumé du modèle"""
    if hasattr(model, 'get_params'):
        # Modèle scikit-learn
        return model.get_params()
    else:
        # Modèle TensorFlow
        return model.summary()

def predict_with_confidence(model, X):
    """Prédit avec les scores de confiance"""
    if hasattr(model, 'predict_proba'):
        # Modèle scikit-learn avec predict_proba
        probabilities = model.predict_proba(X)
        predictions = np.argmax(probabilities, axis=1)
        confidences = np.max(probabilities, axis=1)
        return predictions, confidences
    else:
        # Modèle TensorFlow
        probabilities = model.predict(X, verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        confidences = np.max(probabilities, axis=1)
        return predictions, confidences
