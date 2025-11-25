"""
Utilitaires pour les modèles.
Ce module fournit les fonctions de visualisation et le registre central
des gestionnaires spécifiques à chaque modèle.
"""
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from model_handlers import MODEL_HANDLERS, get_model_handler


def list_available_models():
    """Retourne la liste des modèles supportés."""
    return list(MODEL_HANDLERS.keys())


def create_model(model_name: str, **overrides):
    """Crée un modèle via son gestionnaire dédié."""
    handler = get_model_handler(model_name)
    return handler.create_model(**overrides)


def train_model(model_name: str, model, *args, **kwargs):
    """Délègue l'entraînement au gestionnaire du modèle."""
    handler = get_model_handler(model_name)
    return handler.train_model(model, *args, **kwargs)


def evaluate_model(model_name: str, model, *args, **kwargs):
    """Délègue l'évaluation au gestionnaire du modèle."""
    handler = get_model_handler(model_name)
    return handler.evaluate_model(model, *args, **kwargs)


def save_model(model_name: str, model, *args, **kwargs):
    """Sauvegarde un modèle via son gestionnaire."""
    handler = get_model_handler(model_name)
    return handler.save_model(model, *args, **kwargs)


def load_model(model_name: str, *args, **kwargs):
    """Charge un modèle via son gestionnaire."""
    handler = get_model_handler(model_name)
    return handler.load_model(*args, **kwargs)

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
