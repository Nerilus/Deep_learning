"""
Utilitaires pour les modèles.
Ce module fournit les fonctions de visualisation et le registre central
des gestionnaires spécifiques à chaque modèle.

Ce module sert d'interface unifiée pour travailler avec tous les modèles.
Il délègue les opérations aux handlers spécialisés tout en fournissant
des fonctions utilitaires communes (visualisation, prédiction avec confiance).
"""
# numpy : pour manipulation arrays
import numpy as np
# classification_report : rapport détaillé de classification (precision, recall, f1)
# confusion_matrix : matrice de confusion (tableau croisé prédictions vs vraies valeurs)
from sklearn.metrics import classification_report, confusion_matrix
# matplotlib : visualisation
import matplotlib.pyplot as plt
# seaborn : bibliothèque de visualisation statistique (améliore matplotlib)
# Utilisé pour : heatmaps plus jolies, meilleurs graphiques
import seaborn as sns

# Importe le registre des handlers et la fonction get_model_handler
# Depuis model_handlers/__init__.py
from model_handlers import MODEL_HANDLERS, get_model_handler


def list_available_models():
    """
    Retourne la liste des modèles supportés.
    
    Returns:
        list : Liste des noms de modèles disponibles
            Exemple : ['logistic_regression', 'random_forest', 'svm', 'tensorflow']
    
    Pourquoi cette fonction ?
    - Permet de découvrir dynamiquement les modèles disponibles
    - Utile pour itérer sur tous les modèles
    """
    # list() : convertit les clés du dictionnaire en liste
    # MODEL_HANDLERS.keys() : itérateur des noms de modèles
    return list(MODEL_HANDLERS.keys())


def create_model(model_name: str, **overrides):
    """
    Crée un modèle via son gestionnaire dédié.
    
    Cette fonction délègue la création au handler approprié.
    Interface unifiée pour créer n'importe quel modèle.
    
    Args:
        model_name : Nom du modèle ('logistic_regression', 'tensorflow', etc.)
        **overrides : Hyperparamètres personnalisés
    
    Returns:
        Modèle non entraîné (type dépend du modèle)
    
    Pourquoi cette fonction ?
    - Interface unifiée : même syntaxe pour tous les modèles
    - Alternative : Appeler directement handler.create_model(), mais moins uniforme
    """
    # get_model_handler() : récupère le handler du modèle
    # Lève ValueError si modèle non supporté
    handler = get_model_handler(model_name)
    # Délègue la création au handler
    # handler.create_model() : fonction du handler spécifique
    return handler.create_model(**overrides)


def train_model(model_name: str, model, *args, **kwargs):
    """
    Délègue l'entraînement au gestionnaire du modèle.
    
    Args:
        model_name : Nom du modèle
        model : Modèle à entraîner
        *args, **kwargs : Arguments passés au handler.train_model()
            Exemple : X_train, y_train pour scikit-learn
            Exemple : X_train, y_train, epochs=50 pour TensorFlow
    
    Returns:
        Modèle entraîné
    
    Pourquoi *args et **kwargs ?
    - Différents modèles ont des signatures différentes
    - TensorFlow : train_model(model, X, y, epochs=50, batch_size=128)
    - scikit-learn : train_model(model, X, y)
    - *args, **kwargs permet de passer n'importe quels arguments
    """
    # Récupère le handler
    handler = get_model_handler(model_name)
    # Délègue l'entraînement
    # *args, **kwargs : décompresse les arguments pour les passer au handler
    return handler.train_model(model, *args, **kwargs)


def evaluate_model(model_name: str, model, *args, **kwargs):
    """
    Délègue l'évaluation au gestionnaire du modèle.
    
    Args:
        model_name : Nom du modèle
        model : Modèle entraîné
        *args, **kwargs : Arguments (généralement X_test, y_test)
    
    Returns:
        Tuple : (accuracy, prédictions) généralement
    """
    handler = get_model_handler(model_name)
    return handler.evaluate_model(model, *args, **kwargs)


def save_model(model_name: str, model, *args, **kwargs):
    """
    Sauvegarde un modèle via son gestionnaire.
    
    Args:
        model_name : Nom du modèle
        model : Modèle à sauvegarder
        *args, **kwargs : Arguments (généralement filepath)
    """
    handler = get_model_handler(model_name)
    return handler.save_model(model, *args, **kwargs)


def load_model(model_name: str, *args, **kwargs):
    """
    Charge un modèle via son gestionnaire.
    
    Args:
        model_name : Nom du modèle
        *args, **kwargs : Arguments (généralement filepath)
    
    Returns:
        Modèle chargé
    """
    handler = get_model_handler(model_name)
    return handler.load_model(*args, **kwargs)

def create_confusion_matrix(y_true, y_pred, model_name, save_path=None):
    """
    Crée une matrice de confusion
    
    Matrice de confusion : tableau croisé montrant :
    - Lignes : vraies valeurs
    - Colonnes : prédictions
    - Valeurs : nombre d'échantillons
    
    Utile pour voir quelles classes sont confondues (ex: 3 confondu avec 8).
    
    Args:
        y_true : Vraies valeurs (labels réels)
        y_pred : Prédictions du modèle
        model_name : Nom du modèle (pour le titre)
        save_path : Chemin pour sauvegarder l'image (optionnel)
    
    Returns:
        np.ndarray : Matrice de confusion (10x10 pour 10 classes)
    
    Pourquoi cette fonction ?
    - Visualisation claire des erreurs
    - Permet d'identifier les confusions fréquentes
    """
    # confusion_matrix() : calcule la matrice de confusion
    # y_true : vraies valeurs
    # y_pred : prédictions
    # Retourne : array 2D (n_classes, n_classes)
    cm = confusion_matrix(y_true, y_pred)
    
    # Crée une nouvelle figure
    # figsize=(10, 8) : taille en pouces
    plt.figure(figsize=(10, 8))
    # sns.heatmap() : crée une heatmap (carte de chaleur)
    # cm : données (matrice de confusion)
    # annot=True : affiche les valeurs dans chaque cellule
    # fmt='d' : format décimal (entiers)
    # cmap='Blues' : colormap bleu (plus foncé = valeur plus élevée)
    # xticklabels=range(10) : labels axe x (chiffres 0-9)
    # yticklabels=range(10) : labels axe y (chiffres 0-9)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    # Titre avec nom du modèle
    plt.title(f'Matrice de Confusion - {model_name}', fontsize=16, fontweight='bold')
    plt.xlabel('Prediction')
    plt.ylabel('Vraie Valeur')
    
    # Sauvegarder si chemin fourni
    if save_path:
        # .savefig() : sauvegarde la figure
        # dpi=300 : résolution (300 DPI = bonne qualité pour impression)
        # bbox_inches='tight' : ajuste les bordures pour éviter coupure
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Matrice de confusion sauvegardee: {save_path}")
    
    # .close() : ferme la figure (libère la mémoire)
    plt.close()
    return cm

def create_classification_report(y_true, y_pred, model_name, save_path=None):
    """
    Crée un rapport de classification
    
    Rapport de classification : métriques détaillées par classe :
    - Precision : proportion de prédictions correctes parmi les prédictions positives
    - Recall : proportion de vrais positifs détectés
    - F1-score : moyenne harmonique de precision et recall
    - Support : nombre d'échantillons par classe
    
    Args:
        y_true : Vraies valeurs
        y_pred : Prédictions
        model_name : Nom du modèle
        save_path : Chemin pour sauvegarder (optionnel)
    
    Returns:
        dict : Dictionnaire avec toutes les métriques
    
    Pourquoi cette fonction ?
    - Métriques détaillées par classe
    - Permet d'identifier les classes problématiques
    """
    # classification_report() : calcule le rapport
    # output_dict=True : retourne un dictionnaire (au lieu de string)
    # Pourquoi dict ? Plus facile à parser et utiliser programmatiquement
    report = classification_report(y_true, y_pred, output_dict=True)
    
    # Sauvegarder si chemin fourni
    if save_path:
        # "w" : mode écriture texte
        with open(save_path, 'w') as f:
            # Écrit l'en-tête
            f.write(f"Rapport de Classification - {model_name}\n")
            # Séparateur visuel
            f.write("="*50 + "\n\n")
            # classification_report() sans output_dict : retourne string formaté
            f.write(classification_report(y_true, y_pred))
            # Ajoute l'accuracy globale
            # report['accuracy'] : accuracy globale (dans le dict)
            # .3f : format avec 3 décimales
            f.write(f"\nAccuracy globale: {report['accuracy']:.3f}\n")
        print(f"Rapport de classification sauvegarde: {save_path}")
    
    return report

def plot_training_history(history, save_path=None):
    """
    Affiche l'historique d'entraînement
    
    Affiche deux graphiques côte à côte :
    - Accuracy : évolution de l'accuracy sur train et validation
    - Loss : évolution de la perte sur train et validation
    
    Utile pour détecter :
    - Surapprentissage (overfitting) : train accuracy >> val accuracy
    - Sous-apprentissage (underfitting) : les deux stagnent
    - Convergence : les courbes se stabilisent
    
    Args:
        history : Objet History de Keras (retourné par model.fit())
        save_path : Chemin pour sauvegarder (optionnel)
    
    Returns:
        None (affiche directement)
    
    Pourquoi cette fonction ?
    - Visualisation essentielle pour comprendre l'entraînement
    - Détecte les problèmes d'entraînement
    """
    # .subplots() : crée une grille de sous-graphiques
    # 1, 2 : 1 ligne, 2 colonnes (côte à côte)
    # figsize=(15, 5) : taille de la figure
    # Retourne : (figure, tuple d'axes)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy
    # .plot() : trace une courbe
    # history.history['accuracy'] : liste des accuracies par époque
    # label : étiquette pour la légende
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    # Vérifie si validation accuracy existe (si validation_data fourni)
    if 'val_accuracy' in history.history:
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    # Titre et labels
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    # .legend() : affiche la légende
    ax1.legend()
    # .grid() : ajoute une grille
    ax1.grid(True, alpha=0.3)
    
    # Loss (même principe que Accuracy)
    ax2.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # .tight_layout() : ajuste l'espacement
    plt.tight_layout()
    
    # Sauvegarder si chemin fourni
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Historique d'entrainement sauvegarde: {save_path}")
    
    # Fermer la figure
    plt.close()

def compare_models(results, save_path=None):
    """
    Compare les performances de plusieurs modèles
    
    Affiche un graphique en barres comparant l'accuracy de tous les modèles.
    
    Args:
        results : Dictionnaire {nom_modele: {'accuracy': valeur, ...}}
        save_path : Chemin pour sauvegarder (optionnel)
    
    Returns:
        None (affiche directement)
    
    Pourquoi cette fonction ?
    - Visualisation claire pour choisir le meilleur modèle
    - Utile pour présentation et documentation
    """
    # Extrait les noms des modèles (clés du dictionnaire)
    model_names = list(results.keys())
    # Extrait les accuracies (comprehension list)
    # results[name]['accuracy'] : accuracy du modèle 'name'
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    # Crée une nouvelle figure
    plt.figure(figsize=(12, 8))
    # .bar() : graphique en barres
    # model_names : positions des barres (noms des modèles)
    # accuracies : hauteurs des barres (accuracies)
    # color=[...] : liste de couleurs (une par barre)
    # Couleurs : rouge, turquoise, bleu, vert (pour différencier visuellement)
    bars = plt.bar(model_names, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    # Titre
    plt.title('Comparaison des Performances des Modeles', fontsize=16, fontweight='bold')
    plt.ylabel('Accuracy')
    # .xticks(rotation=45) : fait pivoter les labels de 45° (évite chevauchement)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Ajouter les valeurs sur les barres
    for bar, acc in zip(bars, accuracies):
        # .text() : ajoute le texte (valeur de l'accuracy)
        # bar.get_x() + bar.get_width()/2 : centre de la barre (x)
        # bar.get_height() + 0.01 : au-dessus de la barre (y)
        # f'{acc:.3f}' : format avec 3 décimales
        # ha='center' : alignement horizontal centré
        # va='bottom' : alignement vertical en bas
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Sauvegarder si chemin fourni
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparaison des modeles sauvegardee: {save_path}")
    
    plt.close()

def get_model_summary(model):
    """
    Obtient un résumé du modèle
    
    Retourne les paramètres du modèle selon son type :
    - scikit-learn : dictionnaire des paramètres
    - TensorFlow : résumé textuel de l'architecture
    
    Args:
        model : Modèle (scikit-learn ou TensorFlow)
    
    Returns:
        dict ou string : Résumé du modèle
    
    Pourquoi cette fonction ?
    - Permet d'inspecter les paramètres du modèle
    - Utile pour debug et documentation
    """
    # hasattr() : vérifie si l'objet a l'attribut/méthode
    # 'get_params' : méthode standard scikit-learn
    if hasattr(model, 'get_params'):
        # Modèle scikit-learn
        # .get_params() : retourne dictionnaire de tous les paramètres
        return model.get_params()
    else:
        # Modèle TensorFlow
        # .summary() : affiche résumé textuel de l'architecture
        # Note : summary() affiche directement, ne retourne rien
        # Mais on retourne quand même pour cohérence
        return model.summary()

def predict_with_confidence(model, X):
    """
    Prédit avec les scores de confiance
    
    Cette fonction unifie l'interface pour obtenir prédictions + confiance
    pour tous les types de modèles (scikit-learn et TensorFlow).
    
    Args:
        model : Modèle entraîné (scikit-learn ou TensorFlow)
        X : Features à prédire (shape: (n_samples, n_features))
    
    Returns:
        Tuple : (predictions, confidences)
            predictions : array des classes prédites (0-9)
            confidences : array des scores de confiance (0-1)
    
    Pourquoi cette fonction ?
    - Interface unifiée pour tous les modèles
    - Gère automatiquement les différences scikit-learn vs TensorFlow
    - Alternative : Gérer chaque type séparément, mais moins maintenable
    """
    # Vérifie si le modèle a predict_proba (méthode scikit-learn)
    if hasattr(model, 'predict_proba'):
        # Modèle scikit-learn avec predict_proba
        # .predict_proba() : retourne probabilités pour chaque classe
        # Shape : (n_samples, n_classes) - ex: (100, 10)
        # Chaque ligne = probabilités pour un échantillon (somme = 1)
        probabilities = model.predict_proba(X)
        # np.argmax() : trouve l'indice de la probabilité maximale (classe prédite)
        # axis=1 : argmax sur chaque ligne (chaque échantillon)
        # Exemple : [0.1, 0.8, 0.1, ...] → argmax = 1 (classe 1)
        predictions = np.argmax(probabilities, axis=1)
        # np.max() : trouve la probabilité maximale (score de confiance)
        # axis=1 : max sur chaque ligne
        # Exemple : [0.1, 0.8, 0.1, ...] → max = 0.8 (confiance 80%)
        confidences = np.max(probabilities, axis=1)
        return predictions, confidences
    else:
        # Modèle TensorFlow (ou autre sans predict_proba)
        # .predict() : fait les prédictions
        # Retourne probabilités (shape: (n_samples, n_classes))
        # verbose=0 : pas d'affichage
        probabilities = model.predict(X, verbose=0)
        # Même logique que scikit-learn
        predictions = np.argmax(probabilities, axis=1)
        confidences = np.max(probabilities, axis=1)
        return predictions, confidences
