"""
Script principal pour l'entraînement de modèles de reconnaissance de chiffres manuscrits
Utilise scikit-learn et TensorFlow avec le dataset MNIST

Auteur: Assistant IA
Date: 2025
Version: 1.0

Description:
Ce script orchestre l'entraînement complet de plusieurs modèles de machine learning
pour la reconnaissance de chiffres manuscrits sur le dataset MNIST. Il inclut:
- Chargement et préprocessing des données MNIST
- Entraînement de modèles scikit-learn (Logistic Regression, Random Forest, SVM)
- Entraînement d'un réseau de neurones TensorFlow/Keras
- Visualisation des résultats et comparaison des performances
- Sauvegarde automatique des modèles, données et graphiques

Fonctionnalités:
- Sauvegarde automatique en PNG haute résolution de tous les graphiques
- Sauvegarde des modèles entraînés pour réutilisation future
- Sauvegarde des données de test et objets de préprocessing
- Génération de rapports détaillés de classification
- Visualisations interactives des résultats

Utilisation:
    python main.py

Structure des fichiers générés:
    models/           - Modèles sauvegardés (.pkl, .keras, .h5)
    saved_data/       - Données et objets de préprocessing
    plots/            - Graphiques PNG haute résolution
"""
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from data_utils import (
    load_mnist_data, 
    preprocess_data, 
    visualize_data, 
    create_sample_data,
    get_class_distribution
)
from model_utils import (
    create_sklearn_models,
    create_tensorflow_model,
    train_sklearn_models,
    train_tensorflow_model,
    plot_training_history,
    plot_confusion_matrix,
    compare_models,
    print_detailed_results,
    visualize_predictions,
    save_sklearn_models,
    save_tensorflow_model,
    save_test_data,
    save_preprocessing_objects,
    save_results_summary,
    list_saved_models,
    list_saved_data,
    list_saved_plots
)


def main():
    """
    Fonction principale qui orchestre tout le processus d'entraînement.
    
    Cette fonction exécute le pipeline complet d'entraînement de modèles de machine learning
    pour la reconnaissance de chiffres manuscrits. Elle suit les étapes suivantes:
    
    1. Chargement des données MNIST depuis TensorFlow/Keras
    2. Visualisation des échantillons de données
    3. Analyse de la distribution des classes
    4. Préprocessing des données (normalisation, aplatissement)
    5. Entraînement des modèles scikit-learn
    6. Entraînement du modèle TensorFlow
    7. Visualisation des résultats et comparaisons
    8. Sauvegarde automatique des modèles, données et graphiques
    
    Returns:
        None
    
    Side Effects:
        - Crée les dossiers models/, saved_data/, plots/ si ils n'existent pas
        - Sauvegarde les modèles entraînés dans models/
        - Sauvegarde les données et objets de préprocessing dans saved_data/
        - Sauvegarde tous les graphiques en PNG dans plots/
        - Affiche les résultats dans la console
    
    Example:
        >>> main()  # Lance l'entraînement complet
    
    Note:
        Les graphiques sont sauvegardés automatiquement en PNG haute résolution (300 DPI).
        Chaque fichier sauvegardé contient un timestamp pour éviter les conflits.
    """
    print("="*60)
    print("PROJET DE RECONNAISSANCE DE CHIFFRES MANUSCRITS")
    print("Dataset MNIST avec scikit-learn et TensorFlow")
    print("="*60)
    
    # 1. Chargement des données
    (X_train, y_train), (X_test, y_test) = load_mnist_data()
    
    # 2. Visualisation des données originales
    print("\nVisualisation des données originales...")
    visualize_data(X_train, y_train, title="Échantillons d'entraînement MNIST")
    
    # 3. Analyse de la distribution des classes
    print("\nDistribution des classes d'entraînement:")
    get_class_distribution(y_train)
    
    # 4. Préprocessing des données
    print("\nPréprocessing des données...")
    X_train_processed, X_test_processed, y_train, y_test, scaler, pca = preprocess_data(
        X_train, X_test, y_train, y_test,
        normalize=True,
        flatten=True,
        use_pca=False  # Mettre à True pour réduire la dimensionnalité
    )
    
    # 5. Création d'un échantillon plus petit pour des tests rapides (optionnel)
    use_sample = True  # Mettre à False pour utiliser toutes les données
    if use_sample:
        print("\nUtilisation d'un échantillon réduit pour des tests rapides...")
        X_train_processed, y_train = create_sample_data(X_train_processed, y_train, 5000)
        X_test_processed, y_test = create_sample_data(X_test_processed, y_test, 1000)
        print(f"Échantillon d'entraînement: {X_train_processed.shape}")
        print(f"Échantillon de test: {X_test_processed.shape}")
    
    # 6. Entraînement des modèles scikit-learn
    print("\n" + "="*50)
    print("ENTRAÎNEMENT DES MODÈLES SCIKIT-LEARN")
    print("="*50)
    
    sklearn_models = create_sklearn_models()
    sklearn_results = train_sklearn_models(
        sklearn_models, 
        X_train_processed, 
        y_train, 
        X_test_processed, 
        y_test
    )
    
    # 7. Entraînement du modèle TensorFlow
    print("\n" + "="*50)
    print("ENTRAÎNEMENT DU MODÈLE TENSORFLOW")
    print("="*50)
    
    tf_model = create_tensorflow_model(
        input_shape=X_train_processed.shape[1],
        num_classes=10
    )
    
    # Afficher l'architecture du modèle
    print("\nArchitecture du modèle TensorFlow:")
    tf_model.summary()
    
    tf_history, tf_y_pred, tf_accuracy, tf_y_pred_proba = train_tensorflow_model(
        tf_model,
        X_train_processed,
        y_train,
        X_test_processed,
        y_test,
        epochs=20,
        batch_size=32
    )
    
    # 8. Visualisation des résultats
    print("\n" + "="*50)
    print("VISUALISATION DES RÉSULTATS")
    print("="*50)
    
    # Historique d'entraînement TensorFlow
    plot_training_history(tf_history)
    
    # Comparaison des modèles
    compare_models(sklearn_results, tf_accuracy)
    
    # Matrices de confusion pour quelques modèles
    print("\nMatrices de confusion...")
    
    # Modèle le plus performant de scikit-learn
    best_sklearn_model = max(sklearn_results.keys(), 
                           key=lambda x: sklearn_results[x]['accuracy'])
    plot_confusion_matrix(y_test, sklearn_results[best_sklearn_model]['y_pred'], 
                         f"Meilleur modèle scikit-learn: {best_sklearn_model}")
    
    # Modèle TensorFlow
    plot_confusion_matrix(y_test, tf_y_pred, "TensorFlow")
    
    # 9. Résultats détaillés
    print_detailed_results(sklearn_results, y_test, (tf_y_pred, tf_accuracy))
    
    # 10. Visualisation des prédictions
    print("\nVisualisation des prédictions...")
    
    # Prédictions du meilleur modèle scikit-learn
    visualize_predictions(X_test_processed, y_test, 
                         sklearn_results[best_sklearn_model]['y_pred'],
                         f"Meilleur modèle scikit-learn: {best_sklearn_model}")
    
    # Prédictions du modèle TensorFlow
    visualize_predictions(X_test_processed, y_test, tf_y_pred, "TensorFlow")
    
    # 11. Sauvegarde des modèles et données
    print("\n" + "="*60)
    print("SAUVEGARDE DES MODÈLES ET DONNÉES")
    print("="*60)
    
    # Sauvegarder les modèles scikit-learn
    save_sklearn_models(sklearn_results)
    
    # Sauvegarder le modèle TensorFlow
    save_tensorflow_model(tf_model)
    
    # Sauvegarder les données de test
    save_test_data(X_test_processed, y_test)
    
    # Sauvegarder les objets de préprocessing
    save_preprocessing_objects(scaler, pca)
    
    # Sauvegarder le résumé des résultats
    save_results_summary(sklearn_results, tf_accuracy)
    
    # 12. Résumé final
    print("\n" + "="*60)
    print("RÉSUMÉ FINAL")
    print("="*60)
    
    print(f"\nPerformance des modèles scikit-learn:")
    for name, results in sklearn_results.items():
        print(f"  {name}: {results['accuracy']:.4f}")
    
    print(f"\nPerformance du modèle TensorFlow: {tf_accuracy:.4f}")
    
    # Meilleur modèle global
    all_accuracies = [(name, results['accuracy']) for name, results in sklearn_results.items()]
    all_accuracies.append(('TensorFlow', tf_accuracy))
    best_model_name, best_accuracy = max(all_accuracies, key=lambda x: x[1])
    
    print(f"\nMeilleur modèle: {best_model_name} avec une accuracy de {best_accuracy:.4f}")
    
    # Lister les fichiers sauvegardés
    print("\n" + "="*40)
    print("FICHIERS SAUVEGARDÉS")
    print("="*40)
    list_saved_models()
    list_saved_data()
    
    # Lister les graphiques sauvegardés
    list_saved_plots()
    
    print("\nProjet terminé avec succès!")


if __name__ == "__main__":
    main()
