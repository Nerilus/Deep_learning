"""
Script utilitaire pour charger et utiliser les modèles sauvegardés
"""
import numpy as np
import matplotlib.pyplot as plt
from model_utils import (
    load_sklearn_model,
    load_tensorflow_model,
    load_test_data,
    load_preprocessing_objects,
    list_saved_models,
    list_saved_data,
    visualize_predictions,
    plot_confusion_matrix
)
from data_utils import visualize_data
import os


def load_and_test_models():
    """
    Charge les modèles sauvegardés et teste leurs performances
    """
    print("="*60)
    print("CHARGEMENT ET TEST DES MODÈLES SAUVEGARDÉS")
    print("="*60)
    
    # Lister les fichiers disponibles
    print("\nModèles disponibles:")
    model_files = list_saved_models()
    
    print("\nDonnées disponibles:")
    data_files = list_saved_data()
    
    if not model_files or not data_files:
        print("Aucun modèle ou donnée sauvegardée trouvée. Exécutez d'abord main.py")
        return
    
    try:
        # Charger les données de test
        print("\nChargement des données de test...")
        X_test, y_test = load_test_data()
        
        # Charger les objets de préprocessing
        print("\nChargement des objets de préprocessing...")
        scaler, pca = load_preprocessing_objects()
        
        # Tester les modèles scikit-learn
        sklearn_models = {}
        for model_file in model_files:
            if model_file.endswith('.pkl'):
                model_name = model_file.split('_')[0].replace('_', ' ')
                if model_name not in ['scaler', 'pca']:
                    print(f"\nTest du modèle {model_name}...")
                    model_path = os.path.join("models", model_file)
                    model = load_sklearn_model(model_path)
                    
                    # Faire des prédictions
                    y_pred = model.predict(X_test)
                    accuracy = np.mean(y_pred == y_test)
                    
                    sklearn_models[model_name] = {
                        'model': model,
                        'y_pred': y_pred,
                        'accuracy': accuracy
                    }
                    
                    print(f"Accuracy de {model_name}: {accuracy:.4f}")
        
        # Tester le modèle TensorFlow
        tf_models = [f for f in model_files if f.endswith(('.keras', '.h5'))]
        if tf_models:
            tf_model_path = os.path.join("models", tf_models[0])  # Prendre le premier modèle TF
            print(f"\nTest du modèle TensorFlow depuis: {tf_model_path}")
            tf_model = load_tensorflow_model(tf_model_path)
            
            # Faire des prédictions
            y_pred_proba = tf_model.predict(X_test, verbose=0)
            tf_y_pred = np.argmax(y_pred_proba, axis=1)
            tf_accuracy = np.mean(tf_y_pred == y_test)
            
            print(f"Accuracy TensorFlow: {tf_accuracy:.4f}")
        else:
            tf_y_pred = None
            tf_accuracy = None
        
        # Visualiser les résultats
        print("\nVisualisation des résultats...")
        
        # Visualiser quelques échantillons des données de test
        visualize_data(X_test, y_test, title="Échantillons des données de test chargées")
        
        # Visualiser les prédictions du meilleur modèle
        if sklearn_models:
            best_model_name = max(sklearn_models.keys(), 
                                key=lambda x: sklearn_models[x]['accuracy'])
            print(f"\nVisualisation des prédictions du meilleur modèle: {best_model_name}")
            visualize_predictions(X_test, y_test, 
                                sklearn_models[best_model_name]['y_pred'],
                                best_model_name)
            
            # Matrice de confusion du meilleur modèle
            plot_confusion_matrix(y_test, sklearn_models[best_model_name]['y_pred'], 
                                f"Meilleur modèle chargé: {best_model_name}")
        
        # Résumé des performances
        print("\n" + "="*50)
        print("RÉSUMÉ DES PERFORMANCES DES MODÈLES CHARGÉS")
        print("="*50)
        
        for name, results in sklearn_models.items():
            print(f"{name}: {results['accuracy']:.4f}")
        
        if tf_accuracy is not None:
            print(f"TensorFlow: {tf_accuracy:.4f}")
        
    except Exception as e:
        print(f"Erreur lors du chargement: {e}")


def predict_single_image(model_path, image_path=None):
    """
    Prédit la classe d'une image unique
    
    Args:
        model_path: Chemin vers le modèle à utiliser
        image_path: Chemin vers l'image (optionnel, utilise une image aléatoire sinon)
    """
    print(f"\nPrédiction avec le modèle: {model_path}")
    
    try:
        # Charger le modèle
        if model_path.endswith('.pkl'):
            model = load_sklearn_model(model_path)
        else:
            model = load_tensorflow_model(model_path)
        
        # Charger les données de test pour avoir une image d'exemple
        X_test, y_test = load_test_data()
        
        if image_path is None:
            # Utiliser une image aléatoire des données de test
            idx = np.random.randint(0, len(X_test))
            image = X_test[idx].reshape(1, -1)
            true_label = y_test[idx]
        else:
            # Ici vous pourriez ajouter la logique pour charger une image personnalisée
            print("Chargement d'images personnalisées non implémenté pour le moment")
            return
        
        # Faire la prédiction
        if hasattr(model, 'predict_proba'):
            # Modèle scikit-learn
            prediction = model.predict(image)
            probabilities = model.predict_proba(image)
            pred_class = prediction[0]
            confidence = probabilities[0][pred_class]
        else:
            # Modèle TensorFlow
            probabilities = model.predict(image, verbose=0)
            pred_class = np.argmax(probabilities[0])
            confidence = probabilities[0][pred_class]
        
        print(f"\nPrédiction: {pred_class}")
        print(f"Confiance: {confidence:.4f}")
        
        if image_path is None:
            print(f"Vraie étiquette: {true_label}")
            print(f"Prédiction correcte: {'Oui' if pred_class == true_label else 'Non'}")
        
        # Afficher l'image
        if len(image.shape) == 2:
            image_display = image.reshape(28, 28)
        else:
            image_display = image[0].reshape(28, 28)
        
        plt.figure(figsize=(6, 6))
        plt.imshow(image_display, cmap='gray')
        plt.title(f'Prédiction: {pred_class} (Confiance: {confidence:.3f})')
        plt.axis('off')
        plt.show()
        
    except Exception as e:
        print(f"Erreur lors de la prédiction: {e}")


if __name__ == "__main__":
    # Menu interactif simple
    print("Script de chargement des modèles sauvegardés")
    print("1. Tester tous les modèles chargés")
    print("2. Faire une prédiction avec un modèle spécifique")
    
    choice = input("\nChoisissez une option (1 ou 2): ").strip()
    
    if choice == "1":
        load_and_test_models()
    elif choice == "2":
        model_files = list_saved_models()
        if model_files:
            print("\nModèles disponibles:")
            for i, file in enumerate(model_files):
                print(f"{i+1}. {file}")
            
            try:
                model_idx = int(input("Choisissez un modèle (numéro): ")) - 1
                if 0 <= model_idx < len(model_files):
                    model_path = os.path.join("models", model_files[model_idx])
                    predict_single_image(model_path)
                else:
                    print("Numéro invalide")
            except ValueError:
                print("Veuillez entrer un numéro valide")
        else:
            print("Aucun modèle disponible")
    else:
        print("Option invalide")
