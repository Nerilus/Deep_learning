"""
Script de chargement et test des modèles sauvegardés
Teste tous les modèles optimisés sur des données de test
"""
import os
import numpy as np
import pickle
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from datetime import datetime

from config_paths import MODELS_DIR, DATASET_DIR, PLOTS_DIR, ensure_directories

def load_models():
    """Charge tous les modèles sauvegardés"""
    print("="*60)
    print("CHARGEMENT DES MODELES")
    print("="*60)
    
    models = {}
    
    # 1. Logistic Regression
    lr_path = os.path.join(MODELS_DIR, "logistic_regression_optimized.pkl")
    if os.path.exists(lr_path):
        with open(lr_path, 'rb') as f:
            models['logistic_regression'] = pickle.load(f)
        print("[OK] Logistic Regression charge")
    else:
        print("[MANQUANT] Logistic Regression")
    
    # 2. Random Forest
    rf_path = os.path.join(MODELS_DIR, "random_forest_optimized.pkl")
    if os.path.exists(rf_path):
        with open(rf_path, 'rb') as f:
            models['random_forest'] = pickle.load(f)
        print("[OK] Random Forest charge")
    else:
        print("[MANQUANT] Random Forest")
    
    # 3. SVM
    svm_path = os.path.join(MODELS_DIR, "svm_optimized.pkl")
    if os.path.exists(svm_path):
        with open(svm_path, 'rb') as f:
            models['svm'] = pickle.load(f)
        print("[OK] SVM charge")
    else:
        print("[MANQUANT] SVM")
    
    # 4. TensorFlow
    tf_path = os.path.join(MODELS_DIR, "tensorflow_retrained_20251127_112255.keras")
    if os.path.exists(tf_path):
        models['tensorflow'] = tf.keras.models.load_model(tf_path)
        print("[OK] TensorFlow charge")
    else:
        print("[MANQUANT] TensorFlow")
    
    # 5. Scaler
    scaler_path = os.path.join(MODELS_DIR, "scaler_optimized.pkl")
    if os.path.exists(scaler_path):
        with open(scaler_path, 'rb') as f:
            models['scaler'] = pickle.load(f)
        print("[OK] Scaler charge")
    else:
        print("[MANQUANT] Scaler")
    
    return models

def load_test_data():
    """Charge les données de test"""
    print("\n" + "="*60)
    print("CHARGEMENT DES DONNEES DE TEST")
    print("="*60)
    
    X_path = os.path.join(DATASET_DIR, "X_specific.npy")
    y_path = os.path.join(DATASET_DIR, "y_specific.npy")
    
    if os.path.exists(X_path) and os.path.exists(y_path):
        X = np.load(X_path)
        y = np.load(y_path)
        print(f"[OK] Donnees chargees: {X.shape}, {y.shape}")
        return X, y
    else:
        print("[MANQUANT] Donnees de test, generation de donnees aleatoires...")
        # Générer des données aléatoires pour le test
        np.random.seed(42)
        X = np.random.rand(1000, 784)
        y = np.random.randint(0, 10, 1000)
        return X, y

def test_models(models, X, y):
    """Teste tous les modèles sur les données de test"""
    print("\n" + "="*60)
    print("TEST DES MODELES")
    print("="*60)
    
    if 'scaler' not in models:
        print("[ERREUR] Scaler non trouve")
        return {}
    
    # Normaliser les données
    X_scaled = models['scaler'].transform(X)
    
    results = {}
    
    # Tester chaque modèle
    for name, model in models.items():
        if name == 'scaler':
            continue
            
        print(f"\nTest de {name}...")
        
        try:
            if name == 'tensorflow':
                # TensorFlow
                y_pred_proba = model.predict(X_scaled, verbose=0)
                y_pred = np.argmax(y_pred_proba, axis=1)
            else:
                # Scikit-learn
                y_pred = model.predict(X_scaled)
            
            # Calculer l'accuracy
            accuracy = accuracy_score(y, y_pred)
            
            results[name] = {
                'accuracy': accuracy,
                'predictions': y_pred
            }
            
            print(f"  [OK] Accuracy: {accuracy:.3f}")
            
        except Exception as e:
            print(f"  [ERREUR] {e}")
            results[name] = {
                'accuracy': 0.0,
                'predictions': np.zeros(len(y))
            }
    
    return results

def create_test_visualizations(results, X, y):
    """Crée des visualisations des résultats de test"""
    print("\n" + "="*60)
    print("CREATION DES VISUALISATIONS DE TEST")
    print("="*60)
    
    # Créer le dossier plots
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # 1. Comparaison des performances
    plt.figure(figsize=(12, 8))
    
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    bars = plt.bar(model_names, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    plt.title('Performances des Modeles sur Donnees de Test', fontsize=16, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Ajouter les valeurs sur les barres
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Sauvegarder
    test_comparison_path = os.path.join(PLOTS_DIR, "test_performance_comparison.png")
    plt.savefig(test_comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Comparaison de test sauvegardee: {test_comparison_path}")
    
    # 2. Rapport de classification pour le meilleur modèle
    best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_accuracy = results[best_model]['accuracy']
    
    print(f"\nMeilleur modele: {best_model} (accuracy: {best_accuracy:.3f})")
    
    # Générer le rapport de classification
    y_pred = results[best_model]['predictions']
    report = classification_report(y, y_pred, output_dict=True)
    
    # Sauvegarder le rapport
    report_path = os.path.join(PLOTS_DIR, "classification_report.txt")
    with open(report_path, 'w') as f:
        f.write(f"Rapport de Classification - {best_model}\n")
        f.write("="*50 + "\n\n")
        f.write(classification_report(y, y_pred))
        f.write(f"\nAccuracy globale: {best_accuracy:.3f}\n")
    
    print(f"Rapport de classification sauvegarde: {report_path}")

def load_and_test_models():
    """Fonction principale de chargement et test"""
    print("="*80)
    print("CHARGEMENT ET TEST DES MODELES")
    print("="*80)
    
    # Créer les dossiers nécessaires
    ensure_directories()
    
    # 1. Charger les modèles
    models = load_models()
    
    if not models:
        print("[ERREUR] Aucun modele trouve")
        return
    
    # 2. Charger les données de test
    X, y = load_test_data()
    
    # 3. Tester les modèles
    results = test_models(models, X, y)
    
    if not results:
        print("[ERREUR] Aucun resultat de test")
        return
    
    # 4. Créer les visualisations
    create_test_visualizations(results, X, y)
    
    # 5. Résumé final
    print("\n" + "="*80)
    print("RESUME FINAL")
    print("="*80)
    
    print("Resultats des tests:")
    for name, result in results.items():
        print(f"  {name}: {result['accuracy']:.3f}")
    
    best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_accuracy = results[best_model]['accuracy']
    
    print(f"\nMeilleur modele: {best_model} (accuracy: {best_accuracy:.3f})")
    print(f"Visualisations sauvegardees dans: {PLOTS_DIR}/")
    
    print("\nTest des modeles termine avec succes !")

if __name__ == "__main__":
    # Test automatique de tous les modèles
    print("Script de chargement des modeles sauvegardes")
    print("Test automatique de tous les modeles...")
    
    load_and_test_models()
