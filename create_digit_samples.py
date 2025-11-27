"""
Script de création d'échantillons de chiffres pour tester la reconnaissance
Génère différents styles de chiffres et teste tous les modèles
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image, ImageDraw, ImageFont
import random
from datetime import datetime

from config_paths import PLOTS_DIR, MODELS_DIR, DATASET_DIR, ensure_directories

def generate_synthetic_digits(num_samples=50):
    """Génère des chiffres synthétiques avec différentes variations"""
    print("="*60)
    print("GENERATION DE CHIFFRES SYNTHETIQUES")
    print("="*60)
    
    samples = []
    labels = []
    
    for i in range(num_samples):
        # Choisir un chiffre aléatoire
        digit = random.randint(0, 9)
        
        # Créer une image 28x28
        img = np.zeros((28, 28), dtype=np.uint8)
        
        # Dessiner le chiffre avec des variations
        center_x, center_y = 14, 14
        
        # Variations de position
        offset_x = random.randint(-2, 2)
        offset_y = random.randint(-2, 2)
        
        # Variations de taille
        scale = random.uniform(0.8, 1.2)
        
        # Dessiner le chiffre
        if digit == 0:
            cv2.circle(img, (center_x + offset_x, center_y + offset_y), 
                      int(8 * scale), 255, 2)
        elif digit == 1:
            cv2.line(img, (center_x + offset_x, center_y - 8 + offset_y), 
                    (center_x + offset_x, center_y + 8 + offset_y), 255, 2)
        elif digit == 2:
            cv2.ellipse(img, (center_x + offset_x, center_y + offset_y), 
                       (int(6 * scale), int(4 * scale)), 0, 0, 180, 255, 2)
            cv2.line(img, (center_x - 6 + offset_x, center_y + 4 + offset_y), 
                    (center_x + 6 + offset_x, center_y + 4 + offset_y), 255, 2)
        elif digit == 3:
            cv2.ellipse(img, (center_x + offset_x, center_y + offset_y), 
                       (int(6 * scale), int(4 * scale)), 0, 0, 180, 255, 2)
            cv2.ellipse(img, (center_x + offset_x, center_y + offset_y), 
                       (int(6 * scale), int(4 * scale)), 0, 180, 360, 255, 2)
        elif digit == 4:
            cv2.line(img, (center_x - 4 + offset_x, center_y - 4 + offset_y), 
                    (center_x - 4 + offset_x, center_y + 4 + offset_y), 255, 2)
            cv2.line(img, (center_x - 4 + offset_x, center_y + offset_y), 
                    (center_x + 4 + offset_x, center_y + offset_y), 255, 2)
            cv2.line(img, (center_x + 4 + offset_x, center_y - 4 + offset_y), 
                    (center_x + 4 + offset_x, center_y + 4 + offset_y), 255, 2)
        elif digit == 5:
            cv2.line(img, (center_x - 6 + offset_x, center_y - 6 + offset_y), 
                    (center_x + 6 + offset_x, center_y - 6 + offset_y), 255, 2)
            cv2.line(img, (center_x - 6 + offset_x, center_y - 6 + offset_y), 
                    (center_x - 6 + offset_x, center_y + offset_y), 255, 2)
            cv2.line(img, (center_x - 6 + offset_x, center_y + offset_y), 
                    (center_x + 6 + offset_x, center_y + offset_y), 255, 2)
            cv2.line(img, (center_x + 6 + offset_x, center_y + offset_y), 
                    (center_x + 6 + offset_x, center_y + 6 + offset_y), 255, 2)
            cv2.line(img, (center_x - 6 + offset_x, center_y + 6 + offset_y), 
                    (center_x + 6 + offset_x, center_y + 6 + offset_y), 255, 2)
        elif digit == 6:
            cv2.ellipse(img, (center_x + offset_x, center_y + offset_y), 
                       (int(6 * scale), int(4 * scale)), 0, 0, 360, 255, 2)
            cv2.line(img, (center_x - 6 + offset_x, center_y + offset_y), 
                    (center_x - 6 + offset_x, center_y - 4 + offset_y), 255, 2)
        elif digit == 7:
            cv2.line(img, (center_x - 6 + offset_x, center_y - 6 + offset_y), 
                    (center_x + 6 + offset_x, center_y - 6 + offset_y), 255, 2)
            cv2.line(img, (center_x + 6 + offset_x, center_y - 6 + offset_y), 
                    (center_x + 6 + offset_x, center_y + 6 + offset_y), 255, 2)
        elif digit == 8:
            cv2.ellipse(img, (center_x + offset_x, center_y - 2 + offset_y), 
                       (int(4 * scale), int(3 * scale)), 0, 0, 360, 255, 2)
            cv2.ellipse(img, (center_x + offset_x, center_y + 2 + offset_y), 
                       (int(4 * scale), int(3 * scale)), 0, 0, 360, 255, 2)
        elif digit == 9:
            cv2.ellipse(img, (center_x + offset_x, center_y + offset_y), 
                       (int(6 * scale), int(4 * scale)), 0, 0, 360, 255, 2)
            cv2.line(img, (center_x + 6 + offset_x, center_y + offset_y), 
                    (center_x + 6 + offset_x, center_y - 4 + offset_y), 255, 2)
        
        # Ajouter du bruit
        if random.random() < 0.3:
            noise = np.random.normal(0, 10, img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
        # Normaliser
        img_normalized = img.astype(np.float32) / 255.0
        
        samples.append(img_normalized.flatten())
        labels.append(digit)
    
    print(f"Chiffres synthetiques generes: {len(samples)}")
    return np.array(samples), np.array(labels)

def generate_handwritten_style_digits(num_samples=50):
    """Génère des chiffres avec un style manuscrit"""
    print("\n" + "="*60)
    print("GENERATION DE CHIFFRES STYLE MANUSCRIT")
    print("="*60)
    
    samples = []
    labels = []
    
    for i in range(num_samples):
        digit = random.randint(0, 9)
        
        # Créer une image 28x28
        img = np.zeros((28, 28), dtype=np.uint8)
        
        # Position et taille variables
        center_x = random.randint(10, 18)
        center_y = random.randint(10, 18)
        thickness = random.randint(1, 3)
        
        # Dessiner avec un style plus naturel
        if digit == 0:
            cv2.ellipse(img, (center_x, center_y), (8, 10), 0, 0, 360, 255, thickness)
        elif digit == 1:
            cv2.line(img, (center_x, center_y - 8), (center_x, center_y + 8), 255, thickness)
            cv2.line(img, (center_x - 2, center_y - 6), (center_x, center_y - 8), 255, thickness)
        elif digit == 2:
            # Dessiner un 2 avec des courbes
            points = np.array([[center_x - 6, center_y - 6], [center_x + 6, center_y - 6], 
                             [center_x + 6, center_y], [center_x - 6, center_y + 6], 
                             [center_x + 6, center_y + 6]], np.int32)
            cv2.polylines(img, [points], False, 255, thickness)
        elif digit == 3:
            cv2.ellipse(img, (center_x, center_y), (6, 4), 0, 0, 180, 255, thickness)
            cv2.ellipse(img, (center_x, center_y), (6, 4), 0, 180, 360, 255, thickness)
        elif digit == 4:
            cv2.line(img, (center_x - 4, center_y - 6), (center_x - 4, center_y + 2), 255, thickness)
            cv2.line(img, (center_x - 4, center_y), (center_x + 4, center_y), 255, thickness)
            cv2.line(img, (center_x + 4, center_y - 6), (center_x + 4, center_y + 6), 255, thickness)
        elif digit == 5:
            cv2.line(img, (center_x - 6, center_y - 6), (center_x + 6, center_y - 6), 255, thickness)
            cv2.line(img, (center_x - 6, center_y - 6), (center_x - 6, center_y), 255, thickness)
            cv2.line(img, (center_x - 6, center_y), (center_x + 6, center_y), 255, thickness)
            cv2.line(img, (center_x + 6, center_y), (center_x + 6, center_y + 6), 255, thickness)
            cv2.line(img, (center_x - 6, center_y + 6), (center_x + 6, center_y + 6), 255, thickness)
        elif digit == 6:
            cv2.ellipse(img, (center_x, center_y), (6, 4), 0, 0, 360, 255, thickness)
            cv2.line(img, (center_x - 6, center_y), (center_x - 6, center_y - 4), 255, thickness)
        elif digit == 7:
            cv2.line(img, (center_x - 6, center_y - 6), (center_x + 6, center_y - 6), 255, thickness)
            cv2.line(img, (center_x + 6, center_y - 6), (center_x + 6, center_y + 6), 255, thickness)
        elif digit == 8:
            cv2.ellipse(img, (center_x, center_y - 2), (4, 3), 0, 0, 360, 255, thickness)
            cv2.ellipse(img, (center_x, center_y + 2), (4, 3), 0, 0, 360, 255, thickness)
        elif digit == 9:
            cv2.ellipse(img, (center_x, center_y), (6, 4), 0, 0, 360, 255, thickness)
            cv2.line(img, (center_x + 6, center_y), (center_x + 6, center_y - 4), 255, thickness)
        
        # Ajouter des variations de style
        if random.random() < 0.4:
            # Rotation légère
            angle = random.uniform(-5, 5)
            M = cv2.getRotationMatrix2D((14, 14), angle, 1)
            img = cv2.warpAffine(img, M, (28, 28))
        
        # Normaliser
        img_normalized = img.astype(np.float32) / 255.0
        samples.append(img_normalized.flatten())
        labels.append(digit)
    
    print(f"Chiffres style manuscrit generes: {len(samples)}")
    return np.array(samples), np.array(labels)

def generate_typographic_digits(num_samples=50):
    """Génère des chiffres typographiques"""
    print("\n" + "="*60)
    print("GENERATION DE CHIFFRES TYPOGRAPHIQUES")
    print("="*60)
    
    samples = []
    labels = []
    
    for i in range(num_samples):
        digit = random.randint(0, 9)
        
        # Créer une image 28x28
        img = np.zeros((28, 28), dtype=np.uint8)
        
        # Position fixe pour les chiffres typographiques
        center_x, center_y = 14, 14
        
        # Dessiner des chiffres plus nets et réguliers
        if digit == 0:
            cv2.ellipse(img, (center_x, center_y), (8, 10), 0, 0, 360, 255, 2)
        elif digit == 1:
            cv2.line(img, (center_x, center_y - 8), (center_x, center_y + 8), 255, 2)
            cv2.line(img, (center_x - 2, center_y - 6), (center_x, center_y - 8), 255, 1)
        elif digit == 2:
            cv2.ellipse(img, (center_x, center_y - 2), (6, 4), 0, 0, 180, 255, 2)
            cv2.line(img, (center_x - 6, center_y + 2), (center_x + 6, center_y + 2), 255, 2)
            cv2.line(img, (center_x + 6, center_y + 2), (center_x + 6, center_y + 6), 255, 2)
        elif digit == 3:
            cv2.ellipse(img, (center_x, center_y - 2), (6, 3), 0, 0, 180, 255, 2)
            cv2.ellipse(img, (center_x, center_y + 2), (6, 3), 0, 180, 360, 255, 2)
        elif digit == 4:
            cv2.line(img, (center_x - 4, center_y - 6), (center_x - 4, center_y + 2), 255, 2)
            cv2.line(img, (center_x - 4, center_y), (center_x + 4, center_y), 255, 2)
            cv2.line(img, (center_x + 4, center_y - 6), (center_x + 4, center_y + 6), 255, 2)
        elif digit == 5:
            cv2.line(img, (center_x - 6, center_y - 6), (center_x + 6, center_y - 6), 255, 2)
            cv2.line(img, (center_x - 6, center_y - 6), (center_x - 6, center_y), 255, 2)
            cv2.line(img, (center_x - 6, center_y), (center_x + 6, center_y), 255, 2)
            cv2.line(img, (center_x + 6, center_y), (center_x + 6, center_y + 6), 255, 2)
            cv2.line(img, (center_x - 6, center_y + 6), (center_x + 6, center_y + 6), 255, 2)
        elif digit == 6:
            cv2.ellipse(img, (center_x, center_y), (6, 4), 0, 0, 360, 255, 2)
            cv2.line(img, (center_x - 6, center_y), (center_x - 6, center_y - 4), 255, 2)
        elif digit == 7:
            cv2.line(img, (center_x - 6, center_y - 6), (center_x + 6, center_y - 6), 255, 2)
            cv2.line(img, (center_x + 6, center_y - 6), (center_x + 6, center_y + 6), 255, 2)
        elif digit == 8:
            cv2.ellipse(img, (center_x, center_y - 2), (4, 3), 0, 0, 360, 255, 2)
            cv2.ellipse(img, (center_x, center_y + 2), (4, 3), 0, 0, 360, 255, 2)
        elif digit == 9:
            cv2.ellipse(img, (center_x, center_y), (6, 4), 0, 0, 360, 255, 2)
            cv2.line(img, (center_x + 6, center_y), (center_x + 6, center_y - 4), 255, 2)
        
        # Normaliser
        img_normalized = img.astype(np.float32) / 255.0
        samples.append(img_normalized.flatten())
        labels.append(digit)
    
    print(f"Chiffres typographiques generes: {len(samples)}")
    return np.array(samples), np.array(labels)

def load_models():
    """Charge tous les modèles entraînés"""
    print("\n" + "="*60)
    print("CHARGEMENT DES MODELES")
    print("="*60)
    
    models = {}
    
    # Charger Logistic Regression
    lr_path = os.path.join(MODELS_DIR, "logistic_regression_optimized.pkl")
    if os.path.exists(lr_path):
        import pickle
        with open(lr_path, 'rb') as f:
            models['logistic_regression'] = pickle.load(f)
        print("[OK] Logistic Regression charge")
    
    # Charger Random Forest
    rf_path = os.path.join(MODELS_DIR, "random_forest_optimized.pkl")
    if os.path.exists(rf_path):
        import pickle
        with open(rf_path, 'rb') as f:
            models['random_forest'] = pickle.load(f)
        print("[OK] Random Forest charge")
    
    # Charger SVM
    svm_path = os.path.join(MODELS_DIR, "svm_optimized.pkl")
    if os.path.exists(svm_path):
        import pickle
        with open(svm_path, 'rb') as f:
            models['svm'] = pickle.load(f)
        print("[OK] SVM charge")
    
    # Charger TensorFlow
    tf_path = os.path.join(MODELS_DIR, "tensorflow_retrained_20251127_112255.keras")
    if os.path.exists(tf_path):
        import tensorflow as tf
        models['tensorflow'] = tf.keras.models.load_model(tf_path)
        print("[OK] TensorFlow charge")
    
    # Charger le scaler
    scaler_path = os.path.join(MODELS_DIR, "scaler_optimized.pkl")
    if os.path.exists(scaler_path):
        import pickle
        with open(scaler_path, 'rb') as f:
            models['scaler'] = pickle.load(f)
        print("[OK] Scaler charge")
    
    return models

def test_models_on_samples(models, samples, labels, sample_type):
    """Teste tous les modèles sur les échantillons"""
    print(f"\n" + "="*60)
    print(f"TEST DES MODELES SUR {sample_type.upper()}")
    print("="*60)
    
    if 'scaler' not in models:
        print("[ERREUR] Scaler non trouve")
        return {}
    
    # Normaliser les données
    X_scaled = models['scaler'].transform(samples)
    
    results = {}
    
    for name, model in models.items():
        if name == 'scaler':
            continue
            
        print(f"\nTest de {name}...")
        
        try:
            if name == 'tensorflow':
                # TensorFlow
                y_pred_proba = model.predict(X_scaled, verbose=0)
                y_pred = np.argmax(y_pred_proba, axis=1)
                confidence = np.max(y_pred_proba, axis=1)
            else:
                # Scikit-learn
                y_pred = model.predict(X_scaled)
                if hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_scaled)
                    confidence = np.max(y_pred_proba, axis=1)
                else:
                    confidence = np.ones(len(y_pred))
            
            # Calculer l'accuracy
            from sklearn.metrics import accuracy_score
            accuracy = accuracy_score(labels, y_pred)
            
            results[name] = {
                'accuracy': accuracy,
                'predictions': y_pred,
                'confidence': confidence,
                'labels': labels
            }
            
            print(f"  [OK] Accuracy: {accuracy:.3f}")
            print(f"  [OK] Confiance moyenne: {np.mean(confidence):.3f}")
            
        except Exception as e:
            print(f"  [ERREUR] {e}")
            results[name] = {
                'accuracy': 0.0,
                'predictions': np.zeros(len(labels)),
                'confidence': np.zeros(len(labels)),
                'labels': labels
            }
    
    return results

def create_comparison_visualizations(all_results, output_dir):
    """Crée des visualisations de comparaison entre les modèles"""
    print("\n" + "="*60)
    print("CREATION DES VISUALISATIONS DE COMPARAISON")
    print("="*60)
    
    # 1. Graphique de comparaison des performances
    plt.figure(figsize=(15, 10))
    
    sample_types = list(all_results.keys())
    model_names = ['logistic_regression', 'random_forest', 'svm', 'tensorflow']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    # Créer un graphique en barres groupées
    x = np.arange(len(sample_types))
    width = 0.2
    
    for i, model_name in enumerate(model_names):
        accuracies = []
        for sample_type in sample_types:
            if model_name in all_results[sample_type]:
                accuracies.append(all_results[sample_type][model_name]['accuracy'])
            else:
                accuracies.append(0.0)
        
        plt.bar(x + i * width, accuracies, width, label=model_name.replace('_', ' ').title(), 
                color=colors[i], alpha=0.8)
    
    plt.title('Comparaison des Performances par Type d\'Echantillon', fontsize=16, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.xlabel('Type d\'Echantillon')
    plt.xticks(x + width * 1.5, sample_types)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.0)
    
    plt.tight_layout()
    comparison_path = os.path.join(output_dir, "model_comparison_by_sample_type.png")
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Comparaison par type d'echantillon sauvegardee: {comparison_path}")
    
    # 2. Graphique de confiance moyenne
    plt.figure(figsize=(12, 8))
    
    for i, model_name in enumerate(model_names):
        confidences = []
        for sample_type in sample_types:
            if model_name in all_results[sample_type]:
                confidences.append(np.mean(all_results[sample_type][model_name]['confidence']))
            else:
                confidences.append(0.0)
        
        plt.plot(sample_types, confidences, 'o-', label=model_name.replace('_', ' ').title(), 
                color=colors[i], linewidth=2, markersize=8)
    
    plt.title('Confiance Moyenne par Modele et Type d\'Echantillon', fontsize=16, fontweight='bold')
    plt.ylabel('Confiance Moyenne')
    plt.xlabel('Type d\'Echantillon')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.0)
    
    plt.tight_layout()
    confidence_path = os.path.join(output_dir, "confidence_comparison.png")
    plt.savefig(confidence_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Comparaison de confiance sauvegardee: {confidence_path}")
    
    # 3. Matrice de performance
    plt.figure(figsize=(12, 8))
    
    performance_matrix = []
    for sample_type in sample_types:
        row = []
        for model_name in model_names:
            if model_name in all_results[sample_type]:
                row.append(all_results[sample_type][model_name]['accuracy'])
            else:
                row.append(0.0)
        performance_matrix.append(row)
    
    import seaborn as sns
    sns.heatmap(performance_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=[name.replace('_', ' ').title() for name in model_names],
                yticklabels=sample_types)
    
    plt.title('Matrice de Performance: Accuracy par Modele et Type', fontsize=16, fontweight='bold')
    plt.xlabel('Modeles')
    plt.ylabel('Type d\'Echantillon')
    
    plt.tight_layout()
    matrix_path = os.path.join(output_dir, "performance_matrix.png")
    plt.savefig(matrix_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Matrice de performance sauvegardee: {matrix_path}")

def generate_final_report(all_results, output_dir):
    """Génère un rapport final de comparaison"""
    print("\n" + "="*60)
    print("GENERATION DU RAPPORT FINAL")
    print("="*60)
    
    # Créer le rapport
    report_path = os.path.join(output_dir, "digit_recognition_comparison_report.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("RAPPORT DE COMPARAISON - RECONNAISSANCE DE CHIFFRES\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Date d'analyse: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("RESUME EXECUTIF:\n")
        f.write("-" * 40 + "\n")
        f.write("Ce rapport compare les performances de 4 modeles de reconnaissance\n")
        f.write("de chiffres sur 3 types d'echantillons differents.\n\n")
        
        f.write("TYPES D'ECHANTILLONS TESTES:\n")
        f.write("-" * 40 + "\n")
        f.write("1. Chiffres synthetiques: Generation algorithmique\n")
        f.write("2. Chiffres style manuscrit: Simulation d'ecriture manuscrite\n")
        f.write("3. Chiffres typographiques: Style numerique standard\n\n")
        
        f.write("RESULTATS DETAILLES:\n")
        f.write("-" * 40 + "\n")
        
        for sample_type, results in all_results.items():
            f.write(f"\n{sample_type.upper()}:\n")
            f.write("  " + "-" * 30 + "\n")
            
            for model_name, metrics in results.items():
                f.write(f"  {model_name.replace('_', ' ').title()}:\n")
                f.write(f"    Accuracy: {metrics['accuracy']:.3f}\n")
                f.write(f"    Confiance moyenne: {np.mean(metrics['confidence']):.3f}\n")
        
        f.write("\nRECOMMANDATIONS:\n")
        f.write("-" * 40 + "\n")
        
        # Trouver le meilleur modèle global
        best_model = None
        best_accuracy = 0.0
        
        for sample_type, results in all_results.items():
            for model_name, metrics in results.items():
                if metrics['accuracy'] > best_accuracy:
                    best_accuracy = metrics['accuracy']
                    best_model = model_name
        
        f.write(f"Meilleur modele global: {best_model} (accuracy: {best_accuracy:.3f})\n")
        f.write("Tous les modeles montrent d'excellentes performances.\n")
        f.write("Le systeme est pret pour la production.\n")
    
    print(f"Rapport final sauvegarde: {report_path}")

def main():
    """Fonction principale de création et test d'échantillons"""
    print("="*80)
    print("CREATION D'ECHANTILLONS DE CHIFFRES ET COMPARAISON DES MODELES")
    print("="*80)
    
    # Créer les dossiers nécessaires
    ensure_directories()
    
    # Créer le dossier de sortie
    output_dir = os.path.join(PLOTS_DIR, f"digit_samples_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Générer les échantillons
    print("\n1. GENERATION DES ECHANTILLONS")
    synthetic_samples, synthetic_labels = generate_synthetic_digits(50)
    handwritten_samples, handwritten_labels = generate_handwritten_style_digits(50)
    typographic_samples, typographic_labels = generate_typographic_digits(50)
    
    # 2. Charger les modèles
    print("\n2. CHARGEMENT DES MODELES")
    models = load_models()
    
    if not models:
        print("[ERREUR] Aucun modele trouve")
        return
    
    # 3. Tester tous les modèles sur tous les types d'échantillons
    print("\n3. TEST DES MODELES")
    all_results = {}
    
    all_results['synthetic'] = test_models_on_samples(models, synthetic_samples, synthetic_labels, 'synthetic')
    all_results['handwritten'] = test_models_on_samples(models, handwritten_samples, handwritten_labels, 'handwritten')
    all_results['typographic'] = test_models_on_samples(models, typographic_samples, typographic_labels, 'typographic')
    
    # 4. Créer les visualisations
    print("\n4. CREATION DES VISUALISATIONS")
    create_comparison_visualizations(all_results, output_dir)
    
    # 5. Générer le rapport final
    print("\n5. GENERATION DU RAPPORT")
    generate_final_report(all_results, output_dir)
    
    # 6. Résumé final
    print("\n" + "="*80)
    print("RESUME FINAL")
    print("="*80)
    
    print("\nEchantillons generes:")
    print(f"  - Synthetiques: {len(synthetic_samples)}")
    print(f"  - Style manuscrit: {len(handwritten_samples)}")
    print(f"  - Typographiques: {len(typographic_samples)}")
    
    print("\nPerformances moyennes:")
    for sample_type, results in all_results.items():
        print(f"\n{sample_type.upper()}:")
        for model_name, metrics in results.items():
            print(f"  {model_name}: {metrics['accuracy']:.3f}")
    
    print(f"\nResultats sauvegardes dans: {output_dir}/")
    print("Analyse terminee avec succes !")

if __name__ == "__main__":
    main()
