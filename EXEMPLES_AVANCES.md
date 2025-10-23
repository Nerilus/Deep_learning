# Exemples d'utilisation avancés

Ce document présente des exemples d'utilisation avancés du projet MNIST pour des cas d'usage spécifiques.

## 🔧 Personnalisation des modèles

### Exemple 1: Ajouter un nouveau modèle scikit-learn

```python
# Dans model_utils.py
from sklearn.ensemble import GradientBoostingClassifier

def create_sklearn_models():
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
    }
    return models
```

### Exemple 2: Modifier l'architecture TensorFlow

```python
# Dans model_utils.py
def create_advanced_tensorflow_model(input_shape, num_classes=10):
    """Modèle TensorFlow avec architecture avancée"""
    model = keras.Sequential([
        # Couches d'entrée avec normalisation
        keras.layers.Dense(512, activation='relu', input_shape=(input_shape,)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.4),
        
        # Couches cachées
        keras.layers.Dense(256, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.2),
        
        # Couche de sortie
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    # Optimiseur avancé avec scheduling
    optimizer = keras.optimizers.Adam(
        learning_rate=keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=0.001,
            decay_steps=1000,
            decay_rate=0.9
        )
    )
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
```

## 📊 Analyse comparative avancée

### Exemple 3: Comparaison détaillée des modèles

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def detailed_model_analysis(models_results, y_test):
    """Analyse détaillée des performances des modèles"""
    
    # Créer un rapport comparatif
    print("="*60)
    print("ANALYSE DÉTAILLÉE DES MODÈLES")
    print("="*60)
    
    for model_name, results in models_results.items():
        print(f"\n{model_name.upper()}:")
        print("-" * 40)
        
        # Métriques détaillées
        y_pred = results['y_pred']
        accuracy = results['accuracy']
        
        # Calcul des métriques par classe
        cm = confusion_matrix(y_test, y_pred)
        
        # Precision, Recall, F1 par classe
        precision = np.diag(cm) / np.sum(cm, axis=0)
        recall = np.diag(cm) / np.sum(cm, axis=1)
        f1 = 2 * (precision * recall) / (precision + recall)
        
        print(f"Accuracy globale: {accuracy:.4f}")
        print(f"Precision moyenne: {np.mean(precision):.4f}")
        print(f"Recall moyen: {np.mean(recall):.4f}")
        print(f"F1-score moyen: {np.mean(f1):.4f}")
        
        # Classe la plus difficile
        worst_class = np.argmin(f1)
        print(f"Classe la plus difficile: {worst_class} (F1: {f1[worst_class]:.4f})")
        
        # Classe la plus facile
        best_class = np.argmax(f1)
        print(f"Classe la plus facile: {best_class} (F1: {f1[best_class]:.4f})")

# Utilisation
detailed_model_analysis(sklearn_results, y_test)
```

### Exemple 4: Visualisation des erreurs

```python
def analyze_prediction_errors(X_test, y_test, y_pred, model_name, n_errors=20):
    """Analyse les erreurs de prédiction"""
    
    # Trouver les erreurs
    errors_mask = y_test != y_pred
    error_indices = np.where(errors_mask)[0]
    
    print(f"\nAnalyse des erreurs - {model_name}")
    print(f"Nombre total d'erreurs: {len(error_indices)}")
    print(f"Pourcentage d'erreurs: {len(error_indices)/len(y_test)*100:.2f}%")
    
    # Analyser les types d'erreurs les plus fréquents
    error_pairs = list(zip(y_test[error_indices], y_pred[error_indices]))
    error_counts = {}
    
    for true_label, pred_label in error_pairs:
        pair = f"{true_label}→{pred_label}"
        error_counts[pair] = error_counts.get(pair, 0) + 1
    
    # Afficher les erreurs les plus fréquentes
    sorted_errors = sorted(error_counts.items(), key=lambda x: x[1], reverse=True)
    print("\nErreurs les plus fréquentes:")
    for error_pair, count in sorted_errors[:10]:
        print(f"  {error_pair}: {count} fois")
    
    # Visualiser quelques erreurs
    n_display = min(n_errors, len(error_indices))
    selected_errors = np.random.choice(error_indices, n_display, replace=False)
    
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    axes = axes.ravel()
    
    for i, idx in enumerate(selected_errors):
        if len(X_test.shape) == 2:
            image = X_test[idx].reshape(28, 28)
        else:
            image = X_test[idx]
            
        axes[i].imshow(image, cmap='gray')
        axes[i].set_title(f'Vrai: {y_test[idx]}, Prédit: {y_pred[idx]}', 
                         color='red', fontsize=10)
        axes[i].axis('off')
    
    plt.suptitle(f'Exemples d\'erreurs - {model_name}', fontsize=16)
    plt.tight_layout()
    plt.show()

# Utilisation
for model_name, results in sklearn_results.items():
    analyze_prediction_errors(X_test_processed, y_test, 
                             results['y_pred'], model_name)
```

## 🎯 Optimisation des hyperparamètres

### Exemple 5: Grid Search pour Random Forest

```python
from sklearn.model_selection import GridSearchCV

def optimize_random_forest(X_train, y_train, X_test, y_test):
    """Optimisation des hyperparamètres pour Random Forest"""
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf = RandomForestClassifier(random_state=42)
    
    # Grid Search avec validation croisée
    grid_search = GridSearchCV(
        rf, param_grid, cv=3, scoring='accuracy', 
        n_jobs=-1, verbose=1
    )
    
    print("Optimisation des hyperparamètres Random Forest...")
    grid_search.fit(X_train, y_train)
    
    print(f"Meilleurs paramètres: {grid_search.best_params_}")
    print(f"Meilleur score CV: {grid_search.best_score_:.4f}")
    
    # Test sur les données de test
    best_model = grid_search.best_estimator_
    test_accuracy = best_model.score(X_test, y_test)
    print(f"Accuracy sur test: {test_accuracy:.4f}")
    
    return best_model, grid_search.best_params_

# Utilisation
best_rf, best_params = optimize_random_forest(X_train_processed, y_train, 
                                             X_test_processed, y_test)
```

### Exemple 6: Optimisation TensorFlow avec Keras Tuner

```python
import keras_tuner as kt

def optimize_tensorflow_hyperparameters(X_train, y_train, X_val, y_val):
    """Optimisation des hyperparamètres TensorFlow avec Keras Tuner"""
    
    def build_model(hp):
        model = keras.Sequential()
        
        # Couche d'entrée
        model.add(keras.layers.Dense(
            units=hp.Int('units_1', min_value=64, max_value=256, step=32),
            activation='relu',
            input_shape=(X_train.shape[1],)
        ))
        model.add(keras.layers.Dropout(
            rate=hp.Float('dropout_1', min_value=0.1, max_value=0.5, step=0.1)
        ))
        
        # Couches cachées
        for i in range(hp.Int('num_layers', 1, 3)):
            model.add(keras.layers.Dense(
                units=hp.Int(f'units_{i+2}', min_value=32, max_value=128, step=16),
                activation='relu'
            ))
            model.add(keras.layers.Dropout(
                rate=hp.Float(f'dropout_{i+2}', min_value=0.1, max_value=0.4, step=0.1)
            ))
        
        # Couche de sortie
        model.add(keras.layers.Dense(10, activation='softmax'))
        
        # Compilation
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
            ),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    # Configuration du tuner
    tuner = kt.RandomSearch(
        build_model,
        objective='val_accuracy',
        max_trials=20,
        executions_per_trial=2,
        directory='keras_tuner',
        project_name='mnist_optimization'
    )
    
    # Recherche des meilleurs hyperparamètres
    tuner.search(
        X_train, y_train,
        epochs=10,
        validation_data=(X_val, y_val),
        callbacks=[keras.callbacks.EarlyStopping(patience=3)]
    )
    
    # Obtenir le meilleur modèle
    best_model = tuner.get_best_models(num_models=1)[0]
    best_hyperparameters = tuner.get_best_hyperparameters(num_trials=1)[0]
    
    print("Meilleurs hyperparamètres:")
    print(best_hyperparameters.values)
    
    return best_model, best_hyperparameters
```

## 📈 Analyse de l'importance des features

### Exemple 7: Importance des pixels pour Random Forest

```python
def analyze_feature_importance(model, feature_names=None, top_n=20):
    """Analyse l'importance des features pour Random Forest"""
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        
        # Créer un DataFrame pour l'analyse
        import pandas as pd
        if feature_names is None:
            feature_names = [f'pixel_{i}' for i in range(len(importances))]
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Afficher les features les plus importantes
        print("Top 20 features les plus importantes:")
        print(importance_df.head(top_n))
        
        # Visualiser l'importance des pixels
        if len(importances) == 784:  # MNIST 28x28
            importance_image = importances.reshape(28, 28)
            
            plt.figure(figsize=(10, 8))
            plt.imshow(importance_image, cmap='hot')
            plt.colorbar(label='Importance')
            plt.title('Importance des pixels - Random Forest')
            plt.show()
        
        return importance_df
    
    else:
        print("Ce modèle ne supporte pas l'analyse d'importance des features")
        return None

# Utilisation
rf_model = sklearn_results['Random Forest']['model']
importance_df = analyze_feature_importance(rf_model)
```

## 🔄 Pipeline de déploiement

### Exemple 8: Création d'un pipeline de prédiction

```python
import joblib
from datetime import datetime

class MNISTPredictionPipeline:
    """Pipeline complet pour la prédiction MNIST"""
    
    def __init__(self, model_path=None, scaler_path=None):
        self.model = None
        self.scaler = None
        self.is_trained = False
        
        if model_path and scaler_path:
            self.load_pipeline(model_path, scaler_path)
    
    def load_pipeline(self, model_path, scaler_path):
        """Charge un pipeline pré-entraîné"""
        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            self.is_trained = True
            print(f"Pipeline chargé depuis {model_path}")
        except Exception as e:
            print(f"Erreur lors du chargement: {e}")
    
    def preprocess_image(self, image):
        """Préprocesse une image pour la prédiction"""
        # Aplatir l'image si nécessaire
        if len(image.shape) > 2:
            image = image.reshape(1, -1)
        elif len(image.shape) == 2:
            image = image.reshape(1, -1)
        
        # Normaliser avec le scaler
        if self.scaler:
            image = self.scaler.transform(image)
        
        return image
    
    def predict(self, image):
        """Fait une prédiction sur une image"""
        if not self.is_trained:
            raise ValueError("Le pipeline n'est pas entraîné")
        
        # Préprocesser l'image
        processed_image = self.preprocess_image(image)
        
        # Faire la prédiction
        prediction = self.model.predict(processed_image)[0]
        
        # Obtenir les probabilités si disponibles
        probabilities = None
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(processed_image)[0]
        
        return {
            'prediction': prediction,
            'probabilities': probabilities,
            'confidence': probabilities[prediction] if probabilities is not None else None,
            'timestamp': datetime.now().isoformat()
        }
    
    def predict_batch(self, images):
        """Fait des prédictions sur un batch d'images"""
        results = []
        for image in images:
            results.append(self.predict(image))
        return results

# Exemple d'utilisation
pipeline = MNISTPredictionPipeline(
    model_path='models/Random_Forest_20251023_135202.pkl',
    scaler_path='saved_data/scaler_20251023_135202.pkl'
)

# Prédiction sur une image
result = pipeline.predict(X_test_processed[0])
print(f"Prédiction: {result['prediction']}")
print(f"Confiance: {result['confidence']:.4f}")
```

## 📊 Monitoring des performances

### Exemple 9: Système de monitoring

```python
import json
import time
from datetime import datetime

class PerformanceMonitor:
    """Moniteur de performance pour les modèles"""
    
    def __init__(self):
        self.metrics_history = []
    
    def log_training(self, model_name, training_time, accuracy, loss=None):
        """Enregistre les métriques d'entraînement"""
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'model_name': model_name,
            'training_time': training_time,
            'accuracy': accuracy,
            'loss': loss,
            'type': 'training'
        }
        self.metrics_history.append(metrics)
    
    def log_prediction(self, model_name, prediction_time, confidence):
        """Enregistre les métriques de prédiction"""
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'model_name': model_name,
            'prediction_time': prediction_time,
            'confidence': confidence,
            'type': 'prediction'
        }
        self.metrics_history.append(metrics)
    
    def get_summary(self):
        """Retourne un résumé des performances"""
        if not self.metrics_history:
            return "Aucune métrique enregistrée"
        
        training_metrics = [m for m in self.metrics_history if m['type'] == 'training']
        prediction_metrics = [m for m in self.metrics_history if m['type'] == 'prediction']
        
        summary = {
            'total_training_sessions': len(training_metrics),
            'total_predictions': len(prediction_metrics),
            'average_training_time': np.mean([m['training_time'] for m in training_metrics]) if training_metrics else 0,
            'average_accuracy': np.mean([m['accuracy'] for m in training_metrics]) if training_metrics else 0,
            'average_prediction_time': np.mean([m['prediction_time'] for m in prediction_metrics]) if prediction_metrics else 0
        }
        
        return summary
    
    def save_metrics(self, filename='performance_metrics.json'):
        """Sauvegarde les métriques dans un fichier JSON"""
        with open(filename, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        print(f"Métriques sauvegardées dans {filename}")

# Exemple d'utilisation
monitor = PerformanceMonitor()

# Pendant l'entraînement
start_time = time.time()
# ... entraînement du modèle ...
training_time = time.time() - start_time
monitor.log_training('Random Forest', training_time, 0.9410)

# Pendant les prédictions
start_time = time.time()
# ... prédiction ...
prediction_time = time.time() - start_time
monitor.log_prediction('Random Forest', prediction_time, 0.95)

# Afficher le résumé
print(monitor.get_summary())
monitor.save_metrics()
```

Ces exemples montrent comment étendre et personnaliser le projet pour des cas d'usage avancés. Chaque exemple peut être adapté selon vos besoins spécifiques.
