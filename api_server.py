"""
Serveur FastAPI pour la reconnaissance de chiffres manuscrits
Charge les modèles pré-entraînés et expose des endpoints pour les prédictions

Ce fichier implémente une API REST complète avec FastAPI pour servir les modèles
de machine learning. Il gère :
- Chargement des modèles au démarrage
- Traitement d'images uploadées
- Prédictions avec différents modèles
- Documentation automatique (Swagger/ReDoc)
- Interface web intégrée

Pourquoi FastAPI ?
- Framework moderne et rapide (basé sur Starlette)
- Validation automatique des données (Pydantic)
- Documentation automatique (Swagger UI)
- Support async natif
- Alternative : Flask (plus simple mais moins de features), Django (trop lourd)
"""
# FastAPI : framework web moderne pour APIs
# FastAPI : classe principale pour créer l'application
# HTTPException : pour lever des erreurs HTTP standardisées (400, 404, 500, etc.)
# UploadFile : type spécial pour gérer les uploads de fichiers
# File : paramètre pour indiquer qu'un paramètre est un fichier
from fastapi import FastAPI, HTTPException, UploadFile, File
# CORSMiddleware : middleware pour gérer CORS (Cross-Origin Resource Sharing)
# Permet aux requêtes depuis d'autres origines (frontend sur autre port/domaine)
from fastapi.middleware.cors import CORSMiddleware
# StaticFiles : pour servir les fichiers statiques (HTML, CSS, JS)
from fastapi.staticfiles import StaticFiles
# FileResponse : pour retourner des fichiers (comme index.html)
from fastapi.responses import FileResponse
# Pydantic : bibliothèque de validation de données
# BaseModel : classe de base pour créer des modèles de données
# Field : pour définir des contraintes sur les champs (min, max, description, etc.)
from pydantic import BaseModel, Field
# Type hints pour la validation
# List : liste typée
# Optional : type optionnel (peut être None)
from typing import List, Optional
# numpy : manipulation arrays
import numpy as np
# cv2 (OpenCV) : traitement d'images
import cv2
# uvicorn : serveur ASGI pour FastAPI
# ASGI : Asynchronous Server Gateway Interface (successeur de WSGI)
import uvicorn
# os : opérations système (chemins de fichiers)
import os
# PIL (Pillow) : bibliothèque de traitement d'images (fallback si OpenCV échoue)
from PIL import Image
# io : manipulation de flux (bytes)
import io
# load_models : fonction pour charger tous les modèles sauvegardés
from load_models import load_models
# predict_with_confidence : fonction unifiée pour prédictions avec confiance
from model_utils import predict_with_confidence

# Créer l'application FastAPI
# app : instance globale de l'application (accessible partout dans le module)
# Pourquoi global ? Simple pour ce cas, accessible depuis tous les endpoints
# Alternative : Factory pattern, mais global est plus simple ici
app = FastAPI(
    # title : titre de l'API (apparaît dans la documentation Swagger)
    title="API de Reconnaissance de Chiffres Manuscrits",
    # description : description détaillée (apparaît dans Swagger)
    description="API pour prédire des chiffres manuscrits à partir d'images 28x28 pixels",
    # version : version de l'API (semantic versioning)
    version="1.0.0"
)

# Servir les fichiers statiques
# static_dir : chemin vers le dossier static (HTML, CSS, JS)
# os.path.dirname(__file__) : répertoire contenant ce fichier
# os.path.join() : construit le chemin de manière portable
static_dir = os.path.join(os.path.dirname(__file__), "static")
# Vérifie si le dossier existe avant de le monter
# Pourquoi vérifier ? Évite erreur si dossier n'existe pas
if os.path.exists(static_dir):
    # app.mount() : monte un sous-application à un chemin spécifique
    # "/static" : préfixe URL (ex: /static/index.html)
    # StaticFiles(directory=static_dir) : sert les fichiers du dossier
    # name="static" : nom de l'application montée (pour référence)
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Configuration CORS pour permettre les requêtes depuis n'importe quelle origine
# CORS : Cross-Origin Resource Sharing
# Permet au frontend (sur autre port/domaine) de faire des requêtes à l'API
# Pourquoi CORS ? Par défaut, les navigateurs bloquent les requêtes cross-origin
app.add_middleware(
    # CORSMiddleware : middleware qui ajoute les headers CORS aux réponses
    CORSMiddleware,
    # allow_origins=["*"] : permet toutes les origines
    # "*" = toutes les origines (développement)
    # Alternative : ["http://localhost:3000"] pour production (plus sécurisé)
    # ⚠️ Sécurité : "*" est pratique en dev mais moins sécurisé en prod
    allow_origins=["*"],
    # allow_credentials=True : permet cookies et headers d'authentification
    # Pourquoi True ? Flexibilité pour futures fonctionnalités d'auth
    allow_credentials=True,
    # allow_methods=["*"] : permet toutes les méthodes HTTP (GET, POST, PUT, DELETE, etc.)
    # Alternative : ["GET", "POST"] serait plus restrictif
    allow_methods=["*"],
    # allow_headers=["*"] : permet tous les headers
    # Alternative : Liste spécifique serait plus sécurisé
    allow_headers=["*"],
)

# Variables globales pour stocker les modèles chargés
# models_cache : dictionnaire {nom_modele: modèle_entraîné}
# Pourquoi dictionnaire ? Permet d'accéder rapidement à n'importe quel modèle par nom
# Alternative : Variables séparées, mais dict est plus flexible
models_cache = {}
# scaler_cache : StandardScaler utilisé pour normaliser les données
# None initialement : indique "pas encore chargé"
# Pourquoi None ? Permet vérification explicite (if scaler_cache is None)
scaler_cache = None

# Modèles Pydantic pour la validation des données
# Pydantic : valide automatiquement les données d'entrée selon le schéma défini
# Avantages : validation automatique, conversion de types, documentation auto
class DigitPredictionRequest(BaseModel):
    """
    Requête pour une prédiction de chiffre
    
    Ce modèle définit la structure attendue pour /predict (JSON)
    Pydantic valide automatiquement que les données correspondent au schéma.
    """
    # image : liste de 784 floats (image 28x28 aplatie)
    # Field(...) : paramètre requis (Ellipsis = ...)
    # ... : valeur spéciale Python indiquant "requis"
    image: List[float] = Field(
        ...,  # Requis (pas de valeur par défaut)
        # description : apparaît dans la documentation Swagger
        description="Image aplatie en tableau 1D de 784 valeurs (28x28 pixels)",
        # min_length=784, max_length=784 : exactement 784 valeurs
        # Pourquoi strict ? Les modèles sont entraînés sur 784 valeurs
        # Alternative : Accepter différentes tailles et redimensionner, mais 784 est standard
        min_length=784,
        max_length=784
    )
    # model_name : nom du modèle (optionnel, défaut="tensorflow")
    # Optional[str] : peut être None, mais on fournit un défaut donc toujours str
    model_name: Optional[str] = Field(
        default="tensorflow",  # Défaut : TensorFlow (modèle recommandé)
        description="Nom du modèle à utiliser: 'logistic_regression', 'random_forest', 'svm', ou 'tensorflow'"
    )

class DigitPredictionResponse(BaseModel):
    """
    Réponse avec la prédiction
    
    Ce modèle définit la structure de la réponse JSON.
    Toutes les réponses de prédiction suivent ce format.
    """
    # predicted_digit : chiffre prédit (0-9)
    # int : type entier
    predicted_digit: int = Field(..., description="Chiffre prédit (0-9)")
    # confidence : score de confiance (0.0 à 1.0)
    # float : type flottant
    confidence: float = Field(..., description="Score de confiance (0-1)")
    # model_used : nom du modèle utilisé
    model_used: str = Field(..., description="Modèle utilisé pour la prédiction")
    # probabilities : probabilités pour chaque chiffre (0-9)
    # Optional : peut être None si modèle ne fournit pas de probabilités
    # List[float] : liste de 10 floats (une probabilité par chiffre)
    probabilities: Optional[List[float]] = Field(None, description="Probabilités pour chaque chiffre (0-9)")

class HealthResponse(BaseModel):
    """
    Réponse de santé de l'API
    
    Utilisé par l'endpoint /health pour vérifier l'état de l'API.
    Utile pour monitoring et health checks.
    """
    # status : état de l'API ("healthy" ou "degraded")
    status: str
    # models_loaded : liste des noms de modèles chargés
    models_loaded: List[str]
    # scaler_loaded : booléen indiquant si le scaler est chargé
    scaler_loaded: bool

# Événement startup : exécuté une fois au démarrage du serveur
# @app.on_event("startup") : décorateur FastAPI pour hook de démarrage
# Pourquoi startup ? Charge les modèles une fois au démarrage (évite délai à chaque requête)
# Alternative : Lazy loading (charger à la première requête), mais startup est plus clair
@app.on_event("startup")
async def startup_event():
    """
    Charge les modèles au démarrage du serveur
    
    Cette fonction :
    1. Charge tous les modèles depuis les fichiers sauvegardés
    2. Sépare les modèles du scaler
    3. Stocke dans le cache global
    4. Gère les erreurs de chargement
    
    Pourquoi async ?
    - FastAPI supporte async, mais ici on n'en a pas vraiment besoin
    - On garde async pour cohérence avec FastAPI
    - Alternative : def fonctionnerait aussi
    """
    # global : modifie les variables globales (models_cache, scaler_cache)
    # Pourquoi global ? On modifie les variables globales définies plus haut
    global models_cache, scaler_cache
    print("="*60)
    print("CHARGEMENT DES MODELES POUR L'API")
    print("="*60)
    
    # Bloc try/except pour gérer les erreurs de chargement
    try:
        # load_models() : charge tous les modèles depuis models/
        # Retourne : dict {nom_modele: modèle, 'scaler': scaler}
        all_models = load_models()
        
        # Séparer les modèles du scaler
        # .pop('scaler', None) : retire 'scaler' du dict et le retourne
        # Si 'scaler' n'existe pas, retourne None (pas d'erreur)
        # Pourquoi pop() ? Retire 'scaler' du dict pour ne garder que les modèles
        scaler_cache = all_models.pop('scaler', None)
        
        # Vérifie si le scaler a été trouvé
        # is None : comparaison d'identité (recommandé pour None)
        if scaler_cache is None:
            # Affiche un avertissement (pas une erreur fatale)
            print("[ATTENTION] Scaler non trouvé, les prédictions peuvent être incorrectes")
        
        # Stocke les modèles (sans le scaler) dans le cache
        models_cache = all_models
        
        # Vérifie qu'au moins un modèle a été chargé
        # if not models_cache : vérifie si le dict est vide
        if not models_cache:
            # Lève une erreur si aucun modèle (erreur fatale)
            raise ValueError("Aucun modèle n'a été chargé")
        
        # Affiche un résumé des modèles chargés
        # len(models_cache) : nombre de modèles
        # list(models_cache.keys()) : liste des noms de modèles
        print(f"\n[OK] {len(models_cache)} modèle(s) chargé(s): {list(models_cache.keys())}")
        print("[OK] Serveur API prêt à recevoir des requêtes")
        print("="*60)
        
    except Exception as e:
        # Gère toutes les erreurs de chargement
        print(f"[ERREUR] Impossible de charger les modèles: {e}")
        # raise : propage l'erreur (empêche le serveur de démarrer sans modèles)
        # Pourquoi raise ? Mieux vaut ne pas démarrer que démarrer sans modèles
        raise

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Prétraite une image pour la convertir en format 28x28 pixels normalisé
    
    Cette fonction :
    1. Décode l'image depuis bytes (JPEG, PNG, etc.)
    2. Convertit en niveaux de gris
    3. Redimensionne à 28x28
    4. Inverse si fond blanc
    5. Normalise 0-255 → 0-1
    6. Aplatit en 1D (784 valeurs)
    
    Args:
        image_bytes: Bytes bruts de l'image (depuis upload)
        
    Returns:
        np.ndarray: Array de 784 valeurs (28x28) normalisées entre 0 et 1
    
    Raises:
        ValueError: Si l'image ne peut pas être traitée
    
    Pourquoi cette fonction ?
    - Centralise le preprocessing d'images
    - Gère plusieurs formats (JPEG, PNG, etc.)
    - Fallback PIL si OpenCV échoue
    - Alternative : Préprocessing inline, mais moins réutilisable
    """
    try:
        # Charger l'image depuis les bytes
        # np.frombuffer() : convertit bytes en array numpy sans copie
        # np.uint8 : type non signé 8 bits (0-255, standard pour images)
        # Pourquoi frombuffer ? Plus efficace que conversion manuelle
        nparr = np.frombuffer(image_bytes, np.uint8)
        # cv2.imdecode() : décode l'image depuis bytes
        # nparr : array numpy des bytes
        # cv2.IMREAD_COLOR : charge en couleur (3 canaux BGR)
        # Retourne None si format non supporté ou données invalides
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Fallback si OpenCV échoue
        if image is None:
            # Essayer avec PIL si OpenCV échoue
            # io.BytesIO() : crée un file-like object depuis bytes
            # PIL attend un file-like object, pas des bytes bruts
            pil_image = Image.open(io.BytesIO(image_bytes))
            # .convert('RGB') : assure 3 canaux RGB (évite RGBA, grayscale, etc.)
            # np.array() : convertit PIL Image en array numpy
            image = np.array(pil_image.convert('RGB'))
            # cv2.cvtColor() : convertit RGB → BGR (PIL utilise RGB, OpenCV utilise BGR)
            # Nécessaire pour cohérence avec le reste du code OpenCV
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Convertir en niveaux de gris
        # len(image.shape) == 3 : vérifie si image couleur (H, W, C)
        if len(image.shape) == 3:
            # cv2.cvtColor() : convertit BGR → niveaux de gris
            # COLOR_BGR2GRAY : conversion standard
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            # Image déjà en niveaux de gris
            gray = image
        
        # Redimensionner à 28x28 (format standard MNIST)
        # cv2.resize() : redimensionne l'image
        # (28, 28) : taille cible
        # interpolation=cv2.INTER_AREA : algorithme d'interpolation
        # INTER_AREA : meilleur pour réduction (downsampling)
        # Alternative : INTER_LINEAR (plus rapide), INTER_CUBIC (plus lent, meilleure qualité)
        # Choix : INTER_AREA pour qualité sur réduction
        resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Inverser si nécessaire (pour les images avec fond blanc)
        # On suppose que les chiffres sont plus sombres que le fond
        # resized.mean() : moyenne des pixels (0-255)
        # > 127 : si moyenne > 127, fond probablement blanc (inverser)
        # Pourquoi 127 ? Milieu de 0-255 (128 serait plus exact, mais 127 fonctionne)
        if resized.mean() > 127:
            # 255 - resized : inverse (fond blanc → fond noir)
            # Pourquoi inverser ? Les modèles MNIST sont entraînés sur fond noir
            resized = 255 - resized
        
        # Normaliser entre 0 et 1
        # .astype(np.float32) : convertit en float32 (nécessaire pour division)
        # / 255.0 : normalise 0-255 → 0.0-1.0
        # Pourquoi float32 ? Précision suffisante, moins de mémoire que float64
        normalized = resized.astype(np.float32) / 255.0
        
        # Aplatir en tableau 1D
        # .flatten() : aplatit 2D (28, 28) → 1D (784,)
        # Pourquoi aplatir ? Format attendu par les modèles (features 1D)
        flattened = normalized.flatten()
        
        return flattened
        
    except Exception as e:
        # Convertit toute exception en ValueError avec message clair
        # Pourquoi ValueError ? Erreur de valeur (image invalide)
        # str(e) : convertit l'exception en string pour le message
        raise ValueError(f"Erreur lors du traitement de l'image: {str(e)}")

@app.get("/", tags=["Général"])
async def root():
    """
    Endpoint racine - redirige vers l'interface web
    
    GET / : Point d'entrée de l'API
    - Si index.html existe : retourne l'interface web
    - Sinon : retourne JSON avec informations sur l'API
    
    Pourquoi cet endpoint ?
    - Point d'entrée naturel (http://localhost:8000/)
    - Redirige vers l'interface web si disponible
    - Alternative : Toujours retourner JSON, mais interface web est plus user-friendly
    """
    # Construit le chemin vers index.html
    index_path = os.path.join(static_dir, "index.html")
    # Vérifie si le fichier existe
    if os.path.exists(index_path):
        # FileResponse : retourne le fichier HTML
        # FastAPI détecte automatiquement le type MIME (text/html)
        return FileResponse(index_path)
    # Si index.html n'existe pas, retourne JSON avec infos API
    return {
        "message": "API de Reconnaissance de Chiffres Manuscrits",
        "version": "1.0.0",
        "endpoints": {
            "/static/index.html": "Interface web",
            "/health": "Vérifier l'état de l'API",
            "/predict": "Prédire un chiffre depuis un tableau JSON",
            "/predict/image": "Prédire un chiffre depuis une image uploadée",
            "/docs": "Documentation interactive (Swagger UI)",
            "/redoc": "Documentation alternative (ReDoc)"
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["Général"])
async def health_check():
    """
    Vérifie l'état de santé de l'API et des modèles
    
    GET /health : Health check endpoint
    - Utilisé par les systèmes de monitoring
    - Retourne l'état des modèles et du scaler
    
    Returns:
        HealthResponse : {
            "status": "healthy" ou "degraded",
            "models_loaded": ["tensorflow", "random_forest", ...],
            "scaler_loaded": true/false
        }
    
    Pourquoi cet endpoint ?
    - Standard pour APIs (health checks)
    - Utile pour monitoring et load balancers
    - Permet de vérifier que l'API est prête
    """
    # Retourne un HealthResponse avec l'état actuel
    return HealthResponse(
        # status : "healthy" si modèles ET scaler chargés, sinon "degraded"
        # models_cache and scaler_cache : True si les deux existent
        status="healthy" if models_cache and scaler_cache else "degraded",
        # models_loaded : liste des noms de modèles chargés
        # list() : convertit les clés du dict en liste
        models_loaded=list(models_cache.keys()),
        # scaler_loaded : True si scaler chargé, False sinon
        # is not None : comparaison d'identité (recommandé pour None)
        scaler_loaded=scaler_cache is not None
    )

@app.post("/predict", response_model=DigitPredictionResponse, tags=["Prédiction"])
async def predict_digit(request: DigitPredictionRequest):
    """
    Prédit un chiffre manuscrit à partir d'une image 28x28 pixels
    
    POST /predict : Prédiction depuis tableau JSON
    
    Cette fonction :
    1. Valide les données d'entrée (Pydantic)
    2. Vérifie que les modèles sont chargés
    3. Vérifie que le modèle demandé existe
    4. Normalise les données
    5. Applique le scaler
    6. Fait la prédiction
    7. Retourne les résultats
    
    Args (via request body JSON):
        - image: List[float] - 784 valeurs (28x28 pixels) normalisées 0-1
        - model_name: str - Nom du modèle (défaut: "tensorflow")
    
    Returns:
        DigitPredictionResponse : {
            "predicted_digit": 5,
            "confidence": 0.95,
            "model_used": "tensorflow",
            "probabilities": [0.01, 0.02, ..., 0.95, ...]
        }
    
    Pourquoi cet endpoint ?
    - Permet prédiction depuis code (sans upload fichier)
    - Utile pour intégration programmatique
    - Alternative : Seulement /predict/image, mais JSON est plus flexible
    """
    # Accède aux variables globales
    global models_cache, scaler_cache
    
    # Vérifier que les modèles sont chargés
    # if not models_cache : vérifie si le dict est vide
    if not models_cache:
        # HTTPException : erreur HTTP standardisée
        # status_code=503 : Service Unavailable (service pas encore prêt)
        # Pourquoi 503 ? Les modèles ne sont pas encore chargés (temporaire)
        raise HTTPException(
            status_code=503,
            detail="Les modèles ne sont pas encore chargés. Veuillez réessayer dans quelques instants."
        )
    
    # Vérifier que le modèle demandé existe
    # .lower() : normalise en minuscules (flexibilité utilisateur)
    model_name = request.model_name.lower()
    # Vérifie si le modèle existe dans le cache
    if model_name not in models_cache:
        # Liste les modèles disponibles pour le message d'erreur
        available_models = list(models_cache.keys())
        # HTTPException : erreur client (400 Bad Request)
        # Pourquoi 400 ? Le client a demandé un modèle invalide
        raise HTTPException(
            status_code=400,
            detail=f"Modèle '{model_name}' non disponible. Modèles disponibles: {available_models}"
        )
    
    # Bloc try/except pour gérer les erreurs de prédiction
    try:
        # Convertir l'image en numpy array
        # np.array() : convertit la liste Python en array numpy
        # dtype=np.float32 : type float32 (précision suffisante)
        image_array = np.array(request.image, dtype=np.float32)
        
        # Vérifier la forme
        # .shape : dimensions de l'array
        # (784,) : tuple avec une dimension de taille 784
        if image_array.shape != (784,):
            # Erreur 400 : données invalides
            raise HTTPException(
                status_code=400,
                detail=f"L'image doit avoir exactement 784 valeurs (28x28), reçu: {image_array.shape}"
            )
        
        # Normaliser si nécessaire (s'assurer que les valeurs sont entre 0 et 1)
        # .max() : valeur maximale de l'array
        # > 1.0 : si max > 1, valeurs probablement en 0-255
        if image_array.max() > 1.0:
            # Divise par 255 pour normaliser 0-255 → 0-1
            image_array = image_array / 255.0
        
        # Reshaper pour le modèle (1, 784)
        # .reshape(1, -1) : ajoute une dimension batch
        # (784,) → (1, 784) : 1 échantillon, 784 features
        # Pourquoi batch ? Les modèles attendent shape (n_samples, n_features)
        # -1 : dimension automatique (calcule 784)
        image_reshaped = image_array.reshape(1, -1)
        
        # Appliquer le scaler si disponible
        # scaler_cache : StandardScaler chargé au startup
        if scaler_cache is not None:
            # .transform() : applique la normalisation (moyenne=0, std=1)
            # Utilise les paramètres calculés sur les données d'entraînement
            image_scaled = scaler_cache.transform(image_reshaped)
        else:
            # Pas de scaler : utilise les données telles quelles
            image_scaled = image_reshaped
        
        # Obtenir le modèle depuis le cache
        # models_cache[model_name] : accès O(1) au modèle
        model = models_cache[model_name]
        
        # Faire la prédiction avec confiance
        # predict_with_confidence() : fonction unifiée qui gère scikit-learn et TensorFlow
        # Retourne : (predictions, confidences)
        # predictions : array des classes prédites
        # confidences : array des scores de confiance
        predictions, confidences = predict_with_confidence(model, image_scaled)
        
        # Extraire les valeurs pour un seul échantillon
        # [0] : premier (et seul) échantillon
        # int() : convertit en entier Python (pas numpy)
        predicted_digit = int(predictions[0])
        # float() : convertit en float Python (pour JSON)
        confidence = float(confidences[0])
        
        # Obtenir les probabilités complètes si possible
        # None par défaut (si modèle ne fournit pas de probas)
        probabilities = None
        # hasattr() : vérifie si le modèle a la méthode
        if hasattr(model, 'predict_proba'):
            # Modèle scikit-learn
            # .predict_proba() : retourne probabilités pour chaque classe
            # [0] : premier échantillon
            # Shape : (10,) - une probabilité par chiffre 0-9
            proba = model.predict_proba(image_scaled)[0]
            # Convertit en liste de floats Python (pour JSON)
            probabilities = [float(p) for p in proba]
        elif hasattr(model, 'predict'):
            # Modèle TensorFlow
            # .predict() : retourne probabilités (softmax output)
            # verbose=0 : pas d'affichage
            # [0] : premier échantillon
            proba = model.predict(image_scaled, verbose=0)[0]
            probabilities = [float(p) for p in proba]
        
        # Retourne la réponse avec tous les résultats
        return DigitPredictionResponse(
            predicted_digit=predicted_digit,
            confidence=confidence,
            model_used=model_name,
            probabilities=probabilities
        )
        
    except HTTPException:
        # Re-lève les HTTPException (ne pas les convertir)
        # Pourquoi ? On veut garder le status_code et detail originaux
        raise
    except Exception as e:
        # Convertit toutes les autres exceptions en erreur serveur (500)
        # Pourquoi 500 ? Erreur interne du serveur (bug, pas faute du client)
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction: {str(e)}"
        )

@app.post("/predict/image", response_model=DigitPredictionResponse, tags=["Prédiction"])
async def predict_from_image(
    file: UploadFile = File(..., description="Image à analyser"),
    model_name: str = "tensorflow"
):
    """
    Prédit un chiffre manuscrit à partir d'une image uploadée
    
    POST /predict/image : Prédiction depuis fichier image uploadé
    
    Cette fonction :
    1. Reçoit un fichier image (multipart/form-data)
    2. Lit les bytes de l'image
    3. Prétraite l'image (redimensionne, normalise)
    4. Fait la prédiction
    5. Retourne les résultats
    
    Args (via form data):
        - file: UploadFile - Fichier image (JPG, PNG, etc.)
        - model_name: str - Nom du modèle (query parameter, défaut: "tensorflow")
    
    Returns:
        DigitPredictionResponse : Même format que /predict
    
    Pourquoi cet endpoint ?
    - Plus user-friendly (upload fichier directement)
    - Utilisé par l'interface web
    - Alternative : Seulement /predict avec JSON, mais upload fichier est plus intuitif
    """
    global models_cache, scaler_cache
    
    # Vérifications identiques à /predict
    if not models_cache:
        raise HTTPException(
            status_code=503,
            detail="Les modèles ne sont pas encore chargés. Veuillez réessayer dans quelques instants."
        )
    
    model_name = model_name.lower()
    if model_name not in models_cache:
        available_models = list(models_cache.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Modèle '{model_name}' non disponible. Modèles disponibles: {available_models}"
        )
    
    try:
        # Lire le contenu du fichier
        # await file.read() : lit les bytes du fichier uploadé
        # await : nécessaire car UploadFile est async
        # Pourquoi async ? Permet de gérer plusieurs uploads simultanément
        image_bytes = await file.read()
        
        # Vérifier que le fichier n'est pas vide
        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Le fichier image est vide"
            )
        
        # Prétraiter l'image
        # preprocess_image() : convertit bytes → array 784 valeurs normalisées
        image_array = preprocess_image(image_bytes)
        
        # Vérifier la forme (doit être (784,))
        if image_array.shape != (784,):
            raise HTTPException(
                status_code=400,
                detail=f"Erreur lors du traitement de l'image. Forme attendue: (784,), reçu: {image_array.shape}"
            )
        
        # Reshaper pour le modèle (identique à /predict)
        image_reshaped = image_array.reshape(1, -1)
        
        # Appliquer le scaler (identique à /predict)
        if scaler_cache is not None:
            image_scaled = scaler_cache.transform(image_reshaped)
        else:
            image_scaled = image_reshaped
        
        # Obtenir le modèle et faire la prédiction (identique à /predict)
        model = models_cache[model_name]
        predictions, confidences = predict_with_confidence(model, image_scaled)
        
        predicted_digit = int(predictions[0])
        confidence = float(confidences[0])
        
        # Obtenir les probabilités (identique à /predict)
        probabilities = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(image_scaled)[0]
            probabilities = [float(p) for p in proba]
        elif hasattr(model, 'predict'):
            proba = model.predict(image_scaled, verbose=0)[0]
            probabilities = [float(p) for p in proba]
        
        return DigitPredictionResponse(
            predicted_digit=predicted_digit,
            confidence=confidence,
            model_used=model_name,
            probabilities=probabilities
        )
        
    except HTTPException:
        # Re-lève les HTTPException
        raise
    except ValueError as e:
        # ValueError : erreur de preprocessing (image invalide)
        # Convertit en HTTPException 400 (Bad Request)
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
    except Exception as e:
        # Autres erreurs : erreur serveur (500)
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction: {str(e)}"
        )

@app.post("/predict/batch", tags=["Prédiction"])
async def predict_batch(images: List[List[float]], model_name: str = "tensorflow"):
    """
    Prédit plusieurs chiffres en une seule requête
    
    POST /predict/batch : Prédiction batch (plusieurs images)
    
    Cette fonction permet de prédire plusieurs images en une seule requête,
    ce qui est plus efficace que plusieurs requêtes séparées.
    
    Args (via request body JSON):
        - images: List[List[float]] - Liste de tableaux de 784 valeurs chacun
        - model_name: str - Nom du modèle (query parameter)
    
    Returns:
        dict : {
            "predictions": [
                {"predicted_digit": 5, "confidence": 0.95, "model_used": "tensorflow"},
                {"predicted_digit": 3, "confidence": 0.87, "model_used": "tensorflow"},
                ...
            ]
        }
    
    Pourquoi cet endpoint ?
    - Plus efficace pour traiter plusieurs images
    - Réduit la latence réseau (une requête au lieu de N)
    - Alternative : Plusieurs appels à /predict, mais batch est plus efficace
    """
    global models_cache, scaler_cache
    
    # Vérifications standard
    if not models_cache:
        raise HTTPException(
            status_code=503,
            detail="Les modèles ne sont pas encore chargés."
        )
    
    model_name = model_name.lower()
    if model_name not in models_cache:
        raise HTTPException(
            status_code=400,
            detail=f"Modèle '{model_name}' non disponible."
        )
    
    try:
        # Convertir en numpy array
        # np.array() : convertit liste de listes en array 2D
        # dtype=np.float32 : type float32
        # Shape attendu : (n_images, 784)
        images_array = np.array(images, dtype=np.float32)
        
        # Vérifier que chaque image a 784 valeurs
        # .shape[1] : deuxième dimension (nombre de features)
        if images_array.shape[1] != 784:
            raise HTTPException(
                status_code=400,
                detail="Chaque image doit avoir 784 valeurs."
            )
        
        # Normaliser si nécessaire (identique à /predict)
        if images_array.max() > 1.0:
            images_array = images_array / 255.0
        
        # Appliquer le scaler (identique à /predict)
        if scaler_cache is not None:
            images_scaled = scaler_cache.transform(images_array)
        else:
            images_scaled = images_array
        
        # Prédictions batch
        # Le modèle peut traiter plusieurs échantillons en une fois
        model = models_cache[model_name]
        predictions, confidences = predict_with_confidence(model, images_scaled)
        
        # Construire la liste de résultats
        results = []
        # Itère sur chaque prédiction
        for i in range(len(predictions)):
            # Ajoute un dictionnaire pour chaque image
            results.append({
                "predicted_digit": int(predictions[i]),
                "confidence": float(confidences[i]),
                "model_used": model_name
            })
        
        # Retourne un dict avec la liste de prédictions
        return {"predictions": results}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors des prédictions: {str(e)}"
        )

def run_server(host: str = "0.0.0.0", port: int = 8000):
    """
    Lance le serveur FastAPI
    
    Cette fonction configure et démarre le serveur uvicorn.
    
    Args:
        host : Adresse IP d'écoute
            "0.0.0.0" : toutes les interfaces (accessible depuis l'extérieur)
            "127.0.0.1" : seulement localhost (plus sécurisé)
        port : Port d'écoute (8000 par défaut)
    
    Pourquoi uvicorn ?
    - Serveur ASGI standard pour FastAPI
    - Supporte async nativement
    - Performant et stable
    - Alternative : Hypercorn, mais uvicorn est le standard
    
    Note : Cette fonction bloque (tourne indéfiniment jusqu'à interruption)
    """
    # Affiche les informations de démarrage
    print("\n" + "="*60)
    print("DEMARRAGE DU SERVEUR FASTAPI")
    print("="*60)
    # Affiche l'URL d'accès
    print(f"Le serveur sera accessible à: http://{host}:{port}")
    # Affiche les URLs de documentation
    print(f"Documentation interactive: http://{host}:{port}/docs")
    print(f"Documentation alternative: http://{host}:{port}/redoc")
    print("="*60 + "\n")
    
    # uvicorn.run() : démarre le serveur
    # app : instance FastAPI à servir
    # host : adresse d'écoute
    # port : port d'écoute
    # log_level="info" : niveau de logging (info = messages importants)
    # Alternative : "debug" (plus verbeux), "warning" (moins verbeux)
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )

# Point d'entrée si exécuté directement
if __name__ == "__main__":
    # Lance le serveur avec paramètres par défaut
    run_server()
