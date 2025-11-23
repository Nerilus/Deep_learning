"""
Serveur FastAPI pour la reconnaissance de chiffres manuscrits
Charge les modèles pré-entraînés et expose des endpoints pour les prédictions
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np
import cv2
import uvicorn
import os
from PIL import Image
import io
from load_models import load_models
from model_utils import predict_with_confidence

# Créer l'application FastAPI
app = FastAPI(
    title="API de Reconnaissance de Chiffres Manuscrits",
    description="API pour prédire des chiffres manuscrits à partir d'images 28x28 pixels",
    version="1.0.0"
)

# Servir les fichiers statiques
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Configuration CORS pour permettre les requêtes depuis n'importe quelle origine
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales pour stocker les modèles chargés
models_cache = {}
scaler_cache = None

# Modèles Pydantic pour la validation des données
class DigitPredictionRequest(BaseModel):
    """Requête pour une prédiction de chiffre"""
    image: List[float] = Field(
        ..., 
        description="Image aplatie en tableau 1D de 784 valeurs (28x28 pixels)",
        min_length=784,
        max_length=784
    )
    model_name: Optional[str] = Field(
        default="tensorflow",
        description="Nom du modèle à utiliser: 'logistic_regression', 'random_forest', 'svm', ou 'tensorflow'"
    )

class DigitPredictionResponse(BaseModel):
    """Réponse avec la prédiction"""
    predicted_digit: int = Field(..., description="Chiffre prédit (0-9)")
    confidence: float = Field(..., description="Score de confiance (0-1)")
    model_used: str = Field(..., description="Modèle utilisé pour la prédiction")
    probabilities: Optional[List[float]] = Field(None, description="Probabilités pour chaque chiffre (0-9)")

class HealthResponse(BaseModel):
    """Réponse de santé de l'API"""
    status: str
    models_loaded: List[str]
    scaler_loaded: bool

@app.on_event("startup")
async def startup_event():
    """Charge les modèles au démarrage du serveur"""
    global models_cache, scaler_cache
    print("="*60)
    print("CHARGEMENT DES MODELES POUR L'API")
    print("="*60)
    
    try:
        all_models = load_models()
        
        # Séparer les modèles du scaler
        scaler_cache = all_models.pop('scaler', None)
        
        if scaler_cache is None:
            print("[ATTENTION] Scaler non trouvé, les prédictions peuvent être incorrectes")
        
        models_cache = all_models
        
        if not models_cache:
            raise ValueError("Aucun modèle n'a été chargé")
        
        print(f"\n[OK] {len(models_cache)} modèle(s) chargé(s): {list(models_cache.keys())}")
        print("[OK] Serveur API prêt à recevoir des requêtes")
        print("="*60)
        
    except Exception as e:
        print(f"[ERREUR] Impossible de charger les modèles: {e}")
        raise

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Prétraite une image pour la convertir en format 28x28 pixels normalisé
    
    Args:
        image_bytes: Bytes de l'image à traiter
        
    Returns:
        Array numpy de 784 valeurs (28x28) normalisées entre 0 et 1
    """
    try:
        # Charger l'image depuis les bytes
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            # Essayer avec PIL si OpenCV échoue
            pil_image = Image.open(io.BytesIO(image_bytes))
            image = np.array(pil_image.convert('RGB'))
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Convertir en niveaux de gris
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Redimensionner à 28x28
        resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Inverser si nécessaire (pour les images avec fond blanc)
        # On suppose que les chiffres sont plus sombres que le fond
        if resized.mean() > 127:
            resized = 255 - resized
        
        # Normaliser entre 0 et 1
        normalized = resized.astype(np.float32) / 255.0
        
        # Aplatir en tableau 1D
        flattened = normalized.flatten()
        
        return flattened
        
    except Exception as e:
        raise ValueError(f"Erreur lors du traitement de l'image: {str(e)}")

@app.get("/", tags=["Général"])
async def root():
    """Endpoint racine - redirige vers l'interface web"""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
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
    """Vérifie l'état de santé de l'API et des modèles"""
    return HealthResponse(
        status="healthy" if models_cache and scaler_cache else "degraded",
        models_loaded=list(models_cache.keys()),
        scaler_loaded=scaler_cache is not None
    )

@app.post("/predict", response_model=DigitPredictionResponse, tags=["Prédiction"])
async def predict_digit(request: DigitPredictionRequest):
    """
    Prédit un chiffre manuscrit à partir d'une image 28x28 pixels
    
    - **image**: Tableau de 784 valeurs (28x28 pixels) normalisées entre 0 et 1
    - **model_name**: Nom du modèle à utiliser (par défaut: tensorflow)
    """
    global models_cache, scaler_cache
    
    # Vérifier que les modèles sont chargés
    if not models_cache:
        raise HTTPException(
            status_code=503,
            detail="Les modèles ne sont pas encore chargés. Veuillez réessayer dans quelques instants."
        )
    
    # Vérifier que le modèle demandé existe
    model_name = request.model_name.lower()
    if model_name not in models_cache:
        available_models = list(models_cache.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Modèle '{model_name}' non disponible. Modèles disponibles: {available_models}"
        )
    
    try:
        # Convertir l'image en numpy array
        image_array = np.array(request.image, dtype=np.float32)
        
        # Vérifier la forme
        if image_array.shape != (784,):
            raise HTTPException(
                status_code=400,
                detail=f"L'image doit avoir exactement 784 valeurs (28x28), reçu: {image_array.shape}"
            )
        
        # Normaliser si nécessaire (s'assurer que les valeurs sont entre 0 et 1)
        if image_array.max() > 1.0:
            image_array = image_array / 255.0
        
        # Reshaper pour le modèle (1, 784)
        image_reshaped = image_array.reshape(1, -1)
        
        # Appliquer le scaler si disponible
        if scaler_cache is not None:
            image_scaled = scaler_cache.transform(image_reshaped)
        else:
            image_scaled = image_reshaped
        
        # Obtenir le modèle
        model = models_cache[model_name]
        
        # Faire la prédiction avec confiance
        predictions, confidences = predict_with_confidence(model, image_scaled)
        
        predicted_digit = int(predictions[0])
        confidence = float(confidences[0])
        
        # Obtenir les probabilités complètes si possible
        probabilities = None
        if hasattr(model, 'predict_proba'):
            # Modèle scikit-learn
            proba = model.predict_proba(image_scaled)[0]
            probabilities = [float(p) for p in proba]
        elif hasattr(model, 'predict'):
            # Modèle TensorFlow
            proba = model.predict(image_scaled, verbose=0)[0]
            probabilities = [float(p) for p in proba]
        
        return DigitPredictionResponse(
            predicted_digit=predicted_digit,
            confidence=confidence,
            model_used=model_name,
            probabilities=probabilities
        )
        
    except HTTPException:
        raise
    except Exception as e:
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
    
    - **file**: Fichier image (JPG, PNG, etc.)
    - **model_name**: Nom du modèle à utiliser (par défaut: tensorflow)
    """
    global models_cache, scaler_cache
    
    # Vérifier que les modèles sont chargés
    if not models_cache:
        raise HTTPException(
            status_code=503,
            detail="Les modèles ne sont pas encore chargés. Veuillez réessayer dans quelques instants."
        )
    
    # Vérifier que le modèle demandé existe
    model_name = model_name.lower()
    if model_name not in models_cache:
        available_models = list(models_cache.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Modèle '{model_name}' non disponible. Modèles disponibles: {available_models}"
        )
    
    try:
        # Lire le contenu du fichier
        image_bytes = await file.read()
        
        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Le fichier image est vide"
            )
        
        # Prétraiter l'image
        image_array = preprocess_image(image_bytes)
        
        # Vérifier la forme
        if image_array.shape != (784,):
            raise HTTPException(
                status_code=400,
                detail=f"Erreur lors du traitement de l'image. Forme attendue: (784,), reçu: {image_array.shape}"
            )
        
        # Reshaper pour le modèle (1, 784)
        image_reshaped = image_array.reshape(1, -1)
        
        # Appliquer le scaler si disponible
        if scaler_cache is not None:
            image_scaled = scaler_cache.transform(image_reshaped)
        else:
            image_scaled = image_reshaped
        
        # Obtenir le modèle
        model = models_cache[model_name]
        
        # Faire la prédiction avec confiance
        predictions, confidences = predict_with_confidence(model, image_scaled)
        
        predicted_digit = int(predictions[0])
        confidence = float(confidences[0])
        
        # Obtenir les probabilités complètes si possible
        probabilities = None
        if hasattr(model, 'predict_proba'):
            # Modèle scikit-learn
            proba = model.predict_proba(image_scaled)[0]
            probabilities = [float(p) for p in proba]
        elif hasattr(model, 'predict'):
            # Modèle TensorFlow
            proba = model.predict(image_scaled, verbose=0)[0]
            probabilities = [float(p) for p in proba]
        
        return DigitPredictionResponse(
            predicted_digit=predicted_digit,
            confidence=confidence,
            model_used=model_name,
            probabilities=probabilities
        )
        
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction: {str(e)}"
        )

@app.post("/predict/batch", tags=["Prédiction"])
async def predict_batch(images: List[List[float]], model_name: str = "tensorflow"):
    """
    Prédit plusieurs chiffres en une seule requête
    
    - **images**: Liste de tableaux de 784 valeurs chacun
    - **model_name**: Nom du modèle à utiliser
    """
    global models_cache, scaler_cache
    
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
        images_array = np.array(images, dtype=np.float32)
        
        if images_array.shape[1] != 784:
            raise HTTPException(
                status_code=400,
                detail="Chaque image doit avoir 784 valeurs."
            )
        
        # Normaliser si nécessaire
        if images_array.max() > 1.0:
            images_array = images_array / 255.0
        
        # Appliquer le scaler
        if scaler_cache is not None:
            images_scaled = scaler_cache.transform(images_array)
        else:
            images_scaled = images_array
        
        # Prédictions
        model = models_cache[model_name]
        predictions, confidences = predict_with_confidence(model, images_scaled)
        
        results = []
        for i in range(len(predictions)):
            results.append({
                "predicted_digit": int(predictions[i]),
                "confidence": float(confidences[i]),
                "model_used": model_name
            })
        
        return {"predictions": results}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors des prédictions: {str(e)}"
        )

def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Lance le serveur FastAPI"""
    print("\n" + "="*60)
    print("DEMARRAGE DU SERVEUR FASTAPI")
    print("="*60)
    print(f"Le serveur sera accessible à: http://{host}:{port}")
    print(f"Documentation interactive: http://{host}:{port}/docs")
    print(f"Documentation alternative: http://{host}:{port}/redoc")
    print("="*60 + "\n")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )

if __name__ == "__main__":
    run_server()

