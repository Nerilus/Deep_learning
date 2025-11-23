# Dockerfile pour l'application de reconnaissance de chiffres manuscrits
FROM python:3.11-slim

# Définir le répertoire de travail
WORKDIR /app

# Installer les dépendances système nécessaires pour OpenCV et autres
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copier le fichier requirements.txt
COPY requirements.txt .

# Installer les dépendances Python
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copier tout le code de l'application
COPY . .

# Créer les dossiers nécessaires s'ils n'existent pas
RUN mkdir -p static/uploads static/css static/js models dataset plots

# Exposer le port 8000 pour FastAPI
EXPOSE 8000

# Commande par défaut : lancer le serveur API
CMD ["python", "main.py"]

