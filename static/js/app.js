// Application JavaScript pour la reconnaissance de chiffres manuscrits

const API_BASE_URL = 'http://localhost:8000';

// Éléments DOM
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const imagePreview = document.getElementById('imagePreview');
const previewImage = document.getElementById('previewImage');
const removeImageBtn = document.getElementById('removeImage');
const predictBtn = document.getElementById('predictBtn');
const modelSelect = document.getElementById('modelSelect');
const resultsSection = document.getElementById('resultsSection');
const loading = document.getElementById('loading');
const errorMessage = document.getElementById('errorMessage');
const predictedDigit = document.getElementById('predictedDigit');
const confidence = document.getElementById('confidence');
const modelUsed = document.getElementById('modelUsed');
const chartContainer = document.getElementById('chartContainer');

// Gestion du drag & drop
uploadArea.addEventListener('click', () => fileInput.click());
uploadArea.addEventListener('dragover', handleDragOver);
uploadArea.addEventListener('dragleave', handleDragLeave);
uploadArea.addEventListener('drop', handleDrop);

fileInput.addEventListener('change', (e) => handleFileSelect(e.target.files[0]));

removeImageBtn.addEventListener('click', () => {
    imagePreview.style.display = 'none';
    fileInput.value = '';
    predictBtn.disabled = true;
    resultsSection.style.display = 'none';
});

predictBtn.addEventListener('click', handlePredict);

function handleDragOver(e) {
    e.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFileSelect(file);
    } else {
        showError('Veuillez sélectionner un fichier image valide.');
    }
}

function handleFileSelect(file) {
    if (!file || !file.type.startsWith('image/')) {
        showError('Veuillez sélectionner un fichier image valide.');
        return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        imagePreview.style.display = 'block';
        predictBtn.disabled = false;
        hideError();
        resultsSection.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

async function handlePredict() {
    if (!fileInput.files[0]) {
        showError('Veuillez sélectionner une image d\'abord.');
        return;
    }

    // Afficher le chargement
    loading.style.display = 'block';
    resultsSection.style.display = 'none';
    hideError();
    predictBtn.disabled = true;

    try {
        // Créer FormData pour l'upload du fichier
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        formData.append('model_name', modelSelect.value);
        
        // Faire la requête à l'API
        const response = await fetch(`${API_BASE_URL}/predict/image`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Erreur lors de la prédiction');
        }

        const result = await response.json();
        displayResults(result);

    } catch (error) {
        showError(`Erreur : ${error.message}`);
    } finally {
        loading.style.display = 'none';
        predictBtn.disabled = false;
    }
}

// La fonction processImage n'est plus nécessaire car le serveur traite l'image
// Mais on la garde pour l'affichage de l'aperçu (déjà géré par handleFileSelect)

function displayResults(result) {
    // Afficher le chiffre prédit
    predictedDigit.textContent = result.predicted_digit;
    confidence.textContent = `Confiance : ${(result.confidence * 100).toFixed(2)}%`;
    modelUsed.textContent = result.model_used;

    // Afficher le graphique des probabilités
    if (result.probabilities) {
        displayProbabilitiesChart(result.probabilities);
    }

    resultsSection.style.display = 'block';
}

function displayProbabilitiesChart(probabilities) {
    chartContainer.innerHTML = '';
    
    const maxProb = Math.max(...probabilities);
    
    probabilities.forEach((prob, index) => {
        const bar = document.createElement('div');
        bar.className = 'probability-bar';
        
        const label = document.createElement('div');
        label.className = 'probability-label';
        label.textContent = index;
        
        const valueContainer = document.createElement('div');
        valueContainer.className = 'probability-value';
        
        const fill = document.createElement('div');
        fill.className = 'probability-fill';
        fill.style.height = `${(prob / maxProb) * 100}%`;
        
        // Mettre en évidence la prédiction
        if (index === parseInt(predictedDigit.textContent)) {
            fill.style.background = 'linear-gradient(to top, #4caf50, #8bc34a)';
            label.style.color = '#4caf50';
            label.style.fontWeight = 'bold';
        }
        
        const percent = document.createElement('div');
        percent.className = 'probability-percent';
        percent.textContent = `${(prob * 100).toFixed(1)}%`;
        
        valueContainer.appendChild(fill);
        bar.appendChild(label);
        bar.appendChild(valueContainer);
        bar.appendChild(percent);
        
        chartContainer.appendChild(bar);
    });
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = 'block';
}

function hideError() {
    errorMessage.style.display = 'none';
}

// Vérifier la santé de l'API au chargement
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (!response.ok) {
            showError('L\'API n\'est pas disponible. Assurez-vous que le serveur est démarré.');
        }
    } catch (error) {
        showError('Impossible de se connecter à l\'API. Assurez-vous que le serveur est démarré sur le port 8000.');
    }
});

