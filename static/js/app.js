// Application JavaScript moderne pour la reconnaissance de chiffres manuscrits

const API_BASE_URL = window.location.origin;

// Éléments DOM
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const imagePreview = document.getElementById('imagePreview');
const previewImage = document.getElementById('previewImage');
const removeImageBtn = document.getElementById('removeImage');
const predictBtn = document.getElementById('predictBtn');
const modelCards = document.querySelectorAll('.model-card');
const resultsSection = document.getElementById('resultsSection');
const loading = document.getElementById('loading');
const errorMessage = document.getElementById('errorMessage');
const errorText = errorMessage.querySelector('.error-text');
const predictedDigit = document.getElementById('predictedDigit');
const confidence = document.getElementById('confidence');
const modelUsed = document.getElementById('modelUsed');
const chartContainer = document.getElementById('chartContainer');

let selectedModel = 'tensorflow';

// Initialisation
init();

function init() {
    setupEventListeners();
    checkAPIHealth();
}

function setupEventListeners() {
    // Upload area
    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);
    
    // File input
    fileInput.addEventListener('change', (e) => handleFileSelect(e.target.files[0]));
    
    // Remove image
    removeImageBtn.addEventListener('click', removeImage);
    
    // Predict button
    predictBtn.addEventListener('click', handlePredict);
    
    // Model selection
    modelCards.forEach(card => {
        card.addEventListener('click', () => {
            const model = card.dataset.model;
            selectModel(model);
        });
    });
}

// Gestion du drag & drop
function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    uploadArea.classList.remove('dragover');
}

function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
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
        
        // Animation
        imagePreview.style.animation = 'none';
        setTimeout(() => {
            imagePreview.style.animation = 'slideUp 0.4s ease';
        }, 10);
    };
    reader.readAsDataURL(file);
}

function removeImage() {
    imagePreview.style.display = 'none';
    fileInput.value = '';
    predictBtn.disabled = true;
    resultsSection.style.display = 'none';
    hideError();
}

// Sélection du modèle
function selectModel(model) {
    selectedModel = model;
    
    // Mettre à jour l'UI
    modelCards.forEach(card => {
        const radio = card.querySelector('input[type="radio"]');
        if (card.dataset.model === model) {
            radio.checked = true;
            card.classList.add('selected');
        } else {
            radio.checked = false;
            card.classList.remove('selected');
        }
    });
}

// Prédiction
async function handlePredict() {
    if (!fileInput.files[0]) {
        showError('Veuillez sélectionner une image d\'abord.');
        return;
    }

    // Afficher le chargement
    showLoading();
    resultsSection.style.display = 'none';
    hideError();
    predictBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        formData.append('model_name', selectedModel);
        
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
        hideLoading();
        predictBtn.disabled = false;
    }
}

// Affichage des résultats
function displayResults(result) {
    // Animer le chiffre prédit
    predictedDigit.textContent = result.predicted_digit;
    predictedDigit.style.animation = 'none';
    setTimeout(() => {
        predictedDigit.style.animation = 'scaleIn 0.5s ease';
    }, 10);
    
    // Afficher la confiance
    const confidencePercent = (result.confidence * 100).toFixed(1);
    confidence.textContent = `${confidencePercent}%`;
    
    // Afficher le modèle utilisé
    const modelNames = {
        'tensorflow': 'TensorFlow',
        'logistic_regression': 'Logistic Regression',
        'random_forest': 'Random Forest',
        'svm': 'SVM'
    };
    modelUsed.textContent = modelNames[result.model_used] || result.model_used;

    // Afficher le graphique des probabilités
    if (result.probabilities) {
        displayProbabilitiesChart(result.probabilities, result.predicted_digit);
    }

    // Afficher la section résultats avec animation
    resultsSection.style.display = 'block';
    resultsSection.style.animation = 'none';
    setTimeout(() => {
        resultsSection.style.animation = 'slideUp 0.5s ease';
    }, 10);
}

// Graphique des probabilités
function displayProbabilitiesChart(probabilities, predictedDigit) {
    chartContainer.innerHTML = '';
    
    const maxProb = Math.max(...probabilities);
    
    probabilities.forEach((prob, index) => {
        const bar = document.createElement('div');
        bar.className = 'probability-bar';
        
        if (index === parseInt(predictedDigit)) {
            bar.classList.add('highlighted');
        }
        
        const label = document.createElement('div');
        label.className = 'probability-label';
        label.textContent = index;
        
        const valueContainer = document.createElement('div');
        valueContainer.className = 'probability-value';
        
        const fill = document.createElement('div');
        fill.className = 'probability-fill';
        
        // Animer la hauteur
        setTimeout(() => {
            fill.style.height = `${(prob / maxProb) * 100}%`;
        }, index * 30);
        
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

// Gestion du chargement
function showLoading() {
    loading.style.display = 'flex';
}

function hideLoading() {
    loading.style.display = 'none';
}

// Gestion des erreurs
function showError(message) {
    errorText.textContent = message;
    errorMessage.style.display = 'flex';
    errorMessage.style.animation = 'none';
    setTimeout(() => {
        errorMessage.style.animation = 'slideInRight 0.3s ease';
    }, 10);
}

function hideError() {
    errorMessage.style.display = 'none';
}

// Vérification de la santé de l'API
async function checkAPIHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (!response.ok) {
            showError('L\'API n\'est pas disponible. Assurez-vous que le serveur est démarré.');
        }
    } catch (error) {
        // Ne pas afficher d'erreur au chargement si l'API n'est pas disponible
        // L'utilisateur verra l'erreur s'il essaie de faire une prédiction
        console.log('API non disponible:', error.message);
    }
}

// Fermeture automatique des erreurs après 5 secondes
let errorTimeout;
const originalShowError = showError;
showError = function(message) {
    originalShowError(message);
    clearTimeout(errorTimeout);
    errorTimeout = setTimeout(() => {
        hideError();
    }, 5000);
};
