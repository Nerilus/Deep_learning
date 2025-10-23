# 🧹 **COMMANDES GIT POUR NETTOYER LE REPOSITORY**

## ⚠️ **ATTENTION: Ces commandes suppriment définitivement l'historique Git**

### **1. Supprimer complètement l'historique Git**
```bash
# Supprimer le dossier .git (ATTENTION: supprime tout l'historique)
rm -rf .git

# Ou sur Windows:
rmdir /s .git
```

### **2. Initialiser un nouveau repository**
```bash
git init
```

### **3. Ajouter les fichiers légers seulement**
```bash
# Ajouter les fichiers principaux
git add main.py
git add optimize_models_complete.py
git add load_models.py
git add config_paths.py
git add config.py
git add data_utils.py
git add model_utils.py
git add requirements.txt
git add README.md
git add DOCUMENTATION_COMPLETE_PROJET.md
git add DEPLOYMENT_GUIDE.md
git add RESUME_FINAL_ETAPES.md
git add RESUME_TESTS_RECONNAISSANCE.md
git add SOLUTION_GITHUB_FINALE.md
git add .gitignore

# Ajouter les dossiers vides
git add dataset/
git add models/
git add plots/
git add examples/
```

### **4. Premier commit**
```bash
git commit -m "Initial commit - Clean repository without large files"
```

### **5. Configurer le remote**
```bash
git remote add origin https://github.com/Nerilus/Deep_learning.git
```

### **6. Renommer la branche principale**
```bash
git branch -M main
```

### **7. Push vers GitHub (FORCE)**
```bash
git push -u origin main
```

## 🔄 **ALTERNATIVE: Utiliser Git LFS**

Si vous voulez garder les fichiers volumineux:

### **1. Installer Git LFS**
```bash
git lfs install
```

### **2. Configurer Git LFS pour les fichiers volumineux**
```bash
git lfs track "*.pkl"
git lfs track "*.npy"
git lfs track "*.h5"
git lfs track "*.keras"
```

### **3. Ajouter le fichier .gitattributes**
```bash
git add .gitattributes
```

### **4. Commit et push**
```bash
git add .
git commit -m "Add Git LFS support for large files"
git push origin main
```

## 🎯 **RECOMMANDATION**

**Utilisez la première méthode (suppression complète de l'historique)** car:
- ✅ Plus simple
- ✅ Repository complètement propre
- ✅ Pas de fichiers volumineux
- ✅ Upload rapide sur GitHub

## 📋 **CHECKLIST FINALE**

- [ ] Supprimer l'historique Git
- [ ] Initialiser nouveau repository
- [ ] Ajouter seulement les fichiers légers
- [ ] Premier commit
- [ ] Configurer remote
- [ ] Push vers GitHub
- [ ] Vérifier sur GitHub

## 🚀 **RÉSULTAT ATTENDU**

Un repository GitHub propre avec:
- ✅ Code source complet
- ✅ Documentation exhaustive
- ✅ Structure organisée
- ✅ Aucun fichier volumineux
- ✅ Upload rapide
