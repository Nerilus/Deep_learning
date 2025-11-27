"""
Script pour créer une nouvelle branche et pousser vers GitHub
Automatise le processus de déploiement
"""
import subprocess
import os
from datetime import datetime

def run_git_command(command, description):
    """Exécute une commande Git et affiche le résultat"""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"[OK] {description} réussi")
            if result.stdout:
                print(f"Sortie: {result.stdout}")
        else:
            print(f"[ERREUR] {description} échoué")
            if result.stderr:
                print(f"Erreur: {result.stderr}")
        return result.returncode == 0
    except Exception as e:
        print(f"[ERREUR] {description} échoué: {e}")
        return False

def main():
    """Fonction principale de déploiement"""
    print("="*80)
    print("DEPLOIEMENT VERS GITHUB")
    print("="*80)
    
    # 1. Vérifier le statut Git
    if not run_git_command("git status", "Vérification du statut Git"):
        print("[ERREUR] Problème avec Git")
        return False
    
    # 2. Ajouter tous les fichiers
    if not run_git_command("git add .", "Ajout de tous les fichiers"):
        print("[ERREUR] Impossible d'ajouter les fichiers")
        return False
    
    # 3. Créer un commit
    commit_message = f"Complete digit recognition system - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    if not run_git_command(f'git commit -m "{commit_message}"', "Création du commit"):
        print("[ERREUR] Impossible de créer le commit")
        return False
    
    # 4. Créer une nouvelle branche
    branch_name = f"digit-recognition-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    if not run_git_command(f"git checkout -b {branch_name}", f"Création de la branche {branch_name}"):
        print("[ERREUR] Impossible de créer la branche")
        return False
    
    # 5. Configurer le remote (si nécessaire)
    if not run_git_command("git remote -v", "Vérification des remotes"):
        print("[INFO] Aucun remote configuré")
        if not run_git_command("git remote add origin https://github.com/Nerilus/Deep_learning.git", "Configuration du remote"):
            print("[ERREUR] Impossible de configurer le remote")
            return False
    
    # 6. Pousser vers GitHub
    if not run_git_command(f"git push -u origin {branch_name}", f"Push de la branche {branch_name}"):
        print("[ERREUR] Impossible de pousser vers GitHub")
        return False
    
    print("\n" + "="*80)
    print("DEPLOIEMENT REUSSI!")
    print("="*80)
    print(f"Branche créée: {branch_name}")
    print("Repository: https://github.com/Nerilus/Deep_learning")
    print(f"Branche: {branch_name}")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 Le projet a été déployé avec succès sur GitHub!")
    else:
        print("\n❌ Le déploiement a échoué. Vérifiez les erreurs ci-dessus.")

