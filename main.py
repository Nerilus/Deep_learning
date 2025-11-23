"""
Point d'entrée principal du projet de reconnaissance de chiffres manuscrits
Orchestrateur central avec options de ligne de commande
"""
import sys
import os

def run_api_server():
    """Lance le serveur FastAPI pour servir les modèles"""
    print("="*60)
    print("LANCEMENT DU SERVEUR API FASTAPI")
    print("="*60)
    
    try:
        from api_server import run_server
        run_server(host="0.0.0.0", port=8000)
    except Exception as e:
        print(f"Erreur lors du lancement du serveur API: {e}")
        print("Assurez-vous que fastapi et uvicorn sont installés")
        sys.exit(1)

def run_optimization():
    """Lance l'optimisation avancée des modèles"""
    print("="*60)
    print("LANCEMENT DE L'OPTIMISATION AVANCEE")
    print("="*60)
    
    try:
        # Importer et exécuter l'optimisation
        from optimize_models_complete import main as optimize_main
        optimize_main()
        print("\nOptimisation terminee avec succes !")
    except Exception as e:
        print(f"Erreur lors de l'optimisation: {e}")
        print("Assurez-vous que optimize_models_complete.py est present")

def run_mnist_training():
    """Lance l'entraînement MNIST standard"""
    print("="*60)
    print("ENTRAINEMENT MNIST STANDARD")
    print("="*60)
    
    # Code existant de l'entraînement MNIST
    return run_mnist_pipeline()

def run_mnist_pipeline():
    """Pipeline d'entraînement MNIST standard"""
    print("Pipeline MNIST standard en cours...")
    # Code d'entraînement MNIST ici
    return True

def parse_arguments():
    """Parse les arguments de ligne de commande"""
    if len(sys.argv) > 1:
        if '--optimize' in sys.argv:
            return 'optimize'
        elif '--both' in sys.argv:
            return 'both'
        elif '--api' in sys.argv or '--server' in sys.argv:
            return 'api'
        elif '--help' in sys.argv or '-h' in sys.argv:
            print("Usage: python main.py [options]")
            print("Options:")
            print("  --api, --server  Lance le serveur FastAPI (par défaut)")
            print("  --optimize       Lance l'optimisation avancée")
            print("  --both           Lance les deux approches (MNIST + Optimisation)")
            print("  --help, -h       Affiche cette aide")
            print("  (aucune option)  Lance le serveur FastAPI par défaut")
            sys.exit(0)
        else:
            print("Option non reconnue. Utilisez --help pour voir les options disponibles.")
            sys.exit(1)
    return 'api'  # Par défaut, lancer le serveur API

def main():
    """
    Fonction principale qui orchestre le processus.
    
    Cette fonction peut exécuter différents modes selon les arguments:
    - Serveur API FastAPI (par défaut, --api ou --server)
    - Optimisation avancée (--optimize)
    - Les deux approches (--both)
    
    Returns:
        None
    """
    # Parser les arguments
    mode = parse_arguments()
    
    print("="*60)
    print("PROJET DE RECONNAISSANCE DE CHIFFRES MANUSCRITS")
    print("="*60)
    
    if mode == 'api':
        # Lance le serveur FastAPI (par défaut)
        run_api_server()
        
    elif mode == 'optimize':
        # Lance uniquement l'optimisation
        run_optimization()
        print("\nProjet termine avec succes !")
        
    elif mode == 'both':
        # Lance les deux approches
        print("\n1. ENTRAINEMENT MNIST STANDARD")
        print("="*40)
        run_mnist_training()
        
        print("\n\n2. OPTIMISATION AVANCEE")
        print("="*40)
        run_optimization()
        
        print("\n" + "="*60)
        print("COMPARAISON DES APPROCHES")
        print("="*60)
        print("MNIST Standard: Modèles de base pour comparaison")
        print("Optimisation: Modèles spécialisés pour tableaux de nombres")
        print("Les deux approches sont complémentaires !")
        print("\nProjet termine avec succes !")
        
    else:  # mode == 'mnist' (pour compatibilité)
        # Lance uniquement l'entraînement MNIST standard
        run_mnist_training()
        print("\nProjet termine avec succes !")

if __name__ == "__main__":
    main()
