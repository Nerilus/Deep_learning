"""
Point d'entrée principal du projet de reconnaissance de chiffres manuscrits
Orchestrateur central avec options de ligne de commande
"""
import sys
import os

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
        elif '--help' in sys.argv or '-h' in sys.argv:
            print("Usage: python main.py [options]")
            print("Options:")
            print("  --optimize    Lance l'optimisation avancée")
            print("  --both        Lance les deux approches (MNIST + Optimisation)")
            print("  --help, -h    Affiche cette aide")
            print("  (aucune option) Lance l'entraînement MNIST standard")
            sys.exit(0)
        else:
            print("Option non reconnue. Utilisez --help pour voir les options disponibles.")
            sys.exit(1)
    return 'mnist'

def main():
    """
    Fonction principale qui orchestre le processus d'entraînement.
    
    Cette fonction peut exécuter différents types d'entraînement selon les arguments:
    - MNIST standard (par défaut)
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
    
    if mode == 'optimize':
        # Lance uniquement l'optimisation
        run_optimization()
        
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
        
    else:  # mode == 'mnist'
        # Lance uniquement l'entraînement MNIST standard
        run_mnist_training()
    
    print("\nProjet termine avec succes !")

if __name__ == "__main__":
    main()
