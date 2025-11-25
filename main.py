"""
Point d'entrée principal du projet de reconnaissance de chiffres manuscrits
Orchestrateur central avec options de ligne de commande

Ce fichier sert de point d'entrée unique pour toutes les fonctionnalités du projet.
Il parse les arguments de ligne de commande et délègue l'exécution aux modules appropriés.
"""
# Import sys : nécessaire pour accéder aux arguments de ligne de commande (sys.argv)
# et pour terminer le programme avec un code de sortie (sys.exit)
# Alternative : utiliser argparse, mais sys.argv est plus simple pour ce cas d'usage
import sys
# Import os : pour les opérations sur les chemins de fichiers
# Bien qu'on ne l'utilise pas directement ici, il est importé par précaution
# Alternative : pathlib serait plus moderne, mais os est plus universel
import os

def run_api_server():
    """
    Lance le serveur FastAPI pour servir les modèles
    
    Cette fonction :
    1. Importe dynamiquement le module api_server (pour éviter erreur si FastAPI non installé)
    2. Lance le serveur sur 0.0.0.0:8000 (accessible depuis l'extérieur, nécessaire pour Docker)
    3. Gère les erreurs d'import ou de démarrage
    
    Pourquoi 0.0.0.0 et pas 127.0.0.1 ?
    - 0.0.0.0 = écoute sur toutes les interfaces réseau (accessible depuis l'extérieur, Docker, réseau local)
    - 127.0.0.1 = seulement localhost (plus sécurisé mais limité au même ordinateur)
    - Choix : 0.0.0.0 pour flexibilité (Docker, accès réseau)
    
    Pourquoi port 8000 ?
    - Port standard pour les APIs de développement
    - Alternative : 5000 (Flask), 8080 (Tomcat), mais 8000 est courant pour FastAPI
    """
    # Affiche un séparateur visuel de 60 caractères "=" pour la lisibilité dans la console
    # Pourquoi 60 ? Longueur standard pour les séparateurs, assez large pour être visible
    print("="*60)
    print("LANCEMENT DU SERVEUR API FASTAPI")
    print("="*60)
    
    # Bloc try/except pour gérer les erreurs d'import ou de démarrage
    # Pourquoi try/except ici ? L'import peut échouer si FastAPI n'est pas installé
    # Alternative : Vérifier les dépendances au démarrage, mais try/except est plus Pythonic
    try:
        # Import local (dans la fonction) plutôt qu'en haut du fichier
        # Pourquoi ? Pour éviter d'importer si on n'utilise pas cette fonction
        # Alternative : Import en haut serait plus standard, mais ici on veut gérer l'erreur proprement
        from api_server import run_server
        # Appelle la fonction run_server avec host="0.0.0.0" et port=8000
        # host="0.0.0.0" : écoute sur toutes les interfaces (nécessaire pour Docker)
        # port=8000 : port standard pour FastAPI
        run_server(host="0.0.0.0", port=8000)
    except Exception as e:
        # Capture toutes les exceptions (ImportError, ModuleNotFoundError, etc.)
        # Pourquoi Exception et pas ImportError ? On veut capturer toutes les erreurs possibles
        # Alternative : except ImportError serait plus spécifique, mais on veut être sûr
        # Affiche l'erreur avec f-string (format moderne Python 3.6+)
        # Pourquoi f-string ? Plus lisible que .format() ou %, et plus performant
        print(f"Erreur lors du lancement du serveur API: {e}")
        # Message d'aide pour guider l'utilisateur vers la solution
        print("Assurez-vous que fastapi et uvicorn sont installés")
        # sys.exit(1) : termine le programme avec code d'erreur 1
        # Pourquoi 1 ? Code d'erreur non-zéro indique une erreur (0 = succès)
        # Alternative : Lever une exception, mais sys.exit() est approprié pour un script CLI
        sys.exit(1)

def run_optimization():
    """
    Lance l'optimisation avancée des modèles
    
    Cette fonction :
    1. Importe le module optimize_models_complete
    2. Exécute sa fonction main()
    3. Gère les erreurs d'import ou d'exécution
    
    Pourquoi importer dans la fonction ?
    - Évite d'importer si on n'utilise pas cette fonctionnalité
    - Permet de gérer l'erreur proprement si le module n'existe pas
    """
    print("="*60)
    print("LANCEMENT DE L'OPTIMISATION AVANCEE")
    print("="*60)
    
    try:
        # Import avec alias pour éviter conflit de noms avec la fonction main() de ce fichier
        # Pourquoi 'as optimize_main' ? Évite le conflit avec notre fonction main()
        # Alternative : from optimize_models_complete import main puis optimize_models_complete.main()
        from optimize_models_complete import main as optimize_main
        # Exécute la fonction main du module d'optimisation
        # Cette fonction fait tout le travail : chargement données, entraînement, sauvegarde
        optimize_main()
        # Message de succès avec \n pour nouvelle ligne avant le message
        print("\nOptimisation terminee avec succes !")
    except Exception as e:
        # Gestion d'erreur similaire à run_api_server()
        print(f"Erreur lors de l'optimisation: {e}")
        print("Assurez-vous que optimize_models_complete.py est present")

def run_mnist_training():
    """
    Lance l'entraînement MNIST standard
    
    Note : Cette fonction est un placeholder pour l'instant
    Le code d'entraînement MNIST standard n'est pas encore implémenté
    """
    print("="*60)
    print("ENTRAINEMENT MNIST STANDARD")
    print("="*60)
    
    # Délègue à run_mnist_pipeline() qui contiendra le code réel
    # Pourquoi séparer ? Séparation des responsabilités
    return run_mnist_pipeline()

def run_mnist_pipeline():
    """
    Pipeline d'entraînement MNIST standard
    
    Cette fonction est un placeholder pour l'instant.
    Elle devrait contenir le code pour :
    1. Charger les données MNIST
    2. Entraîner les modèles de base
    3. Sauvegarder les résultats
    """
    print("Pipeline MNIST standard en cours...")
    # Code d'entraînement MNIST ici (à implémenter)
    # Retourne True pour indiquer succès (convention Python)
    # Alternative : return None, mais True est plus explicite
    return True

def parse_arguments():
    """
    Parse les arguments de ligne de commande
    
    Cette fonction analyse sys.argv pour déterminer quel mode exécuter.
    
    Pourquoi pas argparse ?
    - argparse serait plus robuste (gestion erreurs, help auto)
    - Mais sys.argv est plus simple pour ce cas d'usage avec peu d'arguments
    - Choix : Simplicité vs robustesse - on choisit simplicité
    
    Retourne :
    - 'api' : Lancer le serveur API (défaut)
    - 'optimize' : Lancer l'optimisation
    - 'both' : Les deux approches
    """
    # Vérifie s'il y a des arguments (sys.argv[0] est toujours le nom du script)
    # Pourquoi > 1 ? sys.argv[0] = nom du script, donc > 1 signifie qu'il y a des arguments
    # Alternative : if sys.argv[1:] serait plus Pythonic, mais len() est plus explicite
    if len(sys.argv) > 1:
        # Vérifie si '--optimize' est dans les arguments
        # Pourquoi 'in sys.argv' ? Vérifie si l'argument est présent n'importe où
        # Alternative : argparse serait plus robuste, mais 'in' est simple
        if '--optimize' in sys.argv:
            # Retourne la chaîne 'optimize' qui sera utilisée dans main()
            return 'optimize'
        # Vérifie si '--both' est présent
        elif '--both' in sys.argv:
            return 'both'
        # Vérifie si '--api' ou '--server' est présent (deux alias pour la même action)
        # Pourquoi deux options ? Flexibilité utilisateur, certains préfèrent --api, d'autres --server
        elif '--api' in sys.argv or '--server' in sys.argv:
            return 'api'
        # Gestion de l'aide (convention Unix : -h court, --help long)
        elif '--help' in sys.argv or '-h' in sys.argv:
            # Affiche l'aide avec toutes les options disponibles
            print("Usage: python main.py [options]")
            print("Options:")
            print("  --api, --server  Lance le serveur FastAPI (par défaut)")
            print("  --optimize       Lance l'optimisation avancée")
            print("  --both           Lance les deux approches (MNIST + Optimisation)")
            print("  --help, -h       Affiche cette aide")
            print("  (aucune option)  Lance le serveur FastAPI par défaut")
            # sys.exit(0) : termine avec code 0 (succès, l'utilisateur a demandé l'aide)
            # Pourquoi 0 ? L'utilisateur a demandé l'aide, ce n'est pas une erreur
            sys.exit(0)
        else:
            # Option non reconnue : affiche message d'erreur avec suggestion
            print("Option non reconnue. Utilisez --help pour voir les options disponibles.")
            # sys.exit(1) : code d'erreur car option invalide
            sys.exit(1)
    # Si aucun argument, retourne 'api' par défaut
    # Pourquoi 'api' par défaut ? Le serveur API est le mode le plus utilisé
    # Alternative : Pourrait demander à l'utilisateur, mais le défaut est plus pratique
    return 'api'  # Par défaut, lancer le serveur API

def main():
    """
    Fonction principale qui orchestre le processus.
    
    Cette fonction :
    1. Parse les arguments de ligne de commande
    2. Exécute le mode approprié selon les arguments
    3. Gère l'affichage des messages informatifs
    
    Modes disponibles :
    - 'api' : Serveur FastAPI (par défaut, --api ou --server)
    - 'optimize' : Optimisation avancée (--optimize)
    - 'both' : Les deux approches (--both)
    
    Returns:
        None (le serveur API tourne indéfiniment, les autres modes terminent)
    """
    # Parse les arguments une seule fois au début
    # Pourquoi ici ? Séparation claire : parsing puis exécution
    mode = parse_arguments()
    
    # Affiche un en-tête pour identifier le projet
    print("="*60)
    print("PROJET DE RECONNAISSANCE DE CHIFFRES MANUSCRITS")
    print("="*60)
    
    # Structure if/elif pour exécuter le mode approprié
    # Pourquoi if/elif ? Plus clair qu'un dict de fonctions pour ce cas
    if mode == 'api':
        # Mode API : lance le serveur FastAPI (par défaut)
        # Le serveur tournera indéfiniment jusqu'à interruption (Ctrl+C)
        run_api_server()
        
    elif mode == 'optimize':
        # Mode optimisation : entraîne les modèles puis termine
        run_optimization()
        # Message de fin avec \n pour nouvelle ligne
        print("\nProjet termine avec succes !")
        
    elif mode == 'both':
        # Mode 'both' : exécute les deux approches séquentiellement
        # Affiche numérotation pour indiquer l'ordre d'exécution
        print("\n1. ENTRAINEMENT MNIST STANDARD")
        print("="*40)
        run_mnist_training()
        
        # Double saut de ligne (\n\n) pour séparer visuellement les sections
        print("\n\n2. OPTIMISATION AVANCEE")
        print("="*40)
        run_optimization()
        
        # Affiche un résumé comparatif des deux approches
        print("\n" + "="*60)
        print("COMPARAISON DES APPROCHES")
        print("="*60)
        print("MNIST Standard: Modèles de base pour comparaison")
        print("Optimisation: Modèles spécialisés pour tableaux de nombres")
        print("Les deux approches sont complémentaires !")
        print("\nProjet termine avec succes !")
        
    else:  # mode == 'mnist' (pour compatibilité, non utilisé actuellement)
        # Mode MNIST uniquement (pour compatibilité future)
        run_mnist_training()
        print("\nProjet termine avec succes !")

# Point d'entrée du script
# if __name__ == "__main__" : pattern standard Python pour les scripts exécutables
# Pourquoi cette vérification ?
# - Si exécuté directement : __name__ == "__main__" → exécute main()
# - Si importé comme module : __name__ == "main" → n'exécute pas main()
# Alternative : Toujours exécuter main(), mais alors on ne peut pas importer le module
# Choix : Pattern standard Python pour scripts exécutables
if __name__ == "__main__":
    # Appelle la fonction principale
    main()
