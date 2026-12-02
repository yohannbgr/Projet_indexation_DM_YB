"""Réentraînements de la validation croisée et de la courbe d'apprentissage (Partie 2).

À lancer une seule fois, de préférence sur Google Colab avec un GPU (environ 30 à 45 minutes ;
plusieurs heures sur un CPU). Depuis la racine du dépôt :

    python scripts/entrainements_kfold.py

Le script reprend là où il s'est arrêté : chaque expérience terminée est enregistrée dans
embeddings/kfold/ et n'est pas refaite. Il suffit ensuite de rapatrier ce dossier dans le dépôt
local et d'exécuter les notebooks 2 et 4.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import donnees, kfold  # noqa: E402

if __name__ == "__main__":
    debut = time.perf_counter()
    kfold.tout_executer(donnees.charger_catalogue())
    n = len(list(kfold.DOSSIER.glob("*.npy")))
    print(f"\nTerminé en {(time.perf_counter() - debut) / 60:.1f} min : {n} fichiers dans {kfold.DOSSIER}")
