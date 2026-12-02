"""Petits outils partagés : style des graphiques, normalisation, cache sur disque."""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLEU = PALETTE[0]


def style_graphiques():
    plt.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.edgecolor": "#8a8984",
        "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    })


def l2n(X):
    """Normalisation L2 ligne par ligne ; les lignes nulles (produits sans image) restent nulles."""
    X = np.asarray(X, dtype=np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def en_cache(fichier, fonction, fichier_temps=None, cle=None):
    """Calcule fonction() une seule fois et garde le résultat sur disque.

    - fichier : chemin sans extension ; .npy pour une matrice dense, .npz pour une matrice creuse ;
    - fichier_temps + cle : la durée du calcul est enregistrée dans un fichier JSON (temps d'encodage).
    Si le fichier existe déjà, il est simplement relu : les résultats ne changent jamais d'une exécution à l'autre.
    """
    fichier = Path(fichier)
    if fichier.with_suffix(".npy").exists():
        return np.load(fichier.with_suffix(".npy"))
    if fichier.with_suffix(".npz").exists():
        return sparse.load_npz(fichier.with_suffix(".npz")).tocsr()
    debut = time.perf_counter()
    X = fonction()
    duree = time.perf_counter() - debut
    if sparse.issparse(X):
        X = X.tocsr().astype(np.float32)
        sparse.save_npz(fichier.with_suffix(".npz"), X)
    else:
        X = np.asarray(X, dtype=np.float32)
        np.save(fichier.with_suffix(".npy"), X)
    if fichier_temps is not None:
        temps = lire_temps(fichier_temps)
        temps[cle] = duree
        Path(fichier_temps).write_text(json.dumps(temps, indent=1))
    return X


def lire_temps(fichier_temps):
    fichier_temps = Path(fichier_temps)
    return json.loads(fichier_temps.read_text()) if fichier_temps.exists() else {}
