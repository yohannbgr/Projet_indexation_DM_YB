"""Réentraînements pour la validation croisée et la courbe d'apprentissage (Partie 2).

Deux expériences, lancées une seule fois par scripts/entrainements_kfold.py (sur Colab, avec un GPU) :
- validation croisée : 5 plis stratifiés et groupés par variante (evaluation.plis_images) ;
  le CNN from scratch et le ResNet18 fine-tuné sont réentraînés sur le train de chaque pli ;
- courbe d'apprentissage : les deux modèles sont réentraînés sur 25 %, 50 % et 75 % du train du
  découpage principal (100 % = modèles de la Partie 2), et évalués sur les mêmes 225 requêtes de test.

Seuls les embeddings (fichiers .npy alignés sur le catalogue) et les historiques d'entraînement
(fichiers .json) sont conservés dans embeddings/kfold/ : les poids des modèles ne sont pas gardés.
Les notebooks relisent ces fichiers ; ils ne réentraînent rien.
"""
import json

import numpy as np
import torch

from . import config, evaluation, visuel

DOSSIER = config.EMBEDDINGS / "kfold"
K = 5
FRACTIONS = [0.25, 0.5, 0.75]
# modèle -> (fabrique (modèle, optimiseur), transformation d'entraînement, de test, époques, extraction de l'embedding)
MODELES = {
    "CNN_scratch": (lambda n: _cnn(n), lambda: visuel.augmentations(128), lambda: visuel.TF_TEST_128, 40,
                    visuel.embeddings_cnn),
    "ResNet18_finetune": (lambda n: visuel.resnet18_a_affiner(n), lambda: visuel.augmentations(224),
                          lambda: visuel.TF_IMAGENET, 10, visuel.embeddings_sans_tete),
}


def _cnn(n_classes):
    m = visuel.PetitCNN(n_classes)
    return m, torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)


def fichiers(modele, etiquette):
    return DOSSIER / f"{modele}_{etiquette}.npy", DOSSIER / f"{modele}_{etiquette}_historique.json"


def entrainer_et_encoder(cat, idx, tr, te, modele, etiquette):
    """Entraîne `modele` sur idx[tr], évalue l'accuracy sur idx[te], puis encode les images de idx.
    Renvoie (matrice N x d alignée sur le catalogue, historique). Résultat mis en cache."""
    f_emb, f_hist = fichiers(modele, etiquette)
    if f_emb.exists() and f_hist.exists():
        return np.load(f_emb), json.loads(f_hist.read_text())
    DOSSIER.mkdir(parents=True, exist_ok=True)
    y2 = cat["category2_code"].to_numpy()
    classes = sorted(set(y2[idx]))
    cid = {c: i for i, c in enumerate(classes)}
    chemins = cat.loc[idx, "chemin_absolu"].tolist()
    donnees = ([chemins[i] for i in tr], [cid[y2[idx[i]]] for i in tr],
               [chemins[i] for i in te], [cid[y2[idx[i]]] for i in te], len(classes))
    fabrique, tf_train, tf_test, epochs, encoder = MODELES[modele]
    torch.manual_seed(config.SEED)
    m, optimiseur = fabrique(len(classes))
    hist = visuel.entrainer(m, optimiseur, donnees, tf_train(), tf_test(), epochs, f"{modele}_{etiquette}", sauver=False)
    X = np.zeros((len(cat), 512 if modele == "ResNet18_finetune" else 256), dtype=np.float32)
    X[idx] = encoder(m, chemins)
    np.save(f_emb, X)
    f_hist.write_text(json.dumps(hist))
    return X, hist


def charger(modele, etiquettes):
    """Embeddings déjà calculés, ou None si une partie manque (script Colab pas encore lancé)."""
    sortie = []
    for e in etiquettes:
        f_emb, f_hist = fichiers(modele, e)
        if not (f_emb.exists() and f_hist.exists()):
            return None
        sortie.append((np.load(f_emb), json.loads(f_hist.read_text())))
    return sortie


def etiquettes_plis():
    return [f"pli{k}" for k in range(K)]


def etiquettes_fractions():
    return [f"frac{int(f * 100)}" for f in FRACTIONS]


def tout_executer(cat):
    """Lance toutes les expériences manquantes (validation croisée puis courbe d'apprentissage)."""
    idx, tr, te = evaluation.ensemble_images(cat)
    plis = evaluation.plis_images(cat, idx, K)
    y2_idx = cat.loc[idx, "category2_code"].to_numpy()
    print(f"Appareil : {visuel.DEVICE} | ensemble B : {len(idx)} images | {K} plis")
    for modele in MODELES:
        for k, (tr_k, te_k) in enumerate(plis):
            print(f"\n=== {modele} | pli {k + 1}/{K} (train {len(tr_k)}, test {len(te_k)}) ===")
            entrainer_et_encoder(cat, idx, tr_k, te_k, modele, f"pli{k}")
        for f, e in zip(FRACTIONS, etiquettes_fractions()):
            tr_f = evaluation.sous_echantillon(y2_idx, tr, f)
            print(f"\n=== {modele} | {int(f * 100)} % du train ({len(tr_f)} images) ===")
            entrainer_et_encoder(cat, idx, tr_f, te, modele, e)
