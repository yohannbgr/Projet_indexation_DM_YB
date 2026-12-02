"""Chemins et constantes du projet.

Tous les chemins sont absolus et calculés à partir de la racine du dépôt :
les notebooks (dossier notebooks/) et l'application (dossier app/) trouvent
donc les mêmes fichiers quel que soit le dossier depuis lequel ils sont lancés.
"""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

DATA = RACINE / "data"
IMAGES_BRUTES = DATA / "images"            # images téléchargées (Partie 1)
IMAGES_224 = DATA / "images_224"           # images prétraitées 224 x 224 (Partie 1)
CATALOGUE = DATA / "catalogue.parquet"     # catalogue de référence : l'ordre des lignes = l'ordre des embeddings
EMBEDDINGS = RACINE / "embeddings"         # descripteurs visuels et textuels (Parties 2 et 3)
MODELES = RACINE / "modeles"               # CNN, ResNet18 fine-tuné, Word2Vec, FastText
RESULTATS = RACINE / "resultats"           # tableaux comparatifs (CSV)

for dossier in [IMAGES_BRUTES, IMAGES_224, EMBEDDINGS, MODELES, RESULTATS]:
    dossier.mkdir(parents=True, exist_ok=True)

DATASET_HF = "DBQ/Chanel.Product.prices.Germany"
SEED = 0
IMG_SIZE = 224
SEUIL_BLANC = 235            # un pixel plus clair que ce seuil (niveaux de gris) est considéré comme du fond
MIN_PAR_CLASSE = 10          # classes évaluées : au moins 10 éléments (sinon P@10 n'a pas de sens)

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLIP_MEAN, CLIP_STD = [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]
