# Système de recommandation multimodal sur un catalogue Chanel

Projet du cours **Indexation de données massives** (Master 2 Big Data, Université Paris 8).
Auteur : Yohann Bogaert.

Le projet analyse le dataset [`DBQ/Chanel.Product.prices.Germany`](https://huggingface.co/datasets/DBQ/Chanel.Product.prices.Germany) (1 428 produits du site chanel.com/de, novembre 2023), compare des descripteurs visuels et textuels, puis les combine dans une plateforme qui recommande des produits à partir d'une **image**, d'un **texte**, ou des **deux**.

## Résultats principaux

| Étape | Résultat |
|---|---|
| Données | 1 427 produits après dédoublonnage, dont 905 avec image (63 %) ; images manquantes surtout en joaillerie (22 %) et horlogerie (26 %) |
| Descripteurs visuels (13 méthodes) | meilleur : **ResNet18 fine-tuné**, P@10 = 0,831 ; meilleur sans entraînement : CLIP ViT-B/32, 0,803 ; méthodes classiques entre 0,557 et 0,688 |
| Descripteurs textuels (13 méthodes) | meilleur : E5 multilingue, P@10 = 0,800 ; **LaBSE** (0,773) retenu pour sa robustesse aux requêtes courtes et en français ou en anglais |
| Fusion texte + image | P@10 = 0,887 (ResNet18 fine-tuné + FastText, `alpha = 0,5`), contre 0,857 et 0,831 pour chaque modalité seule |
| Plateforme | produit retrouvé en 1re position dans 97,3 % des cas sur une image du catalogue, 77,8 % sur une photo sur fond gris ; réponse en moins de 200 ms sur CPU |

P@10 : part des 10 premiers résultats qui appartiennent à la même `category2_code` que la requête. Le détail et l'analyse de chaque résultat sont dans les notebooks.

## Organisation du dépôt

```
├── src/                         toute la logique, utilisée par les notebooks et la plateforme
│   ├── config.py                chemins, graine aléatoire, constantes
│   ├── donnees.py               chargement, nettoyage du texte, catalogue de référence
│   ├── images.py                téléchargement, statistiques, prétraitement des images
│   ├── evaluation.py            protocole d'évaluation commun (ensembles, K-Fold, P@10, mAP@10, classes rares...)
│   ├── kfold.py                 réentraînements de la validation croisée et de la courbe d'apprentissage
│   ├── visuel.py                descripteurs visuels (HSV, LBP, Gabor, HOG, ORB, CNN, ResNet, CLIP, DINOv2...)
│   ├── texte.py                 descripteurs textuels (BoW, TF-IDF, LSA, Word2Vec, FastText, BERT, LaBSE...)
│   └── moteur.py                recherche, fusion des scores, filtres, dédoublonnage
├── notebooks/
│   ├── 1_exploration_preparation.ipynb   Partie 1 : analyse exploratoire, nettoyage, visualisations
│   ├── 2_descripteurs_visuels.ipynb      Partie 2 : 13 descripteurs visuels et leur comparaison
│   ├── 3_descripteurs_textuels.ipynb     Partie 3 : 13 descripteurs textuels et leur comparaison
│   └── 4_validation_plateforme.ipynb     Partie 4 : fusion texte + image et tests de la plateforme
├── scripts/entrainements_kfold.py   réentraînements par pli (à lancer une fois, sur GPU)
├── app/app.py                   plateforme Streamlit
├── data/                        catalogue.parquet, images d'origine (images/) et prétraitées (images_224/)
├── embeddings/                  descripteurs calculés (une ligne par produit, dans l'ordre du catalogue)
│   └── kfold/                   embeddings des modèles réentraînés sur chaque pli et sur 25 / 50 / 75 % du train
├── modeles/                     CNN from scratch, ResNet18 fine-tuné, Word2Vec, FastText
└── resultats/                   tableaux comparatifs (CSV)
```

Les données, embeddings et modèles calculés sont inclus dans le dépôt : la plateforme se lance directement, sans rien recalculer. Les images d'origine sont aussi incluses, car une partie des liens de 2023 ne répond plus et un nouveau téléchargement donnerait un catalogue différent.

## Installation

Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
python -m spacy download de_core_news_sm      # lemmatisation allemande (Partie 3)
```

Au premier lancement, les modèles pré-entraînés (ResNet, CLIP, DINOv2, BERT, LaBSE, E5...) sont téléchargés depuis Hugging Face et PyTorch Hub (environ 4 Go).

## Utilisation

**Plateforme** (depuis la racine du dépôt) :

```bash
streamlit run app/app.py
```

Quatre modes : recherche par image, par texte (allemand, français ou anglais), combinée avec un poids `alpha` réglable, et « produits similaires » à partir d'un produit du catalogue. Filtres par univers et par prix, dédoublonnage des variantes.

**Notebooks** : à exécuter dans l'ordre, depuis le dossier `notebooks/`. Chaque résultat coûteux (images prétraitées, embeddings, modèles entraînés) est enregistré sur disque et relu aux exécutions suivantes : réexécuter un notebook redonne exactement les mêmes résultats. Pour tout recalculer, supprimer le contenu de `embeddings/` et `modeles/`. Dans ce cas, l'entraînement des réseaux et de Word2Vec / FastText sur CPU n'étant pas parfaitement déterministe, de légers écarts sont possibles.

**Réentraînements de la validation croisée** (une seule fois, résultats déjà inclus dans `embeddings/kfold/`). Le CNN from scratch et le ResNet18 fine-tuné sont réentraînés 5 fois (un par pli), puis 3 fois sur une partie du train (courbe d'apprentissage) : environ 30 à 45 minutes sur un GPU Colab, plusieurs heures sur CPU. Sur Colab, avec un GPU :

```bash
git clone <adresse du dépôt> && cd <dossier du dépôt>
python scripts/entrainements_kfold.py
zip -r kfold.zip embeddings/kfold                          # à télécharger et décompresser à la racine du dépôt local
```

Le script reprend là où il s'est arrêté. Les notebooks 2 et 4 relisent ces fichiers ; s'ils sont absents, les sections concernées l'indiquent et le reste s'exécute normalement.

## Protocole d'évaluation

- **Images** : une image par fichier identique (MD5), classes d'au moins 10 images, découpage 70 / 30 stratifié. Les modèles entraînés n'apprennent que sur le train ; toutes les méthodes sont évaluées sur les mêmes 225 requêtes de test.
- **Texte** : un produit par texte identique, classes d'au moins 10 produits ; chaque produit sert de requête. Le texte encodé (nom du produit + titre) ne contient pas la catégorie, qui sert de vérité terrain.
- **Métriques** : P@10, mAP@10, P@10 par univers, distances intra / inter-classe, silhouette, AUC de similarité.
- **Validation croisée** : 5 plis stratifiés sur la catégorie et **groupés par variante de produit**, pour qu'aucune variante d'un produit de test ne soit vue à l'entraînement. Les modèles supervisés sont réentraînés dans chaque pli ; les scores sont donnés en moyenne ± écart-type, sur la base complète et sur une base réduite aux images de test. Le poids `alpha` de la fusion est choisi par validation croisée imbriquée.
- **Produits sous-représentés** : toutes les images uniques, classes rares comprises, évaluées avec des mesures adaptées à leur taille (succès@10, rappel@10, P@10 univers) ; moyennes micro et macro.
- **Données manquantes** : les produits sans image sont gardés (les manques ne sont pas aléatoires) ; ils sont classés par leur texte et exclus de l'évaluation visuelle. Aucune image n'est imputée.

## Limites

- **Taille du dataset** : 750 images uniques pour 18 classes évaluées, dont plusieurs d'une dizaine d'images. Les modèles entraînés à partir de zéro en souffrent le plus (voir la courbe d'apprentissage) ; le fine-tuning d'un réseau pré-entraîné compense en partie, mais les scores des petites classes restent peu précis.
- **Déséquilibre** : traité à l'entraînement (perte pondérée, stratification, augmentations) et dans la lecture des métriques (macro, classes rares), pas dans la base de recherche, qui reste fidèle au catalogue. Les classes rares restent moins bien servies que les grandes.
- 37 % des produits n'ont pas d'image, surtout en joaillerie et en horlogerie : ils ne sont recommandables que par leur texte, et ces univers sont peu représentés dans l'évaluation visuelle.
- `category2_code` mélange types d'objets, genres et collections : c'est une vérité terrain imparfaite.
- La pertinence est mesurée par la catégorie et des mots-clés, pas par de vrais utilisateurs.
- Le catalogue date de novembre 2023 ; les liens vers les fiches produits peuvent ne plus fonctionner.
