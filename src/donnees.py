"""Chargement du dataset, nettoyage du texte et construction du catalogue de référence (Partie 1)."""
import re
import unicodedata

import numpy as np
import pandas as pd

from . import config

# Colonnes du catalogue de référence (ordre des lignes = ordre des embeddings dans embeddings/)
COLONNES = ["product_code", "category1_code", "category2_code", "univers_url", "price_eur", "log_price",
            "title", "nom_produit", "title_clean", "texte", "texte_avec_cat", "itemurl", "imageurl",
            "image_ok", "chemin_image", "image_petite", "md5", "width", "height", "dominant_name",
            "groupe_variante", "texte_ok", "multimodal"]


def charger_brut():
    """Dataset Hugging Face, split unique train (1 428 produits)."""
    from datasets import load_dataset
    return load_dataset(config.DATASET_HF, split="train").to_pandas()


def marquer_manquants(df):
    """Les valeurs manquantes sont codées en texte ("n.a.") : isna() ne les voit pas."""
    df = df.copy()
    df["title_missing"] = df["title"].str.strip().str.lower().eq("n.a.")
    df["image_missing"] = df["imageurl"].str.endswith("/n.a.")
    df["url_slug"] = df["itemurl"].str.rstrip("/").str.split("/").str[-1].str.replace("-", " ", regex=False)
    df["log_price"] = np.log10(df["price_eur"])
    return df


# --- Texte ------------------------------------------------------------------
TRANSLIT = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "°": " "})


def normaliser_texte(s):
    """Minuscules, translittération (ä -> ae, ß -> ss), accents retirés, ponctuation -> espace."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s).lower().translate(TRANSLIT)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def sans_doublons(s):
    """Supprime les mots répétés en gardant l'ordre d'apparition."""
    return " ".join(dict.fromkeys(s.split()))


def texte_naturel(nom_produit, titre):
    """Nom du produit (slug) + titre d'origine, casse et umlauts conservés (entrée des Transformers)."""
    return ". ".join(str(m).strip() for m in [nom_produit, titre] if isinstance(m, str) and m.strip())


# --- Catalogue de référence ---------------------------------------------------
def construire_catalogue(df):
    """df : dataset brut enrichi (manquants, statistiques d'image, chemin_image). Renvoie le catalogue nettoyé."""
    cat = df.copy()
    cat["title"] = cat["title"].mask(cat["title_missing"])                  # "n.a." -> NaN
    cat["imageurl"] = cat["imageurl"].mask(cat["image_missing"])
    cat["image_petite"] = cat[["width", "height"]].max(axis=1) < 150

    # Texte : nom du produit (slug de l'URL) + titre, nettoyés, sans mots répétés, SANS la catégorie
    cat["nom_produit"] = cat["url_slug"].map(normaliser_texte)
    cat["title_clean"] = cat["title"].map(normaliser_texte)
    cat["texte"] = (cat["nom_produit"] + " " + cat["title_clean"]).map(sans_doublons)
    cat["texte_avec_cat"] = (cat["texte"] + " " + cat["category2_code"].map(normaliser_texte) + " "
                             + cat["category1_code"].map(normaliser_texte)).map(sans_doublons)

    # Doublons stricts : même texte, catégorie, prix et image (ou texte identique et pas d'image)
    cle = ["texte", "category2_code", "price_eur"]
    strict = cat.duplicated(subset=cle + ["md5"], keep="first") & cat["md5"].notna()
    strict |= cat["md5"].isna() & cat.duplicated(subset=cle, keep="first") & cat["image_missing"]
    cat = cat[~strict].reset_index(drop=True)

    cat["groupe_variante"] = cat.groupby(cle, sort=False).ngroup()        # variantes : même texte, catégorie, prix
    cat["univers_url"] = cat["itemurl"].str.extract(r"chanel\.com/de/([^/]+)/")[0]
    cat["texte_ok"] = cat["texte"].str.len() > 0
    cat["multimodal"] = cat["texte_ok"] & cat["image_ok"]
    return cat[COLONNES].reset_index(drop=True), int(strict.sum())


def charger_catalogue():
    """Catalogue de référence + colonnes utiles aux parties suivantes."""
    cat = pd.read_parquet(config.CATALOGUE)
    cat["chemin_absolu"] = [str(config.RACINE / p) if isinstance(p, str) else None for p in cat["chemin_image"]]
    cat["texte_naturel"] = [texte_naturel(n, t) for n, t in zip(cat["nom_produit"], cat["title"])]
    cat["titre_ok"] = cat["title"].notna() & cat["title"].astype(str).str.strip().ne("")
    assert cat["product_code"].is_unique
    return cat
