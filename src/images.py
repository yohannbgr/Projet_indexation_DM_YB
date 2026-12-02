"""Images : téléchargement, statistiques, couleurs dominantes et prétraitement (Partie 1).

Le prétraitement (preparer_image) est le même pour le catalogue et pour les images de requête
chargées dans la plateforme : une requête est donc toujours comparable au catalogue.
"""
import colorsys
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image
from tqdm.auto import tqdm

from . import config


def chemin_brut(code):
    return config.IMAGES_BRUTES / f"{code}.jpg"


# --- Téléchargement -----------------------------------------------------------
def _telecharger(code_url):
    code, url = code_url
    p = chemin_brut(code)
    if p.exists():                                     # cache : une image téléchargée n'est jamais redemandée
        return code, True
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            p.write_bytes(r.content)
            return code, True
    except requests.RequestException:
        pass
    return code, False


def telecharger(df):
    """Télécharge les images dont l'URL n'est pas "n.a." ; renvoie la colonne image_ok."""
    a_faire = list(df.loc[~df["image_missing"], ["product_code", "imageurl"]].itertuples(index=False, name=None))
    with ThreadPoolExecutor(max_workers=16) as pool:
        statut = dict(tqdm(pool.map(_telecharger, a_faire), total=len(a_faire), desc="Images"))
    return df["product_code"].map(statut).astype("boolean").fillna(False).astype(bool)


# --- Statistiques -------------------------------------------------------------
def stats_image(code):
    p = chemin_brut(code)
    im = Image.open(p)
    rgb = np.asarray(im.convert("RGB").resize((100, 100)), dtype=np.float32) / 255
    blanc = rgb.min(axis=2) > 0.94                     # pixels quasi blancs = fond
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    return dict(product_code=code, format=im.format, mode=im.mode, width=im.width, height=im.height,
                file_kb=p.stat().st_size / 1024, brightness=rgb.mean(), white_bg_ratio=blanc.mean(),
                saturation=sat[~blanc].mean() if (~blanc).any() else 0,
                md5=hashlib.md5(p.read_bytes()).hexdigest())


def couleur_dominante(code, corriger=True, k=3):
    """Couleur dominante hors fond blanc (K-means). corriger=False reproduit la conversion naïve
    des PNG transparents, qui donne une couleur parasite (souvent verte) au fond."""
    from sklearn.cluster import KMeans
    im = Image.open(chemin_brut(code))
    im = to_rgb(im) if corriger else im.convert("RGB")
    rgb = np.asarray(im.resize((64, 64))).reshape(-1, 3)
    avant_plan = rgb[rgb.min(axis=1) < 240]
    if len(avant_plan) < k:
        return (255, 255, 255)
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(avant_plan)
    return tuple(km.cluster_centers_[np.bincount(km.labels_, minlength=k).argmax()].astype(int))


def nom_couleur(rgb):
    if rgb is None:
        return None
    h, s, v = colorsys.rgb_to_hsv(*(np.array(rgb) / 255))
    if v < 0.25:
        return "noir"
    if s < 0.15:
        return "blanc/gris clair" if v > 0.8 else "gris"
    if s < 0.35 and 0.05 < h < 0.17:
        return "beige/doré"
    for limite, nom in [(15, "rouge"), (45, "orange/brun"), (70, "jaune/doré"), (170, "vert"),
                        (260, "bleu"), (330, "violet/rose"), (361, "rouge")]:
        if h * 360 < limite:
            return nom


def dhash(code, taille=8):
    """Empreinte perceptuelle : deux images quasi identiques ont des empreintes proches (Hamming)."""
    g = np.asarray(Image.open(chemin_brut(code)).convert("L").resize((taille + 1, taille)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


# --- Prétraitement --------------------------------------------------------------
def to_rgb(im):
    """Composition sur fond blanc : la transparence des PNG devient blanche (et non d'une couleur parasite)."""
    rgba = im.convert("RGBA")
    fond = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(fond, rgba).convert("RGB")


def recadrer(im, seuil=config.SEUIL_BLANC, marge=0.04):
    """Recadrage sur la boîte englobante des pixels non blancs, avec une petite marge."""
    g = np.asarray(im.convert("L"))
    ys, xs = np.where(g < seuil)
    if len(xs) == 0:
        return im
    m = int(marge * max(im.size))
    return im.crop((max(xs.min() - m, 0), max(ys.min() - m, 0),
                    min(xs.max() + 1 + m, im.width), min(ys.max() + 1 + m, im.height)))


def carre(im):
    """Complète l'image en carré avec du blanc, sans déformer le produit."""
    c = max(im.size)
    fond = Image.new("RGB", (c, c), (255, 255, 255))
    fond.paste(im, ((c - im.width) // 2, (c - im.height) // 2))
    return fond


def preparer_image(im):
    """Image brute (PIL) -> 224 x 224 sur fond blanc."""
    return carre(recadrer(to_rgb(im))).resize((config.IMG_SIZE, config.IMG_SIZE), Image.LANCZOS)


def pretraiter(code):
    """Prétraite l'image d'un produit (une seule fois) ; renvoie son chemin relatif à la racine du dépôt."""
    dst = config.IMAGES_224 / f"{code}.jpg"
    if not dst.exists():
        preparer_image(Image.open(chemin_brut(code))).save(dst, quality=95)
    return str(dst.relative_to(config.RACINE))
