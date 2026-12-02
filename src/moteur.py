"""Moteur de recherche de la plateforme (Partie 4).

Utilisé à la fois par l'application Streamlit et par le notebook de validation :
ce qui est validé est exactement ce que fait la plateforme.
"""
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from . import config, donnees, images, outils, visuel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Descripteurs retenus aux Parties 2 et 3 (le premier de chaque liste est le choix par défaut)
DESCRIPTEURS_IMAGE = {"ResNet18 fine-tuné": "visuel_ResNet18_finetune.npy", "CLIP ViT-B/32": "visuel_CLIP.npy"}
DESCRIPTEURS_TEXTE = {
    "LaBSE": ("texte_LaBSE.npy", "sentence-transformers/LaBSE", ""),
    "E5 multilingue": ("texte_E5_multilingue.npy", "intfloat/multilingual-e5-small", "query: "),
}


def charger():
    """Catalogue + embeddings normalisés des descripteurs retenus, alignés ligne à ligne."""
    cat = donnees.charger_catalogue()
    emb_image = {nom: outils.l2n(np.load(config.EMBEDDINGS / f)) for nom, f in DESCRIPTEURS_IMAGE.items()
                 if (config.EMBEDDINGS / f).exists()}
    emb_texte = {nom: outils.l2n(np.load(config.EMBEDDINGS / f)) for nom, (f, _, _) in DESCRIPTEURS_TEXTE.items()
                 if (config.EMBEDDINGS / f).exists()}
    if not emb_image or not emb_texte:
        raise FileNotFoundError("Embeddings manquants : exécuter les notebooks 2 et 3 avant la plateforme.")
    for X in list(emb_image.values()) + list(emb_texte.values()):
        assert len(X) == len(cat), "embeddings non alignés sur le catalogue"
    return {"df": cat, "image_ok": cat["image_ok"].to_numpy().copy(), "image": emb_image, "texte": emb_texte}


# --- Encodeurs de requête -----------------------------------------------------
def encodeur_image(nom):
    """Fonction : image PIL brute -> vecteur normalisé (même prétraitement que le catalogue)."""
    if nom == "ResNet18 fine-tuné":
        etat = torch.load(config.MODELES / "resnet18_finetune.pt", map_location="cpu")
        modele = models.resnet18(weights=None)
        modele.fc = nn.Linear(512, etat["fc.weight"].shape[0])
        modele.load_state_dict(etat)
        modele.fc = nn.Identity()
        tf, sortie = visuel.TF_IMAGENET, (lambda m, x: m(x))
    else:
        from transformers import CLIPModel
        modele = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        tf, sortie = visuel.TF_CLIP, (lambda m, x: m.visual_projection(m.vision_model(pixel_values=x).pooler_output))
    modele = modele.eval().to(DEVICE)

    @torch.no_grad()
    def encoder(image):
        v = sortie(modele, tf(images.preparer_image(image)).unsqueeze(0).to(DEVICE)).float().cpu().numpy()[0]
        return v / (np.linalg.norm(v) + 1e-12)
    return encoder


def encodeur_texte(nom):
    """Fonction : texte libre (allemand, français, anglais) -> vecteur normalisé."""
    from sentence_transformers import SentenceTransformer
    _, modele_hf, prefixe = DESCRIPTEURS_TEXTE[nom]
    modele = SentenceTransformer(modele_hf, device=DEVICE)
    return lambda texte: np.asarray(modele.encode(prefixe + texte.strip(), normalize_embeddings=True), dtype=np.float32)


# --- Recherche ----------------------------------------------------------------
def similarites(base, vec_image=None, vec_texte=None, desc_image=None, desc_texte=None):
    """Similarités cosinus de la requête avec tout le catalogue (None si la modalité est absente)."""
    s_img = base["image"][desc_image] @ vec_image if vec_image is not None else None
    s_txt = base["texte"][desc_texte] @ vec_texte if vec_texte is not None else None
    return s_img, s_txt


def zscore(s, masque):
    z = np.full(len(s), np.nan, dtype=np.float32)
    z[masque] = (s[masque] - s[masque].mean()) / (s[masque].std() + 1e-8)
    return z


def rechercher(base, s_img=None, s_txt=None, alpha=0.5, k=10, univers=None, prix=None, avec_image_seulement=False,
               exclure=None, dedoublonner=True):
    """Classe le catalogue et renvoie les k meilleurs produits.

    - image seule : similarité cosinus, produits avec image uniquement ;
    - texte seul : similarité cosinus, tous les produits ;
    - combinée : alpha * z(image) + (1 - alpha) * z(texte), similarités centrées-réduites sur le catalogue.
      Un produit sans image reçoit z(image) = 0 (similarité visuelle moyenne) : il est classé par son texte ;
    - exclure : produit de référence à retirer (avec ses copies si dedoublonner) ;
    - dedoublonner : une seule fiche par image identique (MD5) et par groupe de variantes.
    """
    df, image_ok = base["df"], base["image_ok"]
    z_img = zscore(s_img, image_ok) if s_img is not None else None
    z_txt = zscore(s_txt, np.ones(len(df), dtype=bool)) if s_txt is not None else None
    if s_img is not None and s_txt is not None:
        score, mode = alpha * np.nan_to_num(z_img, nan=0.0) + (1 - alpha) * z_txt, "combinée"
    elif s_img is not None:
        score, mode = np.where(image_ok, s_img, -np.inf), "image"
    elif s_txt is not None:
        score, mode = s_txt.astype(np.float32).copy(), "texte"
    else:
        raise ValueError("Requête vide : fournir une image, un texte, ou les deux.")

    garder = np.isfinite(score)
    if univers:
        garder &= df["category1_code"].isin(univers).to_numpy()
    if prix is not None:
        garder &= df["price_eur"].between(*prix).to_numpy()
    if avec_image_seulement:
        garder &= image_ok
    vus_md5, vus_groupe = set(), set()
    if exclure is not None:
        garder[exclure] = False
        if dedoublonner:
            if isinstance(df.at[exclure, "md5"], str):
                vus_md5.add(df.at[exclure, "md5"])
            vus_groupe.add(df.at[exclure, "groupe_variante"])

    retenus = []
    for i in np.argsort(-np.where(garder, score, -np.inf), kind="stable"):
        if not garder[i] or len(retenus) == k:
            break
        if dedoublonner:
            md5, groupe = df.at[i, "md5"], df.at[i, "groupe_variante"]
            if (isinstance(md5, str) and md5 in vus_md5) or groupe in vus_groupe:
                continue
            if isinstance(md5, str):
                vus_md5.add(md5)
            vus_groupe.add(groupe)
        retenus.append(i)

    res = df.loc[retenus].copy()
    res["rang"] = np.arange(1, len(retenus) + 1)
    res["score"] = score[retenus]
    res["z_image"] = z_img[retenus] if z_img is not None else np.nan
    res["z_texte"] = z_txt[retenus] if z_txt is not None else np.nan
    res.attrs["mode"] = mode
    return res


def rechercher_par_produit(base, i, desc_image, desc_texte, alpha=0.5, **options):
    """Produits similaires à un produit du catalogue (texte seul s'il n'a pas d'image)."""
    vec_img = base["image"][desc_image][i] if base["image_ok"][i] else None
    s_img, s_txt = similarites(base, vec_img, base["texte"][desc_texte][i], desc_image, desc_texte)
    return rechercher(base, s_img, s_txt, alpha=alpha, exclure=i, **options)
