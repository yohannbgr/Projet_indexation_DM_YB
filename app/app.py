"""Plateforme de recommandation multimodale - catalogue Chanel Allemagne (Partie 4).

Lancement, depuis la racine du dépôt :
    streamlit run app/app.py

Quatre modes de recherche :
1. par image : l'utilisateur charge une photo, la plateforme propose les 10 produits les plus proches visuellement ;
2. par texte : l'utilisateur décrit un produit (allemand, français ou anglais) ;
3. combinée : image + texte, avec un poids alpha réglable entre les deux similarités ;
4. à partir d'un produit du catalogue : « produits similaires », utile pour la démonstration.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # racine du dépôt : rend src/ importable
from src import config, images, moteur

st.set_page_config(page_title="Recommandation Chanel", layout="wide")

MODES = ["Recherche par image", "Recherche par texte", "Recherche combinée (image + texte)",
         "Produits similaires à un produit du catalogue"]
PALIERS_PRIX = [0, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 150000]
EXEMPLES_TEXTE = ["sac à main noir en cuir matelassé", "schwarze Sonnenbrille", "red lipstick",
                  "bague en or avec diamants", "veste en tweed", "eau de parfum pour femme"]


# ---------------------------------------------------------------------------
# Chargements mis en cache (une seule fois par session du serveur)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du catalogue et des embeddings...")
def catalogue():
    return moteur.charger()


@st.cache_resource(show_spinner="Chargement du modèle image...")
def encodeur_image(nom):
    return moteur.encodeur_image(nom)


@st.cache_resource(show_spinner="Chargement du modèle texte (premier lancement : téléchargement)...")
def encodeur_texte(nom):
    return moteur.encodeur_texte(nom)


def afficher_image(image, **options):
    # Compatibilité entre versions de Streamlit (width="stretch" récent, use_container_width ancien)
    try:
        st.image(image, width="stretch", **options)
    except Exception:
        st.image(image, use_container_width=True, **options)


def prix_fr(p):
    return f"{p:,.0f} €".replace(",", " ")


def nom_lisible(ligne):
    return str(ligne["nom_produit"]).capitalize() if isinstance(ligne["nom_produit"], str) else ligne["product_code"]


# ---------------------------------------------------------------------------
# Affichage des résultats
# ---------------------------------------------------------------------------
def afficher_resultats(res, mode, n_col=5):
    if res.empty:
        st.warning("Aucun produit ne correspond aux filtres.")
        return
    st.subheader(f"{len(res)} produits recommandés")
    for debut in range(0, len(res), n_col):
        colonnes = st.columns(n_col)
        for col, (_, ligne) in zip(colonnes, res.iloc[debut:debut + n_col].iterrows()):
            with col, st.container(border=True):
                chemin = ligne["chemin_absolu"]
                if ligne["image_ok"] and isinstance(chemin, str) and Path(chemin).exists():
                    afficher_image(chemin)
                else:
                    st.markdown("<div style='height:150px;display:flex;align-items:center;justify-content:center;"
                                "background:#f2f2f0;color:#8a8984;font-size:0.8rem'>Image indisponible</div>",
                                unsafe_allow_html=True)
                st.markdown(f"**{ligne['rang']}. {nom_lisible(ligne)}**")
                if isinstance(ligne["title"], str):
                    st.caption(ligne["title"])
                st.caption(f"{ligne['category2_code']} · {ligne['category1_code']} · {prix_fr(ligne['price_eur'])}")
                if mode == "combinée":
                    z_img = "n.d." if pd.isna(ligne["z_image"]) else f"{ligne['z_image']:+.2f}"
                    st.caption(f"score {ligne['score']:+.2f} | image {z_img} | texte {ligne['z_texte']:+.2f}")
                else:
                    st.caption(f"similarité {ligne['score']:.3f}")
                if isinstance(ligne.get("itemurl"), str):
                    st.markdown(f"<a href='{ligne['itemurl']}' target='_blank' style='font-size:0.8rem'>"
                                "Fiche produit (2023)</a>", unsafe_allow_html=True)


def montrer_requete_image(image):
    c1, c2, _ = st.columns([1, 1, 3])
    with c1:
        st.caption("Image chargée")
        afficher_image(image)
    with c2:
        st.caption("Après prétraitement (224 x 224)")
        afficher_image(images.preparer_image(image))


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
cat = catalogue()
df = cat["df"]

st.title("Recommandation multimodale - catalogue Chanel")
st.caption(f"{len(df)} produits, dont {int(cat['image_ok'].sum())} avec image. "
           "Données : DBQ/Chanel.Product.prices.Germany (chanel.com/de, novembre 2023).")

with st.sidebar:
    st.header("Requête")
    mode = st.radio("Type de recherche", MODES)
    k = st.slider("Nombre de recommandations", 5, 20, 10)
    alpha = 0.5
    if mode in (MODES[2], MODES[3]):
        alpha = st.slider("Poids de l'image (alpha)", 0.0, 1.0, 0.5, 0.05,
                          help="0 = texte seul, 1 = image seule. 0,5 est la valeur choisie à la Partie 3.")

    st.header("Filtres")
    univers = st.multiselect("Univers", sorted(df["category1_code"].unique()))
    prix = st.select_slider("Prix (EUR)", options=PALIERS_PRIX, value=(PALIERS_PRIX[0], PALIERS_PRIX[-1]),
                            format_func=lambda p: f"{p:,}".replace(",", " "))
    avec_image = st.checkbox("Produits avec image uniquement", value=False)
    dedoublonner = st.checkbox("Masquer les doublons et variantes", value=True,
                               help="Une seule fiche par image identique et par groupe de variantes.")

    with st.expander("Descripteurs"):
        desc_image = st.selectbox("Image", list(cat["image"]))
        desc_texte = st.selectbox("Texte", list(cat["texte"]))
        st.caption("Par défaut : ResNet18 fine-tuné (meilleure P@10 image, Partie 2) et LaBSE "
                   "(robuste aux requêtes courtes et multilingues, Partie 3).")

options = dict(k=k, univers=univers or None, prix=prix, avec_image_seulement=avec_image, dedoublonner=dedoublonner)
onglet_recherche, onglet_methode = st.tabs(["Recherche", "Méthode et résultats"])

with onglet_recherche:
    s_img = s_txt = None
    debut = time.perf_counter()

    if mode in (MODES[0], MODES[2]):
        fichier = st.file_uploader("Image de requête", type=["jpg", "jpeg", "png", "webp"])
        if fichier is not None:
            image = Image.open(fichier)
            montrer_requete_image(image)
            vec = encodeur_image(desc_image)(image)
            s_img, _ = moteur.similarites(cat, vec_image=vec, desc_image=desc_image)

    if mode in (MODES[1], MODES[2]):
        exemple = st.selectbox("Exemple de requête (facultatif)", [""] + EXEMPLES_TEXTE)
        texte = st.text_input("Description du produit (allemand, français ou anglais)", value=exemple)
        if texte.strip():
            vec = encodeur_texte(desc_texte)(texte)
            _, s_txt = moteur.similarites(cat, vec_texte=vec, desc_texte=desc_texte)

    if mode == MODES[3]:
        ordre = df.sort_values(["category1_code", "category2_code", "nom_produit"]).index
        choix = st.selectbox("Produit de référence", ordre,
                             format_func=lambda i: f"{df.at[i, 'category2_code']} | {nom_lisible(df.loc[i])} | "
                                                   f"{prix_fr(df.at[i, 'price_eur'])}")
        ref = df.loc[choix]
        c1, c2 = st.columns([1, 4])
        with c1:
            if ref["image_ok"] and isinstance(ref["chemin_absolu"], str) and Path(ref["chemin_absolu"]).exists():
                afficher_image(ref["chemin_absolu"])
        with c2:
            st.markdown(f"**{nom_lisible(ref)}**")
            st.caption(f"{ref['title'] if isinstance(ref['title'], str) else ''}")
            st.caption(f"{ref['category2_code']} · {ref['category1_code']} · {prix_fr(ref['price_eur'])}")
            if not ref["image_ok"]:
                st.info("Ce produit n'a pas d'image : la recherche se fait sur le texte seul.")
        res = moteur.rechercher_par_produit(cat, choix, desc_image, desc_texte, alpha=alpha, **options)
        afficher_resultats(res, res.attrs["mode"])
        st.caption(f"Temps de réponse : {(time.perf_counter() - debut) * 1000:.0f} ms")
    else:
        if mode == MODES[2] and (s_img is None) != (s_txt is None):
            st.info("Recherche combinée : fournir une image et un texte. "
                    "En attendant, les résultats utilisent la seule modalité renseignée.")
        if s_img is None and s_txt is None:
            st.info("Charger une image et / ou saisir une description pour obtenir des recommandations.")
        else:
            res = moteur.rechercher(cat, s_img, s_txt, alpha=alpha, **options)
            afficher_resultats(res, res.attrs["mode"])
            st.caption(f"Temps de réponse : {(time.perf_counter() - debut) * 1000:.0f} ms "
                       "(encodage de la requête + recherche dans le catalogue)")

with onglet_methode:
    st.markdown("""
**Recherche par image.** L'image chargée subit le même prétraitement que le catalogue (transparence composée
sur fond blanc, recadrage sur le produit, mise au carré, 224 x 224), puis elle est encodée par le descripteur
choisi. Les produits sont classés par similarité cosinus. Seuls les produits qui ont une image sont comparables.

**Recherche par texte.** La description est encodée telle quelle par un modèle de phrases multilingue, puis
comparée aux descriptions du catalogue (nom du produit + titre) par similarité cosinus. Tous les produits sont
comparables, y compris ceux sans image.

**Recherche combinée.** Les deux listes de similarités n'ont pas la même échelle. Chacune est donc centrée et
réduite sur le catalogue (z-score), puis : `score = alpha x z(image) + (1 - alpha) x z(texte)`.
Un produit sans image reçoit z(image) = 0 (similarité visuelle moyenne) et reste classé par son texte.

**Dédoublonnage.** Une seule fiche est gardée par image identique (même MD5) et par groupe de variantes
(même texte, même catégorie, même prix), pour éviter de proposer dix fois le même article.
""")
    fichier_res = config.RESULTATS / "comparaison_texte_image.csv"
    if fichier_res.exists():
        st.markdown("**P@10 des descripteurs sur les mêmes produits et les mêmes requêtes (Parties 2 et 3)**")
        st.dataframe(pd.read_csv(fichier_res).round(3), hide_index=True)
