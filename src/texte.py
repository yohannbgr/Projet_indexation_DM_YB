"""Descripteurs textuels (Partie 3).

Chaque encodeur est une fonction : liste de textes bruts -> matrice (une ligne par texte).
Les mêmes fonctions servent à encoder le catalogue et des requêtes libres.
"""
from functools import lru_cache

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from . import config
from .donnees import normaliser_texte

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODES = ["brut", "sans_vides", "racine", "lemme"]


# =============================================================================
# Prétraitement linguistique
# =============================================================================
@lru_cache(maxsize=None)
def mots_vides():
    """Liste allemande de NLTK (232 mots), translittérée comme le texte."""
    import nltk
    from nltk.corpus import stopwords
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    return frozenset(normaliser_texte(m) for m in stopwords.words("german"))


@lru_cache(maxsize=None)
def racineur():
    from nltk.stem.snowball import SnowballStemmer
    return SnowballStemmer("german")


@lru_cache(maxsize=None)
def spacy_de():
    import spacy
    return spacy.load("de_core_news_sm", disable=["parser", "ner"])   # python -m spacy download de_core_news_sm


def lemmes(textes):
    """Lemmes spaCy (sur le texte naturel), normalisés, sans mots vides ni doublons."""
    sorties = []
    for doc in spacy_de().pipe(textes, batch_size=256):
        mots = [m for t in doc if not (t.is_punct or t.is_space) for m in normaliser_texte(t.lemma_).split()]
        sorties.append(list(dict.fromkeys(m for m in mots if m not in mots_vides())))
    return sorties


def tokens(textes, mode):
    """Textes bruts -> listes de tokens. brut : normalisé ; sans_vides : - mots vides ; racine : + Snowball."""
    if mode == "lemme":
        return lemmes(textes)
    sorties = []
    for t in textes:
        mots = normaliser_texte(t).split()
        if mode != "brut":
            mots = [m for m in mots if m not in mots_vides()]
        if mode == "racine":
            mots = [racineur().stem(m) for m in mots]
        sorties.append(mots)
    return sorties


def identite(x):
    return x


def vectoriseur(classe=TfidfVectorizer, **options):
    """Vectoriseur scikit-learn qui reçoit des listes de tokens déjà prétraitées."""
    return classe(tokenizer=identite, preprocessor=identite, token_pattern=None, lowercase=False, **options)


# =============================================================================
# Représentations creuses
# =============================================================================
def encodeur_bow(docs, mode, ngram, min_df):
    vec = vectoriseur(CountVectorizer, binary=True, ngram_range=ngram, min_df=min_df).fit(docs)
    return lambda textes: vec.transform(tokens(textes, mode)), vec


def encodeur_tfidf_mots(docs, mode, ngram, min_df):
    vec = vectoriseur(ngram_range=ngram, min_df=min_df, sublinear_tf=True).fit(docs)
    return lambda textes: vec.transform(tokens(textes, mode)), vec


def encodeur_tfidf_caracteres(textes_ref):
    """n-grammes de caractères 3 à 5 à l'intérieur des mots : adapté aux mots composés allemands."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                          preprocessor=normaliser_texte).fit(textes_ref)
    return lambda textes: vec.transform(textes), vec


def encodeur_lsa(vec_char, textes_ref, n=100):
    """LSA : TF-IDF caractères réduit à 100 dimensions par SVD tronquée."""
    X = vec_char.transform(textes_ref)
    svd = TruncatedSVD(n_components=min(n, X.shape[1] - 1), random_state=config.SEED).fit(X)
    return lambda textes: normalize(svd.transform(vec_char.transform(textes))), svd


# =============================================================================
# Word embeddings entraînés sur le catalogue
# =============================================================================
def plongements(docs, methode, nom):
    """Word2Vec ou FastText skip-gram (100 dimensions, 50 époques) ; modèle en cache dans modeles/."""
    from gensim.models import FastText, Word2Vec
    classe = Word2Vec if methode == "word2vec" else FastText
    fichier = config.MODELES / f"{nom}.model"
    if fichier.exists():
        return classe.load(str(fichier))
    options = dict(sentences=docs, vector_size=100, window=5, min_count=2, sg=1, epochs=50, seed=config.SEED, workers=1)
    if classe is FastText:
        options.update(min_n=3, max_n=6)          # n-grammes de caractères : mots inconnus et composés
    modele = classe(**options)
    modele.save(str(fichier))
    return modele


def encodeur_plongements(kv, idf, mode):
    """Un texte = moyenne des vecteurs de ses mots pondérée par l'IDF, puis normalisée."""
    idf_max = max(idf.values())

    def vecteur(mots):
        vecteurs, poids = [], []
        for m in mots:
            try:
                vecteurs.append(kv[m])
                poids.append(idf.get(m, idf_max))
            except KeyError:                       # mot hors vocabulaire (Word2Vec uniquement)
                continue
        if not vecteurs:
            return np.zeros(kv.vector_size, dtype=np.float32)
        v = np.average(np.asarray(vecteurs), axis=0, weights=poids)
        return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)

    return lambda textes: np.vstack([vecteur(d) for d in tokens(textes, mode)])


# =============================================================================
# Transformers (modèles chargés une seule fois)
# =============================================================================
@lru_cache(maxsize=None)
def modele_st(nom):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(nom, device=DEVICE)


def encodeur_phrases(nom, prefixe=""):
    """Modèle sentence-transformers (Sentence-BERT, LaBSE, E5, CLIP multilingue)."""
    def encoder(textes):
        return modele_st(nom).encode([prefixe + t for t in textes], batch_size=64, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=len(textes) > 200).astype(np.float32)
    return encoder


@lru_cache(maxsize=None)
def modele_hf(nom):
    from transformers import AutoModel, AutoTokenizer
    return AutoTokenizer.from_pretrained(nom), AutoModel.from_pretrained(nom).eval().to(DEVICE)


def encodeur_bert(nom, agregation):
    """BERT sans affinage : vecteur du token [CLS] ou moyenne des tokens (padding exclu)."""
    @torch.no_grad()
    def encoder(textes):
        tok, modele = modele_hf(nom)
        sorties = []
        for i in range(0, len(textes), 32):
            enc = tok(textes[i:i + 32], padding=True, truncation=True, max_length=64, return_tensors="pt").to(DEVICE)
            h = modele(**enc).last_hidden_state
            if agregation == "cls":
                v = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            sorties.append(torch.nn.functional.normalize(v.float(), dim=1).cpu().numpy())
        return np.vstack(sorties)
    return encoder


@lru_cache(maxsize=None)
def modele_clip():
    from transformers import CLIPModel, CLIPTokenizer
    nom = "openai/clip-vit-base-patch32"
    return CLIPTokenizer.from_pretrained(nom), CLIPModel.from_pretrained(nom).eval().to(DEVICE)


@torch.no_grad()
def encodeur_clip_anglais(textes):
    """Encodeur texte d'origine de CLIP ViT-B/32 : sortie du modèle texte puis projection (512)."""
    tok, modele = modele_clip()
    sorties = []
    for i in range(0, len(textes), 64):
        enc = tok(textes[i:i + 64], padding=True, truncation=True, max_length=77, return_tensors="pt").to(DEVICE)
        v = modele.text_projection(modele.text_model(**enc).pooler_output)
        sorties.append(torch.nn.functional.normalize(v.float(), dim=1).cpu().numpy())
    return np.vstack(sorties)
