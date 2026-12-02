"""Protocole d'évaluation commun aux Parties 2, 3 et 4.

- Ensemble B (images) : une image par MD5, classes d'au moins 10 images, découpage 70 / 30 stratifié.
  Les requêtes sont les images de test ; la base de recherche est tout l'ensemble.
- Ensemble A (texte) : un produit par texte identique, classes d'au moins 10 produits ;
  chaque produit sert de requête (aucune méthode textuelle n'utilise les labels).
- Pertinence : même category2_code. Métriques : P@10, mAP@10, P@10 univers, distances intra / inter,
  silhouette, AUC de similarité.
- Validation croisée (retour de l'enseignant) : 5 plis stratifiés sur category2_code et groupés par
  groupe_variante, pour que deux variantes d'un même produit ne soient jamais l'une en train, l'autre en test.
- Produits sous-représentés : ensemble de toutes les images uniques (classes rares comprises) et
  métriques adaptées aux classes de moins de 10 éléments (succès@10, rappel@10).
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import normalize

from . import config


def ensemble_images(cat):
    """Ensemble B : renvoie (idx, tr, te). idx = lignes du catalogue ; tr / te = positions dans idx."""
    uniq = cat[cat["image_ok"]].drop_duplicates("md5")
    effectifs = uniq["category2_code"].value_counts()
    ev = uniq[uniq["category2_code"].isin(effectifs[effectifs >= config.MIN_PAR_CLASSE].index)]
    tr, te = train_test_split(np.arange(len(ev)), test_size=0.3, stratify=ev["category2_code"].to_numpy(),
                              random_state=config.SEED)
    return ev.index.to_numpy(), tr, te


def ensemble_textes(cat):
    """Ensemble A : un produit par texte identique, classes d'au moins 10 produits."""
    uniq = cat.drop_duplicates("texte")
    effectifs = uniq["category2_code"].value_counts()
    return uniq.index[uniq["category2_code"].isin(effectifs[effectifs >= config.MIN_PAR_CLASSE].index)].to_numpy()


def similarites(X, idx):
    """Similarité cosinus entre les produits idx (matrice dense ou creuse)."""
    Z = normalize(X[idx])
    S = Z @ Z.T
    return np.asarray(S.todense() if sparse.issparse(S) else S, dtype=np.float32)


def metriques_recherche(S, y2, y1, requetes, k=10):
    """P@10, mAP@10 et P@10 univers pour les requêtes données (positions dans S)."""
    Sq = S[requetes].copy()
    Sq[np.arange(len(requetes)), requetes] = -np.inf          # la requête ne se retrouve pas elle-même
    top = np.argsort(-Sq, axis=1, kind="stable")[:, :k]
    rel = (y2[top] == y2[requetes][:, None]).astype(float)
    n_rel = np.array([(y2 == y2[i]).sum() - 1 for i in requetes])
    ap = ((np.cumsum(rel, axis=1) / np.arange(1, k + 1)) * rel).sum(axis=1) / np.maximum(np.minimum(n_rel, k), 1)
    scores = {"P@10": rel.mean(), "mAP@10": ap.mean(), "P@10 univers": (y1[top] == y1[requetes][:, None]).mean()}
    return scores, rel.mean(axis=1)


def evaluer(X, idx, y2_all, y1_all, requetes=None):
    """Toutes les métriques d'un descripteur. Renvoie (scores, P@10 de chaque requête)."""
    S = similarites(X, idx)
    y2, y1 = y2_all[idx], y1_all[idx]
    requetes = np.arange(len(idx)) if requetes is None else np.asarray(requetes)
    scores, p10 = metriques_recherche(S, y2, y1, requetes)
    # Géométrie de l'espace, mesurée sur les requêtes
    Sr = S[np.ix_(requetes, requetes)]
    D = np.clip(1 - Sr, 0, 2)
    np.fill_diagonal(D, 0)
    yq = y2[requetes]
    meme = yq[:, None] == yq[None, :]
    haut = np.triu(np.ones_like(meme, dtype=bool), 1)
    intra, inter = D[meme & haut].mean(), D[~meme & haut].mean()
    scores.update({"dist. intra": intra, "dist. inter": inter, "ratio inter/intra": inter / max(intra, 1e-6),
                   "silhouette": silhouette_score(D, yq, metric="precomputed"),
                   "AUC similarité": roc_auc_score(meme[haut], Sr[haut])})
    return scores, p10


def tableau(scores, familles, dims, temps):
    """Tableau comparatif trié par P@10 décroissante."""
    lignes = [{"méthode": nom, "famille": familles[nom], "dim": dims[nom], **s, "temps (s)": temps.get(nom, np.nan)}
              for nom, s in scores.items()]
    return pd.DataFrame(lignes).sort_values("P@10", ascending=False).reset_index(drop=True)


def p10_hasard(y):
    """P@10 attendue au hasard : somme des carrés des proportions de classes."""
    return float((pd.Series(y).value_counts(normalize=True) ** 2).sum())


def zscore_lignes(S):
    """Centre et réduit chaque ligne d'une matrice de similarité (diagonale exclue du calcul)."""
    S = S.copy()
    np.fill_diagonal(S, np.nan)
    Z = (S - np.nanmean(S, axis=1, keepdims=True)) / (np.nanstd(S, axis=1, keepdims=True) + 1e-8)
    np.fill_diagonal(Z, 0)
    return Z


# =============================================================================
# Validation croisée K-Fold (stratifiée et groupée par variante de produit)
# =============================================================================
def plis_images(cat, idx, k=5):
    """K plis sur l'ensemble B. Renvoie une liste de (tr, te), positions dans idx.
    Stratification : category2_code. Groupes : groupe_variante (pas de fuite entre variantes)."""
    y = cat.loc[idx, "category2_code"].to_numpy()
    groupes = cat.loc[idx, "groupe_variante"].to_numpy()
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=config.SEED)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(idx)), y, groupes)]


def fuite_variantes(cat, idx, tr, te):
    """Nombre de requêtes de test dont une variante (même groupe_variante) est dans le train."""
    g = cat.loc[idx, "groupe_variante"].to_numpy()
    return int(np.isin(g[te], g[tr]).sum())


def evaluer_plis(X, idx, y2_all, y1_all, plis):
    """Métriques de recherche pour chaque pli. X : une matrice commune à tous les plis
    (méthode non supervisée), ou une liste de matrices, une par pli (modèle réentraîné sur chaque pli).
    Deux bases de recherche :
    - base complète (tout l'ensemble B, comme dans le protocole principal) ;
    - base test seule : la requête ne peut retrouver que des images de test du même pli, aucune
      image vue à l'entraînement (mAP@10, normalisée par le nombre de pertinents disponibles)."""
    y2, y1 = y2_all[idx], y1_all[idx]
    lignes, S = [], None
    for k, (tr, te) in enumerate(plis):
        Xk = X[k] if isinstance(X, (list, tuple)) else X
        if S is None or isinstance(X, (list, tuple)):
            S = similarites(Xk, idx)
        complet, _ = metriques_recherche(S, y2, y1, te)
        strict, _ = metriques_recherche(S[np.ix_(te, te)], y2[te], y1[te], np.arange(len(te)))
        lignes.append({"pli": k, "P@10": complet["P@10"], "mAP@10": complet["mAP@10"],
                       "P@10 univers": complet["P@10 univers"], "mAP@10 base test": strict["mAP@10"]})
    return pd.DataFrame(lignes)


def resume_plis(par_pli):
    """Moyenne et écart-type sur les plis, pour chaque méthode (colonne 'méthode' attendue)."""
    cols = ["P@10", "mAP@10", "P@10 univers", "mAP@10 base test"]
    r = par_pli.groupby("méthode")[cols].agg(["mean", "std"])
    r.columns = [f"{c} {'moyenne' if a == 'mean' else 'écart-type'}" for c, a in r.columns]
    return r.sort_values("P@10 moyenne", ascending=False).reset_index()


def sous_echantillon(y, positions, fraction, graine=config.SEED):
    """Sous-échantillon stratifié de positions (courbe d'apprentissage). Au moins 1 élément par classe."""
    rng = np.random.default_rng(graine)
    garde = []
    for c in np.unique(y[positions]):
        p = positions[y[positions] == c]
        garde += list(rng.choice(p, max(1, int(round(fraction * len(p)))), replace=False))
    return np.sort(np.array(garde))


# =============================================================================
# Produits sous-représentés
# =============================================================================
def ensemble_toutes_images(cat):
    """Toutes les images uniques (une par MD5), quelle que soit la taille de leur classe."""
    return cat[cat["image_ok"]].drop_duplicates("md5").index.to_numpy()


def par_requete(X, idx, y2_all, y1_all, requetes=None, k=10):
    """Une ligne par requête : classe, effectif de la classe dans idx, P@10, succès@10 (au moins un
    produit de la même classe dans le top 10), rappel@10 (part des autres produits de la classe
    retrouvés, adapté aux classes de moins de 10 éléments) et P@10 univers."""
    S = similarites(X, idx)
    y2, y1 = y2_all[idx], y1_all[idx]
    requetes = np.arange(len(idx)) if requetes is None else np.asarray(requetes)
    Sq = S[requetes].copy()
    Sq[np.arange(len(requetes)), requetes] = -np.inf
    top = np.argsort(-Sq, axis=1, kind="stable")[:, :k]
    rel = y2[top] == y2[requetes][:, None]
    effectif = pd.Series(y2).value_counts()
    n_autres = effectif.loc[y2[requetes]].to_numpy() - 1
    return pd.DataFrame({"classe": y2[requetes], "effectif": n_autres + 1, "P@10": rel.mean(axis=1),
                         "succès@10": rel.any(axis=1).astype(float),
                         "rappel@10": np.where(n_autres > 0, rel.sum(axis=1) / np.maximum(np.minimum(n_autres, k), 1), np.nan),
                         "P@10 univers": (y1[top] == y1[requetes][:, None]).mean(axis=1)})


def tranches_effectif(effectif):
    """Tranches de taille de classe utilisées dans l'analyse des produits sous-représentés."""
    return pd.cut(effectif, bins=[0, 1, 4, 9, 29, 10_000],
                  labels=["1 (seul)", "2 à 4", "5 à 9", "10 à 29", "30 et plus"])


# =============================================================================
# Fusion texte + image : choix de alpha par validation croisée imbriquée (Partie 4)
# =============================================================================
def fusion_plis(X_img_plis, X_txt, idx, y2_all, y1_all, plis, alphas):
    """Pour chaque pli k :
    - alpha est choisi sans aucune donnée du pli k : on maximise la P@10 moyenne des requêtes de test des
      autres plis j (chacune encodée par le modèle du pli j, qui ne l'a pas vue), dans une base d'où les
      images du pli k sont retirées ;
    - la P@10 est ensuite mesurée sur les requêtes de test du pli k (texte seul, image seule, fusion).
    X_img_plis : une matrice image par pli (modèle réentraîné) ; X_txt : matrice texte commune."""
    y2, y1 = y2_all[idx], y1_all[idx]
    S_txt = similarites(X_txt, idx)
    S_img = [similarites(X, idx) for X in X_img_plis]
    lignes = []
    for k, (_, te_k) in enumerate(plis):
        garde = np.setdiff1d(np.arange(len(idx)), te_k)
        pos = {p: i for i, p in enumerate(garde)}
        Zt_g = zscore_lignes(S_txt[np.ix_(garde, garde)])
        score = np.zeros(len(alphas))
        for j, (_, te_j) in enumerate(plis):
            if j == k:
                continue
            Zi_g = zscore_lignes(S_img[j][np.ix_(garde, garde)])
            req = np.array([pos[p] for p in te_j])
            score += [metriques_recherche(a * Zi_g + (1 - a) * Zt_g, y2[garde], y1[garde], req)[0]["P@10"] for a in alphas]
        a_k = float(alphas[int(np.argmax(score))])
        Zi, Zt = zscore_lignes(S_img[k]), zscore_lignes(S_txt)
        p10 = {a: metriques_recherche(a * Zi + (1 - a) * Zt, y2, y1, te_k)[0]["P@10"] for a in (0.0, 1.0, a_k)}
        lignes.append({"pli": k, "alpha choisi": a_k, "P@10 texte seul": p10[0.0], "P@10 image seule": p10[1.0],
                       "P@10 fusion": p10[a_k]})
    return pd.DataFrame(lignes)
