"""Descripteurs visuels (Partie 2).

Chaque fonction reçoit une liste de chemins d'images prétraitées (224 x 224, fond blanc)
et renvoie une matrice (une ligne par image).
"""
import json

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms
from tqdm.auto import tqdm

from . import config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"     # GPU si disponible (Colab), sinon CPU

TF_IMAGENET = transforms.Compose([transforms.ToTensor(), transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)])
TF_CLIP = transforms.Compose([transforms.ToTensor(), transforms.Normalize(config.CLIP_MEAN, config.CLIP_STD)])


# =============================================================================
# Méthodes classiques
# =============================================================================
def masque(bgr, seuil=config.SEUIL_BLANC):
    """Pixels du produit (non blancs)."""
    return (bgr.min(axis=2) < seuil).astype(np.uint8)


def hist_hsv(chemins, bins=(16, 4, 4)):
    """Couleur : histogramme HSV 16 x 4 x 4 sur les pixels du produit (fond exclu)."""
    sorties = []
    for p in tqdm(chemins, desc="HSV"):
        bgr = cv2.imread(p)
        m = masque(bgr)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], m if m.sum() > 50 else None, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
        sorties.append(np.sqrt(h / (h.sum() + 1e-12)))
    return np.array(sorties)


def _table_lbp_uniforme():
    # Les 58 motifs « uniformes » (au plus 2 transitions 0/1) ont chacun une case ; les autres partagent la 59e
    table, k = np.zeros(256, dtype=np.int32), 0
    for c in range(256):
        bits = [(c >> i) & 1 for i in range(8)]
        if sum(bits[i] != bits[(i + 1) % 8] for i in range(8)) <= 2:
            table[c], k = k, k + 1
        else:
            table[c] = -1
    table[table == -1] = k
    return table, k + 1


LBP_TABLE, LBP_BINS = _table_lbp_uniforme()


def carte_lbp(gris, r=1):
    """Code LBP de chaque pixel : comparaison avec ses 8 voisins à distance r."""
    g = gris.astype(np.int16)
    h, w = g.shape
    centre = g[r:h - r, r:w - r]
    code = np.zeros(centre.shape, dtype=np.uint8)
    voisins = [(-r, -r), (-r, 0), (-r, r), (0, r), (r, r), (r, 0), (r, -r), (0, -r)]
    for i, (dy, dx) in enumerate(voisins):
        code |= ((g[r + dy:h - r + dy, r + dx:w - r + dx] >= centre).astype(np.uint8) << i)
    return LBP_TABLE[code]


def hist_lbp(chemins, rayons=(1, 2, 3)):
    """Texture : histogrammes LBP uniformes à 3 rayons, sur les pixels du produit."""
    sorties = []
    for p in tqdm(chemins, desc="LBP"):
        gris = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        m = gris < config.SEUIL_BLANC
        blocs = []
        for r in rayons:
            L, mm = carte_lbp(gris, r), m[r:-r, r:-r]
            h = np.bincount(L[mm] if mm.sum() > 50 else L.ravel(), minlength=LBP_BINS).astype(np.float64)
            blocs.append(np.sqrt(h / h.sum()))
        sorties.append(np.concatenate(blocs))
    return np.array(sorties)


GABOR = [cv2.getGaborKernel((21, 21), sigma, theta, lambd, 0.5, 0, ktype=cv2.CV_32F)
         for theta in np.arange(4) * np.pi / 4
         for sigma, lambd in [(2, 4), (3, 6), (4, 8), (6, 12)]]


def gabor(chemins):
    """Texture : moyenne et écart-type de la réponse de 16 filtres de Gabor (4 orientations x 4 échelles)."""
    sorties = []
    for p in tqdm(chemins, desc="Gabor"):
        g = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (128, 128), interpolation=cv2.INTER_AREA)
        m = g < config.SEUIL_BLANC
        g = g.astype(np.float32) / 255
        f = []
        for k in GABOR:
            a = np.abs(cv2.filter2D(g, cv2.CV_32F, k))
            a = a[m] if m.sum() > 50 else a.ravel()
            f += [a.mean(), a.std()]
        sorties.append(f)
    return StandardScaler().fit_transform(np.array(sorties))


HOG = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)


def hog(chemins):
    """Forme : histogrammes d'orientation des gradients (image 128 x 128, cellules 16 x 16)."""
    return np.array([HOG.compute(cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (128, 128),
                                            interpolation=cv2.INTER_AREA)).ravel() for p in tqdm(chemins, desc="HOG")])


ORB = cv2.ORB_create(nfeatures=500, fastThreshold=5, edgeThreshold=15)


def orb_bovw(chemins, chemins_train, k=200):
    """Points d'intérêt : descripteurs ORB regroupés en 200 « mots visuels » (K-means appris sur le train)."""
    chemins_train = set(chemins_train)
    descs = []
    for p in tqdm(chemins, desc="ORB"):
        _, d = ORB.detectAndCompute(cv2.imread(p, cv2.IMREAD_GRAYSCALE), None)
        descs.append(np.unpackbits(d, axis=1).astype(np.float32) if d is not None else np.zeros((0, 256), np.float32))
    base = np.vstack([d for p, d in zip(chemins, descs) if p in chemins_train])
    km = MiniBatchKMeans(n_clusters=k, random_state=config.SEED, n_init=3, batch_size=4096).fit(base)
    H = np.array([np.bincount(km.predict(d), minlength=k) if len(d) else np.zeros(k) for d in descs], dtype=np.float64)
    est_train = np.array([p in chemins_train for p in chemins])
    idf = np.log((1 + est_train.sum()) / (1 + (H[est_train] > 0).sum(axis=0))) + 1
    return np.sqrt(H / np.maximum(H.sum(axis=1, keepdims=True), 1)) * idf


# =============================================================================
# Deep learning : extraction avec des modèles pré-entraînés
# =============================================================================
@torch.no_grad()
def extraire(modele, chemins, tf=TF_IMAGENET, sortie=lambda m, x: m(x), bs=32, desc="extraction"):
    """Passe les images dans le modèle et garde le vecteur de l'avant-dernière couche."""
    modele.eval().to(DEVICE)
    lots = []
    with torch.no_grad():
        for i in tqdm(range(0, len(chemins), bs), desc=desc):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in chemins[i:i + bs]]).to(DEVICE)
            lots.append(sortie(modele, x).float().cpu().numpy())
    return np.vstack(lots)


def resnet50(chemins):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Identity()                                           # vecteur 2048 (average pooling)
    return extraire(m, chemins, desc="ResNet50")


def efficientnet_b0(chemins):
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = nn.Identity()                                   # vecteur 1280
    return extraire(m, chemins, desc="EfficientNet-B0")


def clip_image(chemins):
    from transformers import CLIPModel
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")  # encodeur image + projection (512)
    return extraire(m, chemins, tf=TF_CLIP, desc="CLIP",
                    sortie=lambda m, x: m.visual_projection(m.vision_model(pixel_values=x).pooler_output))


def dinov2(chemins):
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-small")         # token CLS, 384
    return extraire(m, chemins, desc="DINOv2", sortie=lambda m, x: m(pixel_values=x).pooler_output)


def resnet18_imagenet(chemins):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()                                           # vecteur 512
    return extraire(m, chemins, desc="ResNet18")


# =============================================================================
# Deep learning : modèles entraînés sur le catalogue
# =============================================================================
def augmentations(taille):
    """Augmentations de la Partie 1 : rotation, flip, color jitter."""
    return transforms.Compose([
        transforms.Resize(taille), transforms.RandomRotation(15, fill=255), transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.02), transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)])


TF_TEST_128 = transforms.Compose([transforms.Resize(128), transforms.ToTensor(),
                                  transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)])


class ImagesEtiquetees(torch.utils.data.Dataset):
    def __init__(self, chemins, etiquettes, tf):
        self.chemins, self.etiquettes, self.tf = chemins, etiquettes, tf

    def __len__(self):
        return len(self.chemins)

    def __getitem__(self, i):
        return self.tf(Image.open(self.chemins[i]).convert("RGB")), self.etiquettes[i]


class PetitCNN(nn.Module):
    """4 blocs (2 convolutions + BatchNorm + ReLU, puis MaxPool), average pooling global, classifieur."""

    def __init__(self, n_classes):
        super().__init__()
        blocs, c_in = [], 3
        for c_out in [32, 64, 128, 256]:
            blocs += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                      nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c_out
        self.extracteur = nn.Sequential(*blocs, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifieur = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifieur(self.extracteur(x))


def resnet18_a_affiner(n_classes):
    """ResNet18 ImageNet avec une nouvelle couche de sortie ; corps à lr 1e-4, nouvelle couche à lr 1e-3."""
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(512, n_classes)
    optimiseur = torch.optim.AdamW([
        {"params": [p for n, p in m.named_parameters() if not n.startswith("fc.")], "lr": 1e-4},
        {"params": m.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    return m, optimiseur


def entrainer(modele, optimiseur, donnees, tf_train, tf_test, epochs, nom, sauver=True):
    """Entraînement supervisé sur category2_code (perte pondérée par l'inverse de la fréquence des classes,
    pour compenser le déséquilibre : une erreur sur une classe rare coûte plus cher).
    donnees = (chemins_train, labels_train, chemins_test, labels_test, n_classes).
    Poids et historique en cache dans modeles/ : un modèle déjà entraîné est simplement rechargé.
    sauver=False : rien n'est écrit (plis de la validation croisée, courbe d'apprentissage)."""
    f_poids, f_hist = config.MODELES / f"{nom}.pt", config.MODELES / f"{nom}_historique.json"
    if sauver and f_poids.exists():
        modele.load_state_dict(torch.load(f_poids, map_location="cpu"))
        return json.loads(f_hist.read_text())
    chem_tr, lab_tr, chem_te, lab_te, n_classes = donnees
    effectifs = np.maximum(np.bincount(lab_tr, minlength=n_classes), 1)
    poids = torch.tensor(len(lab_tr) / (n_classes * effectifs), dtype=torch.float32).to(DEVICE)
    torch.manual_seed(config.SEED)
    modele.to(DEVICE)
    dl_tr = torch.utils.data.DataLoader(ImagesEtiquetees(chem_tr, lab_tr, tf_train), batch_size=32, shuffle=True)
    dl_te = torch.utils.data.DataLoader(ImagesEtiquetees(chem_te, lab_te, tf_test), batch_size=64)
    perte_fn = nn.CrossEntropyLoss(weight=poids)
    planif = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, T_max=epochs)
    hist = []
    for ep in range(epochs):
        modele.train()
        pertes, bons = [], 0
        for x, y in dl_tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimiseur.zero_grad()
            sortie = modele(x)
            perte = perte_fn(sortie, y)
            perte.backward()
            optimiseur.step()
            pertes.append(perte.item())
            bons += (sortie.argmax(1) == y).sum().item()
        planif.step()
        modele.eval()
        with torch.no_grad():
            bons_te = sum((modele(x.to(DEVICE)).argmax(1).cpu() == y).sum().item() for x, y in dl_te)
        hist.append({"epoque": ep + 1, "perte": float(np.mean(pertes)), "acc_train": bons / len(lab_tr),
                     "acc_test": bons_te / len(lab_te)})
        print(f"époque {ep + 1:>2}/{epochs} | perte {hist[-1]['perte']:.3f} | acc train {hist[-1]['acc_train']:.2f} "
              f"| acc test {hist[-1]['acc_test']:.2f}")
    if sauver:
        torch.save(modele.state_dict(), f_poids)
        f_hist.write_text(json.dumps(hist))
    return hist


def embeddings_cnn(cnn, chemins):
    """Embedding 256 du petit CNN (sortie de l'average pooling, avant le classifieur)."""
    return extraire(cnn, chemins, tf=TF_TEST_128, sortie=lambda m, x: m.extracteur(x), desc="CNN scratch")


def embeddings_sans_tete(modele, chemins):
    """Embedding 512 d'un ResNet18 entraîné : on retire temporairement sa couche de classification."""
    tete = modele.fc
    modele.fc = nn.Identity()
    try:
        return extraire(modele, chemins, desc="ResNet18 fine-tuné")
    finally:
        modele.fc = tete
