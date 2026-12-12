"""Ortak tanimlar: model, veri, metrikler.

Model ozeti (BiomedCLIP tabanli hafif goruntu-dil olcum modeli):
  goruntu -> BiomedCLIP ViT-B/16 (ilk 10 blok donuk, son 2 blok egitilir) -> 197 yama tokeni
  metin sorgusu ("IVSd: ...") -> BiomedCLIP metin kodlayici (donuk) -> sorgu vektoru
  sorgu tokeni, yama tokenlerine 2 katmanli cross-attention ile bakar -> cikis basligi
Cikis basligi 3 turdur (deney kosullari):
  bin : her koordinat 100 kutucuga bolunur, siniflandirma (VLM'lerin sayilari token olarak
        uretmesinin karsiligi = temel yontem)
  reg : koordinatlar surekli deger olarak tahmin edilir (makalenin fikri)
  unc : surekli deger + her koordinat icin belirsizlik (Laplace NLL)  (bizim gelistirme)
"""
import os

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = "C:/echonet"
VERI = f"{KOK}/data"
CACHE = f"{KOK}/cache"
CIKTI = f"{KOK}/ciktilar"
HF = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
DONUK_BLOK = 10          # ilk 10 blok donuk, son 2 blok egitilir
N_TOKEN, D = 197, 768
NB = 100                 # bin modu kutucuk sayisi
IMG = 224
AMP = False  # GTX 1650 (Turing TU117): fp16 autocast fp32den ~5 kat YAVAS olctuk, kapali
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

OLCUMLER = ["IVSd", "LVIDd", "LVIDs", "LVPWd"]
SORGULAR = {
    "IVSd": "IVSd: interventricular septal thickness at end-diastole in parasternal long axis echocardiography",
    "LVIDd": "LVIDd: left ventricular internal diameter at end-diastole in parasternal long axis echocardiography",
    "LVIDs": "LVIDs: left ventricular internal diameter at end-systole in parasternal long axis echocardiography",
    "LVPWd": "LVPWd: left ventricular posterior wall thickness at end-diastole in parasternal long axis echocardiography",
}

# Test-time augmentation: (dx, dy) piksel kaydirma (224 olcekte) ve parlaklik carpani
TTA = [(0, 0, 1.0), (8, 0, 1.0), (-8, 0, 1.0), (0, 8, 1.0), (0, -8, 1.0), (0, 0, 0.85), (0, 0, 1.15)]


# ----------------------------------------------------------------- goruntu
def goruntu_hazirla(img_bgr, dx=0, dy=0, parlaklik=1.0):
    """BGR goruntu -> normalize edilmis 3x224x224 tensor. Kaydirma 224 olcekte piksel."""
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
    if dx or dy:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine(img, M, (IMG, IMG), borderValue=0)
    img = np.clip(img.astype(np.float32) * parlaklik, 0, 255) / 255.0
    img = (img - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1))


def biomedclip_yukle(device="cuda"):
    model, _, _ = open_clip.create_model_and_transforms(HF)
    tok = open_clip.get_tokenizer(HF)
    return model.to(device).eval(), tok


@torch.no_grad()
def sorgu_vektorleri(model, tok, device="cuda"):
    """Her olcum icin donuk metin kodlayicidan 512 boyutlu normalize vektor."""
    t = tok([SORGULAR[c] for c in OLCUMLER]).to(device)
    e = model.encode_text(t)
    return F.normalize(e, dim=-1).float().cpu()  # (4, 512)


@torch.no_grad()
def donuk_ozellik(trunk, x):
    """ViT'nin ilk DONUK_BLOK blogunu calistirir -> (B, 197, 768)."""
    x = trunk.patch_embed(x)
    x = trunk._pos_embed(x)
    x = trunk.norm_pre(x)
    for blk in trunk.blocks[:DONUK_BLOK]:
        x = blk(x)
    return x


# ----------------------------------------------------------------- model
class OlcumBasligi(nn.Module):
    """Son ViT bloklari + metin sorgulu cross-attention + cikis basligi."""

    def __init__(self, trunk, mod):
        super().__init__()
        import copy
        self.mod = mod
        self.bloklar = copy.deepcopy(trunk.blocks[DONUK_BLOK:])
        self.norm = copy.deepcopy(trunk.norm)
        self.sorgu_proj = nn.Sequential(nn.Linear(512, D), nn.GELU(), nn.Linear(D, D))
        katman = nn.TransformerDecoderLayer(D, 8, 4 * D, dropout=0.1, batch_first=True, norm_first=True)
        self.dekoder = nn.TransformerDecoder(katman, num_layers=2)
        self.son_norm = nn.LayerNorm(D)
        cikis = {"bin": 4 * NB, "reg": 4, "unc": 8}[mod]
        self.cikis = nn.Linear(D, cikis)

    def forward(self, tokenler, sorgu):
        x = tokenler
        for blk in self.bloklar:
            x = blk(x)
        x = self.norm(x)
        q = self.sorgu_proj(sorgu).unsqueeze(1)          # (B,1,D)
        h = self.son_norm(self.dekoder(q, x)[:, 0])      # (B,D)
        return self.cikis(h)

    def tahmin(self, out):
        """Ham cikis -> (koordinat (B,4) [0,1], belirsizlik (B,4) veya None)."""
        if self.mod == "bin":
            logit = out.view(-1, 4, NB)
            k = logit.argmax(-1).float()
            return (k + 0.5) / NB, None
        if self.mod == "reg":
            return torch.sigmoid(out), None
        mu = torch.sigmoid(out[:, :4])
        b = F.softplus(out[:, 4:]) + 1e-4                # Laplace olcek parametresi
        return mu, b

    def kayip(self, out, y):
        if self.mod == "bin":
            hedef = (y * NB).long().clamp(0, NB - 1)
            return F.cross_entropy(out.view(-1, NB), hedef.view(-1))
        if self.mod == "reg":
            return F.l1_loss(torch.sigmoid(out), y)
        mu, b = self.tahmin(out)
        return (torch.abs(y - mu) / b + torch.log(b)).mean()   # Laplace NLL


# ----------------------------------------------------------------- metrikler
def uzunluk_cm(xy, W, H, cm_per_px):
    """xy: (N,4) normalize [x1,y1,x2,y2]."""
    dx = (xy[:, 2] - xy[:, 0]) * W
    dy = (xy[:, 3] - xy[:, 1]) * H
    return np.hypot(dx, dy) * cm_per_px


def metrikler(gercek_mm, tahmin_mm):
    e = tahmin_mm - gercek_mm
    mae = np.abs(e).mean()
    rmse = np.sqrt((e ** 2).mean())
    ss = ((gercek_mm - gercek_mm.mean()) ** 2).sum()
    r2 = 1 - (e ** 2).sum() / ss
    r = np.corrcoef(gercek_mm, tahmin_mm)[0, 1]
    return dict(MAE=mae, RMSE=rmse, R2=r2, r=r)


def etiketler():
    return pd.read_csv(f"{VERI}/etiketler.csv")
