"""Belirsizlik olculerinin karsilastirmasi (CPU'da calisir).

Her TTA varyanti icin ayri uzunluk tahmini uretilir. Su belirsizlik olculeri,
gercek mutlak hatayla Spearman korelasyonu ve secici tahmin (en belirsiz %20 reddedilince
MAE) uzerinden karsilastirilir:
  - laplace_sigma : Laplace basligindan hata yayilimiyla (yalniz unc)
  - tta_std       : 7 TTA varyantinin uzunluk tahminlerinin standart sapmasi
  - birlesik      : ikisinin karesel toplami (yalniz unc)
Cikti: C:/echonet/ciktilar/belirsizlik_karsilastirma.json, ciktilar/<mod>/tta_varyant_test.npz
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from ortak import CACHE, CIKTI, IMG, OLCUMLER, TTA, OlcumBasligi, biomedclip_yukle, etiketler

torch.set_num_threads(8)
d = etiketler()
te = d[d.split == "test"].reset_index(drop=True)
tta = np.load(f"{CACHE}/tta.npy", mmap_mode="r")
satir = dict(pd.read_csv(f"{CACHE}/indeks_tta.csv").values)
sorgu = torch.load(f"{CACHE}/sorgu.pt")
rows = te.image.map(satir).values
q = sorgu[te.Calc.map({c: i for i, c in enumerate(OLCUMLER)}).values]
W, H, cpp = te.Width.values, te.Height.values, te.cm_per_px.values
gercek = te.CalcValue.values * 10
clip, _ = biomedclip_yukle("cpu")


def uzunluk(mu):
    return np.hypot((mu[:, 2] - mu[:, 0]) * W, (mu[:, 3] - mu[:, 1]) * H) * cpp * 10


def laplace_sigma(mu, b):
    dxp, dyp = (mu[:, 2] - mu[:, 0]) * W, (mu[:, 3] - mu[:, 1]) * H
    L = np.hypot(dxp, dyp) + 1e-6
    gx, gy = dxp / L * W, dyp / L * H
    return np.sqrt(gx ** 2 * 2 * (b[:, 0] ** 2 + b[:, 2] ** 2) + gy ** 2 * 2 * (b[:, 1] ** 2 + b[:, 3] ** 2)) * cpp * 10


def secici(u, hata, oran=0.2):
    keep = np.argsort(u)[: int(len(u) * (1 - oran))]
    return float(hata[keep].mean())


sonuc = {}
for mod in ["reg", "unc"]:
    model = OlcumBasligi(clip.visual.trunk, mod).eval()
    model.load_state_dict(torch.load(f"{CIKTI}/{mod}/model.pt", map_location="cpu"))
    mus, bs = [], []
    with torch.no_grad():
        for k, (dx, dy, _) in enumerate(TTA):
            m_k, b_k = [], []
            for i in range(0, len(te), 64):
                r = rows[i:i + 64]
                o = np.argsort(r)
                x = np.empty((len(r), *tta.shape[2:]), np.float32)
                x[o] = tta[k][r[o]]
                mu, b = model.tahmin(model(torch.from_numpy(x), q[i:i + 64]))
                m_k.append(mu.numpy() - np.array([dx, dy, dx, dy]) / IMG)
                b_k.append(b.numpy() if b is not None else np.zeros_like(mu.numpy()))
            mus.append(np.concatenate(m_k))
            bs.append(np.concatenate(b_k))
            print(mod, "varyant", k + 1, "/", len(TTA), flush=True)
    mus, bs = np.stack(mus), np.stack(bs)                                  # (V,N,4)
    np.savez(f"{CIKTI}/{mod}/tta_varyant_test.npz", mu=mus, b=bs)
    L = np.stack([uzunluk(m) for m in mus])                               # (V,N)
    tahmin = L.mean(0)
    hata = np.abs(tahmin - gercek)
    olculer = {"tta_std": L.std(0)}
    if mod == "unc":
        lap = np.mean([laplace_sigma(mus[v], bs[v]) for v in range(len(TTA))], 0)
        olculer["laplace_sigma"] = lap
        olculer["birlesik"] = np.sqrt(lap ** 2 + L.std(0) ** 2)
    s = {"MAE_tta_ortalama_uzunluk": float(hata.mean())}
    for ad, u in olculer.items():
        s[ad] = dict(spearman=float(spearmanr(u, hata).statistic), secici20_MAE=secici(u, hata),
                     olcum_bazli_spearman={c: float(spearmanr(u[te.Calc == c], hata[te.Calc == c]).statistic) for c in OLCUMLER})
    sonuc[mod] = s
    print(mod, json.dumps(s, indent=1), flush=True)

json.dump(sonuc, open(f"{CIKTI}/belirsizlik_karsilastirma.json", "w"), indent=1)
