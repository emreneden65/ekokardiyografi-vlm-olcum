"""Olcum modelini onbelleklenmis ozelliklerle egitir ve degerlendirir.

Kullanim:
  python 04_egit.py --mod bin   # temel yontem: kesikli (token benzeri) cikti
  python 04_egit.py --mod reg   # makalenin fikri: surekli cikti
  python 04_egit.py --mod unc   # gelistirme: surekli cikti + belirsizlik

Ciktilar (C:/echonet/ciktilar/<mod>/):
  model.pt, gecmis.json (epoch bazli kayip/MAE), tahmin_<split>_<tta|tek>.csv, sonuc.json
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from ortak import (AMP, CACHE, CIKTI, IMG, OLCUMLER, TTA, OlcumBasligi, biomedclip_yukle, etiketler, metrikler,
                   uzunluk_cm)

p = argparse.ArgumentParser()
p.add_argument("--mod", choices=["bin", "reg", "unc"], required=True)
p.add_argument("--epoch", type=int, default=12)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--etiket", default="", help="cikti klasoru eki (ornek: _seed1)")
p.add_argument("--sadece_test", action="store_true", help="egitimi atla, kayitli model.pt ile test et")
args = p.parse_args()

# Calisirken Windows uyku moduna gecmesin (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); program bitince etkisi kalkar
if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

torch.manual_seed(args.seed)
np.random.seed(args.seed)
DEV = "cuda"
OUT = f"{CIKTI}/{args.mod}{args.etiket}"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ veri
d = etiketler()
ana = np.load(f"{CACHE}/ana.npy", mmap_mode="r")
tta = np.load(f"{CACHE}/tta.npy", mmap_mode="r")
satir = dict(pd.read_csv(f"{CACHE}/indeks.csv").values)
satir_tta = dict(pd.read_csv(f"{CACHE}/indeks_tta.csv").values)
sorgu = torch.load(f"{CACHE}/sorgu.pt")                     # (4,512)
d["row"] = d.image.map(satir)
d["q"] = d.Calc.map({c: i for i, c in enumerate(OLCUMLER)})
Y = d[["x1", "y1", "x2", "y2"]].values.astype(np.float32)


def batch_al(idx, kaynak=None, tta_k=None):
    """idx: d icindeki satirlar -> (tokenler, sorgu, hedef) tensorleri."""
    if tta_k is None:
        rows = d.row.values[idx]
        sira = np.argsort(rows)                              # memmap icin sirali okuma
        x = np.empty((len(idx), *ana.shape[1:]), np.float16)
        x[sira] = ana[rows[sira]]
    else:
        rows = d.image.values[idx]
        rows = np.array([satir_tta[r] for r in rows])
        sira = np.argsort(rows)
        x = np.empty((len(idx), *tta.shape[2:]), np.float16)
        x[sira] = tta[tta_k][rows[sira]]
    return (torch.from_numpy(x).to(DEV).float(), sorgu[d.q.values[idx]].to(DEV),
            torch.from_numpy(Y[idx]).to(DEV))


# ------------------------------------------------------------------ model
clip, _ = biomedclip_yukle("cpu")
model = OlcumBasligi(clip.visual.trunk, args.mod).to(DEV)
del clip
blok_param = list(model.bloklar.parameters()) + list(model.norm.parameters())
bas_param = [p for n, p in model.named_parameters() if not n.startswith(("bloklar", "norm."))]
opt = torch.optim.AdamW([{"params": blok_param, "lr": 3e-5}, {"params": bas_param, "lr": 3e-4}], weight_decay=0.05)
tr_idx = np.where(d.split == "train")[0]
adim_sayisi = args.epoch * math.ceil(len(tr_idx) / args.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-5, 3e-4], total_steps=adim_sayisi, pct_start=0.05)
scaler = torch.amp.GradScaler(enabled=AMP)


@torch.no_grad()
def tahmin_et(idx, tta_kullan=False):
    """Koordinat tahmini (N,4) ve belirsizlik (N,4 veya None)."""
    model.eval()
    varyantlar = range(len(TTA)) if tta_kullan else [None]
    mus, bs = [], []
    for k in varyantlar:
        m_k, b_k = [], []
        for i in range(0, len(idx), 64):
            x, q, _ = batch_al(idx[i:i + 64], tta_k=k)
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                out = model(x, q)
            mu, b = model.tahmin(out.float())
            if k is not None:                                    # kaydirmayi geri al
                dx, dy, _ = TTA[k]
                mu = mu - torch.tensor([dx, dy, dx, dy], device=DEV) / IMG
            m_k.append(mu.cpu())
            b_k.append(b.cpu() if b is not None else torch.zeros_like(mu.cpu()))
        mus.append(torch.cat(m_k))
        bs.append(torch.cat(b_k))
    mu, b = torch.stack(mus), torch.stack(bs)                    # (V,N,4)
    if args.mod == "unc":
        w = 1.0 / b ** 2                                         # ters varyans agirlikli birlestirme
        mu_b = (w * mu).sum(0) / w.sum(0)
        b_b = b.mean(0)
        if len(varyantlar) > 1:                                  # TTA yayilimini belirsizlige ekle
            b_b = torch.sqrt(b_b ** 2 + mu.var(0) / 2)
        return mu_b.numpy(), b_b.numpy()
    return mu.mean(0).numpy(), None


def degerlendir(idx, tta_kullan=False):
    mu, b = tahmin_et(idx, tta_kullan)
    s = d.iloc[idx]
    W, H, cpp = s.Width.values, s.Height.values, s.cm_per_px.values
    gercek = s.CalcValue.values * 10                             # mm
    tahmin = uzunluk_cm(mu, W, H, cpp) * 10
    df = pd.DataFrame({"image": s.image.values, "Calc": s.Calc.values, "gercek_mm": gercek, "tahmin_mm": tahmin})
    df[["px1", "py1", "px2", "py2"]] = mu
    uc_hata = np.hypot((mu[:, [0, 2]] - Y[idx][:, [0, 2]]) * W[:, None], (mu[:, [1, 3]] - Y[idx][:, [1, 3]]) * H[:, None])
    df["uc_hata_mm"] = uc_hata.mean(1) * cpp * 10                # uc noktalarin ortalama hatasi
    if b is not None:
        # Uzunluk belirsizligi: Laplace std = sqrt(2)*b, birinci dereceden hata yayilimi
        dxp, dyp = (mu[:, 2] - mu[:, 0]) * W, (mu[:, 3] - mu[:, 1]) * H
        L = np.hypot(dxp, dyp) + 1e-6
        gx, gy = dxp / L * W, dyp / L * H
        sx, sy = np.sqrt(2) * b[:, [0, 2]], np.sqrt(2) * b[:, [1, 3]]
        sig = np.sqrt((gx[:, None] ** 2 * sx ** 2).sum(1) + (gy[:, None] ** 2 * sy ** 2).sum(1))
        df["sigma_mm"] = sig * cpp * 10
    sonuc = {c: metrikler(g.gercek_mm.values, g.tahmin_mm.values) for c, g in df.groupby("Calc")}
    sonuc["ORTALAMA_MAE"] = float(np.mean([sonuc[c]["MAE"] for c in OLCUMLER]))
    sonuc["UC_HATA_MM"] = float(df.uc_hata_mm.mean())
    return df, sonuc


# ------------------------------------------------------------------ egitim
va_idx = np.where(d.split == "val")[0]
te_idx = np.where(d.split == "test")[0]
gecmis, en_iyi = [], 1e9
t0 = time.time()
for ep in range(0 if args.sadece_test else args.epoch):
    model.train()
    perm = np.random.permutation(tr_idx)
    toplam = 0.0
    for i in range(0, len(perm), args.batch):
        x, q, y = batch_al(perm[i:i + args.batch])
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            out = model(x, q)
        loss = model.kayip(out.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        toplam += loss.item() * len(x)
    # dogrulama kaybi
    model.eval()
    vk = 0.0
    with torch.no_grad():
        for i in range(0, len(va_idx), 64):
            x, q, y = batch_al(va_idx[i:i + 64])
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                out = model(x, q)
            vk += model.kayip(out.float(), y).item() * len(x)
    _, vs = degerlendir(va_idx)
    kayit = dict(epoch=ep + 1, egitim_kayip=toplam / len(tr_idx), dogrulama_kayip=vk / len(va_idx),
                 dogrulama_mae=vs["ORTALAMA_MAE"], sure_sn=time.time() - t0)
    gecmis.append(kayit)
    print(json.dumps(kayit), flush=True)
    if vs["ORTALAMA_MAE"] < en_iyi:
        en_iyi = vs["ORTALAMA_MAE"]
        torch.save(model.state_dict(), f"{OUT}/model.pt")

if gecmis:
    json.dump(gecmis, open(f"{OUT}/gecmis.json", "w"), indent=1)
else:
    gecmis = json.load(open(f"{OUT}/gecmis.json"))

# ------------------------------------------------------------------ test
model.load_state_dict(torch.load(f"{OUT}/model.pt"))
sonuclar = {}
for split, idx in [("val", va_idx), ("test", te_idx)]:
    for tta_kullan in [False, True]:
        ad = f"{split}_{'tta' if tta_kullan else 'tek'}"
        df, s = degerlendir(idx, tta_kullan)
        df.to_csv(f"{OUT}/tahmin_{ad}.csv", index=False)
        sonuclar[ad] = s
        print(ad, f"ortalama MAE={s['ORTALAMA_MAE']:.3f} mm", flush=True)

# Hiz olcumu: tek ornek icin bas kisminin gecikmesi (donuk kisim ayrica olculur)
x, q, _ = batch_al(te_idx[:1])
model.eval()
with torch.no_grad():
    for _ in range(10):
        model(x, q)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(100):
        model(x, q)
    torch.cuda.synchronize()
sonuclar["bas_gecikme_ms"] = (time.time() - t) * 10
sonuclar["egitilebilir_param_M"] = sum(p.numel() for p in model.parameters()) / 1e6
sonuclar["egitim_sure_sn"] = gecmis[-1]["sure_sn"]
json.dump(sonuclar, open(f"{OUT}/sonuc.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in sonuclar.items() if not isinstance(v, dict)}, indent=1))
