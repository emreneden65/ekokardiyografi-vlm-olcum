"""Donuk ViT bloklarinin ciktisini (B,197,768, float16) diske onbellekler.

cache/ana.npy        : tum kareler, augmentasyonsuz
cache/tta.npy        : val+test kareleri, TTA listesindeki her varyant -> (N_TTA, N, 197, 768)
cache/indeks.csv     : goruntu adi -> satir numarasi
cache/sorgu.pt       : 4 olcum icin metin sorgu vektorleri
"""
import os

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ortak import AMP, CACHE, D, N_TOKEN, TTA, VERI, biomedclip_yukle, donuk_ozellik, etiketler, goruntu_hazirla, sorgu_vektorleri

BATCH = 64


def cikar(trunk, isimler, hedef, dx=0, dy=0, p=1.0):
    for i in tqdm(range(0, len(isimler), BATCH), leave=False):
        x = torch.stack([goruntu_hazirla(cv2.imread(f"{VERI}/frames/{n}"), dx, dy, p) for n in isimler[i:i + BATCH]])
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            f = donuk_ozellik(trunk, x.cuda())
        hedef[i:i + len(f)] = f.half().cpu().numpy()


def main():
    os.makedirs(CACHE, exist_ok=True)
    model, tok = biomedclip_yukle()
    trunk = model.visual.trunk
    torch.save(sorgu_vektorleri(model, tok), f"{CACHE}/sorgu.pt")

    d = etiketler()
    tum = d.image.drop_duplicates().tolist()
    vt = d[d.split.isin(["val", "test"])].image.drop_duplicates().tolist()
    pd.DataFrame({"image": tum, "satir": range(len(tum))}).to_csv(f"{CACHE}/indeks.csv", index=False)
    pd.DataFrame({"image": vt, "satir": range(len(vt))}).to_csv(f"{CACHE}/indeks_tta.csv", index=False)

    ana = np.lib.format.open_memmap(f"{CACHE}/ana.npy", "w+", np.float16, (len(tum), N_TOKEN, D))
    print(f"Ana ozellikler: {len(tum)} kare")
    cikar(trunk, tum, ana)
    ana.flush()

    tta = np.lib.format.open_memmap(f"{CACHE}/tta.npy", "w+", np.float16, (len(TTA), len(vt), N_TOKEN, D))
    for k, (dx, dy, p) in enumerate(TTA):
        print(f"TTA {k + 1}/{len(TTA)}: dx={dx} dy={dy} parlaklik={p}")
        cikar(trunk, vt, tta[k], dx, dy, p)
    tta.flush()
    print("Bitti.")


if __name__ == "__main__":
    main()
