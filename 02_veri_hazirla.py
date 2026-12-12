"""EchoNet-LVH.zip'ten (acmadan) yalnizca olcum yapilan kareleri cikarir.

Cikti (C:/echonet/data):
  frames/<video>_<frame>.jpg   448x336 boyutunda kare
  etiketler.csv                her satir bir olcum: video, kare, olcum tipi,
                               normalize koordinatlar (0-1), cm/piksel, gercek deger (cm)

Kullanim:
  C:/echonet/venv/Scripts/python.exe 02_veri_hazirla.py C:/Users/ilcie/Downloads/EchoNet-LVH.zip
"""
import os
import sys
import tempfile
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ZIP = sys.argv[1]
OUT = "C:/echonet/data"
FRAMES = os.path.join(OUT, "frames")
OLCUMLER = ["IVSd", "LVIDd", "LVIDs", "LVPWd"]
N_TRAIN, N_VAL = 4000, 600   # test setinin tamami (343 video) kullanilir
SEED = 42
KAYIT_BOYUT = (448, 336)     # (genislik, yukseklik), 4:3 oran korunur


def alt_kume_sec(d):
    rng = np.random.default_rng(SEED)
    secilen = []
    for split, n in [("train", N_TRAIN), ("val", N_VAL), ("test", None)]:
        videolar = np.sort(d.loc[d.split == split, "HashedFileName"].unique())
        if n is not None and n < len(videolar):
            videolar = rng.choice(videolar, n, replace=False)
        secilen.extend(videolar)
    return d[d.HashedFileName.isin(secilen)]


def video_isle(args):
    """Bir videodan istenen kareleri okuyup diske yazar."""
    zip_ici_yol, kareler = args
    vid = os.path.splitext(os.path.basename(zip_ici_yol))[0]
    sonuc = {}
    with zipfile.ZipFile(ZIP) as z, tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as tmp:
        tmp.write(z.read(zip_ici_yol))
        tmp_yol = tmp.name
    try:
        cap = cv2.VideoCapture(tmp_yol)
        for fr in sorted(kareler):
            hedef = os.path.join(FRAMES, f"{vid}_{fr}.jpg")
            if os.path.exists(hedef):
                sonuc[fr] = True
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            ok, img = cap.read()
            if ok:
                img = cv2.resize(img, KAYIT_BOYUT, interpolation=cv2.INTER_AREA)
                cv2.imwrite(hedef, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            sonuc[fr] = ok
        cap.release()
    finally:
        os.remove(tmp_yol)
    return vid, sonuc


def main():
    os.makedirs(FRAMES, exist_ok=True)
    d = pd.read_csv(os.path.join(OUT, "MeasurementsList.csv"), index_col=0)
    d = d[d.Calc.isin(OLCUMLER)].copy()
    d = alt_kume_sec(d)

    # Zip icindeki video yollari (Batch1/..avi)
    with zipfile.ZipFile(ZIP) as z:
        yol = {os.path.splitext(os.path.basename(n))[0]: n for n in z.namelist() if n.endswith(".avi")}

    isler = [(yol[v], set(g.Frame.astype(int))) for v, g in d.groupby("HashedFileName") if v in yol]
    print(f"Videolar: {len(isler)}, kareler: {sum(len(k) for _, k in isler)}")

    basarili = set()
    with Pool(6) as p:
        for vid, sonuc in tqdm(p.imap_unordered(video_isle, isler), total=len(isler)):
            basarili |= {(vid, fr) for fr, ok in sonuc.items() if ok}

    # Etiket tablosu: koordinatlari 0-1 araligina normalize et
    d["Frame"] = d.Frame.astype(int)
    d = d[[(v, f) in basarili for v, f in zip(d.HashedFileName, d.Frame)]].copy()
    d["x1"], d["x2"] = d.X1 / d.Width, d.X2 / d.Width
    d["y1"], d["y2"] = d.Y1 / d.Height, d.Y2 / d.Height
    d["cm_per_px"] = d.CalcValue / np.hypot(d.X2 - d.X1, d.Y2 - d.Y1)
    d["image"] = d.HashedFileName + "_" + d.Frame.astype(str) + ".jpg"
    kolonlar = ["image", "HashedFileName", "Frame", "Calc", "CalcValue", "x1", "y1", "x2", "y2",
                "cm_per_px", "Width", "Height", "split"]
    d[kolonlar].to_csv(os.path.join(OUT, "etiketler.csv"), index=False)
    print(d.groupby(["split", "Calc"]).size().unstack())
    eksik = sum(len(k) for _, k in isler) - len(basarili)
    print(f"Okunamayan kare sayisi: {eksik}")


if __name__ == "__main__":
    main()
