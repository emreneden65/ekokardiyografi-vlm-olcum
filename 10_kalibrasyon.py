"""Prototip icin belirsizlik kalibrasyonu (yalnizca DOGRULAMA kumesi kullanilir).

- olcek: +/-1.96*olcek*sigma araligi dogrulama kumesinde %95 kapsama verecek katsayi
- esik : her olcum turu icin guven esikleri (sigma'nin %40 ve %80 dilimleri)
Cikti: C:/echonet/ciktilar/kalibrasyon.json (06_uygulama.py okur)
"""
import json

import numpy as np
import pandas as pd

from ortak import CIKTI

v = pd.read_csv(f"{CIKTI}/unc/tahmin_val_tta.csv")
t = pd.read_csv(f"{CIKTI}/unc/tahmin_test_tta.csv")
ev = np.abs(v.tahmin_mm - v.gercek_mm)
k = float(np.quantile(ev / (1.96 * v.sigma_mm), 0.95))
esik = {c: [float(np.quantile(g.sigma_mm * k, 0.4)), float(np.quantile(g.sigma_mm * k, 0.8))] for c, g in v.groupby("Calc")}
et = np.abs(t.tahmin_mm - t.gercek_mm)
print(f"olcek={k:.3f}  dogrulama kapsama={100 * (ev <= 1.96 * k * v.sigma_mm).mean():.1f}%  "
      f"test kapsama={100 * (et <= 1.96 * k * t.sigma_mm).mean():.1f}%")
json.dump({"olcek": k, "esik": esik, "kaynak": "dogrulama kumesi (unc, TTA)"}, open(f"{CIKTI}/kalibrasyon.json", "w"), indent=1)
