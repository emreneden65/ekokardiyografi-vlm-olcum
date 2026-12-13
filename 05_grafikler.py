"""Rapor ve makale icin grafikler ve tablolar.

Ciktilar: C:/echonet/ciktilar/grafikler/*.png ve tablolar.md
"""
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ortak import CIKTI, OLCUMLER, VERI, etiketler, metrikler

# DIL=en ortam degiskeniyle Ingilizce makale icin ayni grafikler Ingilizce etiketlerle uretilir
EN = os.environ.get("DIL", "tr") == "en"
G = f"{CIKTI}/grafikler_en" if EN else f"{CIKTI}/grafikler"
CEVIRI = [  # (Turkce, Ingilizce) - uzun ifadeler once
    ("Yeşil: uzman ölçümü, kırmızı: model tahmini", "Green: expert measurement, red: model prediction"),
    ("Uzmana yönlendirilen örnek oranı (%)", "Fraction of samples referred to an expert (%)"),
    ("Ölçüm başlığı gecikmesi (ms, GTX 1650)", "Measurement head latency (ms, GTX 1650)"),
    ("Doğrulama hatasının epoch ile değişimi", "Validation error over epochs"),
    ("Tahmin edilen belirsizlik σ (mm)", "Predicted uncertainty σ (mm)"),
    ("Yöntem karşılaştırması (düşük daha iyi)", "Method comparison (lower is better)"),
    ("Bölünmelere göre ölçüm sayısı", "Number of measurements per split"),
    ("Ölçüm değerlerinin dağılımı", "Distribution of measurement values"),
    ("Belirsizliğe göre reddet", "Reject by uncertainty"),
    ("Gerçek mutlak hata (mm)", "True absolute error (mm)"),
    ("Kalan örneklerde MAE (mm)", "MAE on retained samples (mm)"),
    ("Ortalama test MAE (mm)", "Mean test MAE (mm)"),
    ("Belirsizlik kalibrasyonu", "Uncertainty calibration"),
    ("Doğrulama MAE (mm)", "Validation MAE (mm)"),
    ("Hız - doğruluk dengesi", "Speed-accuracy trade-off"),
    ("Sürekli + belirsizlik", "Continuous + uncertainty"),
    ("Sürekli regresyon", "Continuous regression"),
    ("+ Belirsizlik", "+ Uncertainty"),
    ("Sürekli (temel)", "Continuous (baseline)"),
    ("Kesikli (token)", "Discrete (token)"),
    ("Makale HAD-VLM", "Paper HAD-VLM"),
    ("Makale Vicuna", "Paper Vicuna"),
    ("Ablation çalışması", "Ablation study"),
    ("Rastgele reddet", "Reject randomly"),
    ("İdeal (Gauss)", "Ideal (Gaussian)"),
    ("Seçici tahmin", "Selective prediction"),
    ("Ölçüm sayısı", "Number of measurements"),
    ("Ölçüm (mm)", "Measurement (mm)"),
    ("Gerçek (mm)", "Ground truth (mm)"),
    ("Tahmin (mm)", "Prediction (mm)"),
    ("Ortalama (mm)", "Mean (mm)"),
    ("Fark (mm)", "Difference (mm)"),
    ("Doğrulama", "Validation"),
    ("Eğitim", "Training"),
    ("Kayıp", "Loss"),
    ("Sayı", "Count"),
]


def _cevir(y):
    for a, b in CEVIRI:
        y = y.replace(a, b)
    return y


def ingilizcele(fig):
    fig.canvas.draw()
    for ax in fig.axes:
        xt = [t.get_text() for t in ax.get_xticklabels()]
        if any(_cevir(y) != y for y in xt):
            ax.set_xticks(ax.get_xticks())
            ax.set_xticklabels([_cevir(y) for y in xt])
    for t in fig.findobj(matplotlib.text.Text):
        y = t.get_text()
        for a, b in CEVIRI:
            y = y.replace(a, b)
        if y != t.get_text():
            t.set_text(y)
os.makedirs(G, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
RENK = {"bin": "#9a9a9a", "reg": "#3b7dd8", "unc": "#d8573b", "makale": "#2a9d5c"}
AD = {"bin": "Kesikli (token)", "reg": "Sürekli regresyon", "unc": "Sürekli + belirsizlik"}

# Temel makalenin (arXiv:2610.32948) Tablo sonuclari, mm
MAKALE = {
    "HAD-VLM": {"IVSd": dict(MAE=1.36, RMSE=1.96, R2=0.56, r=0.75), "LVIDd": dict(MAE=2.77, RMSE=3.62, R2=0.78, r=0.89),
                "LVIDs": dict(MAE=3.05, RMSE=4.00, R2=0.77, r=0.88), "LVPWd": dict(MAE=1.16, RMSE=1.54, R2=0.55, r=0.74)},
    "Vicuna VLM (token)": {"IVSd": dict(MAE=1.82), "LVIDd": dict(MAE=3.62), "LVIDs": dict(MAE=3.88), "LVPWd": dict(MAE=1.86)},
}

modlar = [m for m in ["bin", "reg", "unc"] if os.path.exists(f"{CIKTI}/{m}/sonuc.json")]
sonuc = {m: json.load(open(f"{CIKTI}/{m}/sonuc.json")) for m in modlar}
gecmis = {m: json.load(open(f"{CIKTI}/{m}/gecmis.json")) for m in modlar}
tahmin = {(m, t): pd.read_csv(f"{CIKTI}/{m}/tahmin_test_{t}.csv") for m in modlar for t in ["tek", "tta"]}


def kaydet(ad):
    if EN:
        ingilizcele(plt.gcf())
    plt.tight_layout()
    plt.savefig(f"{G}/{ad}.png", bbox_inches="tight")
    plt.close()
    print("kaydedildi:", ad)


# 1) Veri seti dagilimi
d = etiketler()
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
for c in OLCUMLER:
    ax[0].hist(d[d.Calc == c].CalcValue * 10, bins=50, alpha=0.6, label=c)
ax[0].set(xlabel="Ölçüm (mm)", ylabel="Sayı", title="Ölçüm değerlerinin dağılımı")
ax[0].legend()
d.groupby(["split", "Calc"]).size().unstack().loc[["train", "val", "test"]].plot.bar(ax=ax[1], rot=0)
ax[1].set(xlabel="", ylabel="Ölçüm sayısı", title="Bölünmelere göre ölçüm sayısı")
kaydet("01_veri_dagilimi")

# 2) Egitim / dogrulama kayip egrileri
fig, ax = plt.subplots(1, len(modlar), figsize=(3.2 * len(modlar), 2.8))
ax = np.atleast_1d(ax)
for a, m in zip(ax, modlar):
    e = [g["epoch"] for g in gecmis[m]]
    a.plot(e, [g["egitim_kayip"] for g in gecmis[m]], "o-", ms=3, label="Eğitim")
    a.plot(e, [g["dogrulama_kayip"] for g in gecmis[m]], "s-", ms=3, label="Doğrulama")
    a.set(title=AD[m], xlabel="Epoch", ylabel="Kayıp")
    a.xaxis.set_major_locator(MaxNLocator(integer=True))
    a.legend()
kaydet("02_kayip_egrileri")

# 3) Dogrulama MAE - epoch
plt.figure(figsize=(4.5, 3))
for m in modlar:
    plt.plot([g["epoch"] for g in gecmis[m]], [g["dogrulama_mae"] for g in gecmis[m]], "o-", ms=3, color=RENK[m], label=AD[m])
plt.xlabel("Epoch")
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.ylabel("Doğrulama MAE (mm)")
plt.title("Doğrulama hatasının epoch ile değişimi")
plt.legend()
kaydet("03_dogrulama_mae")

# 4) Yontem karsilastirma (olcum bazli MAE)
satirlar = [("Makale HAD-VLM", MAKALE["HAD-VLM"], RENK["makale"]),
            ("Makale Vicuna (token)", MAKALE["Vicuna VLM (token)"], "#a8d5ba")]
for m in modlar:
    satirlar.append((AD[m], sonuc[m]["test_tek"], RENK[m]))
if "unc" in modlar:
    satirlar.append(("Sürekli + belirsizlik + TTA", sonuc["unc"]["test_tta"], "#8c1c13"))
x = np.arange(len(OLCUMLER))
w = 0.8 / len(satirlar)
plt.figure(figsize=(7.5, 3.2))
for i, (ad, s, r) in enumerate(satirlar):
    plt.bar(x + i * w - 0.4 + w / 2, [s[c]["MAE"] for c in OLCUMLER], w, label=ad, color=r)
plt.xticks(x, OLCUMLER)
plt.ylabel("Test MAE (mm)")
plt.title("Yöntem karşılaştırması (düşük daha iyi)")
plt.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
kaydet("04_yontem_karsilastirma")

# 5) Ablation: reg, +belirsizlik, +TTA, ikisi
abl = []
if "reg" in modlar:
    abl += [("Sürekli (temel)", sonuc["reg"]["test_tek"]), ("+ TTA", sonuc["reg"]["test_tta"])]
if "unc" in modlar:
    abl += [("+ Belirsizlik", sonuc["unc"]["test_tek"]), ("+ Belirsizlik + TTA", sonuc["unc"]["test_tta"])]
if abl:
    plt.figure(figsize=(4.8, 3))
    v = [s["ORTALAMA_MAE"] for _, s in abl]
    b = plt.bar([a for a, _ in abl], v, color=["#3b7dd8", "#7aa7e6", "#d8573b", "#8c1c13"][:len(abl)])
    plt.bar_label(b, fmt="%.2f")
    plt.ylabel("Ortalama test MAE (mm)")
    plt.title("Ablation çalışması")
    plt.xticks(rotation=15)
    plt.ylim(min(v) * 0.9, max(v) * 1.05)
    kaydet("05_ablation")

# 6) Tahmin - gercek sacilim (en iyi model)
en_iyi = ("unc", "tta") if "unc" in modlar else (modlar[-1], "tek")
t = tahmin[en_iyi]
fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
for a, c in zip(ax, OLCUMLER):
    s = t[t.Calc == c]
    a.scatter(s.gercek_mm, s.tahmin_mm, s=6, alpha=0.5)
    lo, hi = s.gercek_mm.min(), s.gercek_mm.max()
    a.plot([lo, hi], [lo, hi], "k--", lw=1)
    mt = metrikler(s.gercek_mm.values, s.tahmin_mm.values)
    a.set(title=f"{c}  r={mt['r']:.2f}", xlabel="Gerçek (mm)", ylabel="Tahmin (mm)")
kaydet("06_tahmin_gercek")

# 7) Bland-Altman
fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
for a, c in zip(ax, OLCUMLER):
    s = t[t.Calc == c]
    ort, fark = (s.gercek_mm + s.tahmin_mm) / 2, s.tahmin_mm - s.gercek_mm
    md, sd = fark.mean(), fark.std()
    a.scatter(ort, fark, s=6, alpha=0.5)
    for y, ls in [(md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")]:
        a.axhline(y, color="r", ls=ls, lw=1)
    a.set(title=f"{c}  bias={md:.2f}", xlabel="Ortalama (mm)", ylabel="Fark (mm)")
kaydet("07_bland_altman")

# 8-9) Belirsizlik analizi (yalnizca unc)
if "unc" in modlar:
    t = tahmin[("unc", "tta")]
    hata = np.abs(t.tahmin_mm - t.gercek_mm)
    # 8: belirsizlik dilimlerine gore gercek hata (kalibrasyon)
    t["dilim"] = pd.qcut(t.sigma_mm, 10, labels=False)
    g = t.assign(hata=hata).groupby("dilim").agg(sigma=("sigma_mm", "mean"), hata=("hata", "mean"))
    plt.figure(figsize=(4, 3.2))
    plt.plot(g.sigma, g.hata, "o-", color=RENK["unc"], label="Model")
    m = max(g.sigma.max(), g.hata.max())
    plt.plot([0, m], [0, m * np.sqrt(2 / np.pi)], "k--", lw=1, label="İdeal (Gauss)")
    plt.xlabel("Tahmin edilen belirsizlik σ (mm)")
    plt.ylabel("Gerçek mutlak hata (mm)")
    plt.title("Belirsizlik kalibrasyonu")
    plt.legend()
    kaydet("08_belirsizlik_kalibrasyon")
    # 9: secici tahmin - en belirsiz %k reddedilince MAE
    oranlar = np.linspace(0, 0.5, 11)
    sira = np.argsort(t.sigma_mm.values)
    h = hata.values[sira]
    mae_unc = [h[: int(len(h) * (1 - o))].mean() for o in oranlar]
    rng = np.random.default_rng(0)
    mae_rast = [np.mean([rng.permutation(hata.values)[: int(len(h) * (1 - o))].mean() for _ in range(50)]) for o in oranlar]
    plt.figure(figsize=(4.2, 3.2))
    plt.plot(oranlar * 100, mae_unc, "o-", color=RENK["unc"], label="Belirsizliğe göre reddet")
    plt.plot(oranlar * 100, mae_rast, "s--", color="gray", label="Rastgele reddet")
    plt.xlabel("Uzmana yönlendirilen örnek oranı (%)")
    plt.ylabel("Kalan örneklerde MAE (mm)")
    plt.title("Seçici tahmin")
    plt.legend()
    kaydet("09_secici_tahmin")
    json.dump({"secici": dict(zip([f"{o:.2f}" for o in oranlar], map(float, mae_unc))),
               "spearman_sigma_hata": float(pd.Series(t.sigma_mm).corr(pd.Series(hata), method="spearman")),
               "kapsama_2sigma": float((hata <= 1.96 * t.sigma_mm).mean())},
              open(f"{CIKTI}/belirsizlik_ozet.json", "w"), indent=1)

# 10) Hiz - dogruluk
if modlar:
    plt.figure(figsize=(4.2, 3.2))
    for m in modlar:
        for tt, mk in [("tek", "o"), ("tta", "^")]:
            gec = sonuc[m]["bas_gecikme_ms"] * (7 if tt == "tta" else 1)
            plt.scatter(gec, sonuc[m][f"test_{tt}"]["ORTALAMA_MAE"], color=RENK[m], marker=mk, s=40,
                        label=f"{AD[m]}{' + TTA' if tt == 'tta' else ''}")
    plt.xscale("log")
    plt.xticks([5, 10, 20, 50], ["5", "10", "20", "50"])
    plt.gca().xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    plt.xlabel("Ölçüm başlığı gecikmesi (ms, GTX 1650)")
    plt.ylabel("Ortalama test MAE (mm)")
    plt.title("Hız - doğruluk dengesi")
    plt.legend(fontsize=6)
    kaydet("10_hiz_dogruluk")

# 11) Nitel ornekler: gercek (yesil) ve tahmin (kirmizi) cetveller
t = tahmin[en_iyi]
resimler = []
for im in t.image.drop_duplicates().sample(6, random_state=3):
    I = cv2.imread(f"{VERI}/frames/{im}")
    h, w = I.shape[:2]
    for _, r in d[(d.image == im)].iterrows():
        cv2.line(I, (int(r.x1 * w), int(r.y1 * h)), (int(r.x2 * w), int(r.y2 * h)), (0, 220, 0), 2)
    for _, r in t[t.image == im].iterrows():
        cv2.line(I, (int(r.px1 * w), int(r.py1 * h)), (int(r.px2 * w), int(r.py2 * h)), (40, 40, 255), 2)
    resimler.append(cv2.cvtColor(I, cv2.COLOR_BGR2RGB))
fig, ax = plt.subplots(2, 3, figsize=(10, 5.2))
for a, I in zip(ax.ravel(), resimler):
    a.imshow(I)
    a.axis("off")
fig.suptitle("Yeşil: uzman ölçümü, kırmızı: model tahmini")
kaydet("11_nitel_ornekler")

# Prototip icin ornek goruntuler (yalnizca yerel, GitHub'a konmaz)
os.makedirs(f"{CIKTI}/ornekler", exist_ok=True)
for im in t.image.drop_duplicates().head(4):
    cv2.imwrite(f"{CIKTI}/ornekler/{im}", cv2.imread(f"{VERI}/frames/{im}"))

# ----------------------------------------------------------- tablolar
with open(f"{CIKTI}/tablolar.md", "w", encoding="utf-8") as f:
    f.write("## Karşılaştırma tablosu (test, mm)\n\n| Ölçüm | Ölçüt | Makalenin sonucu (HAD-VLM) | Bizim tekrarladığımız (sürekli) | Geliştirilmiş (belirsizlik + TTA) |\n|---|---|---|---|---|\n")
    for c in OLCUMLER:
        for k in ["MAE", "RMSE", "R2", "r"]:
            tek = sonuc["reg"]["test_tek"][c][k] if "reg" in modlar else float("nan")
            gel = sonuc["unc"]["test_tta"][c][k] if "unc" in modlar else float("nan")
            f.write(f"| {c} | {k} | {MAKALE['HAD-VLM'][c][k]:.2f} | {tek:.2f} | {gel:.2f} |\n")
    f.write("\n## Ablation (ortalama test MAE, mm)\n\n| Yapılandırma | MAE | Uç nokta hatası |\n|---|---|---|\n")
    for m in modlar:
        for tt in ["tek", "tta"]:
            s = sonuc[m][f"test_{tt}"]
            f.write(f"| {AD[m]}{' + TTA' if tt == 'tta' else ''} | {s['ORTALAMA_MAE']:.3f} | {s['UC_HATA_MM']:.2f} |\n")
    f.write("\n## Hız ve kaynak\n\n| Model | Eğitilebilir parametre (M) | Baş gecikmesi (ms) | Eğitim süresi (dk) |\n|---|---|---|---|\n")
    for m in modlar:
        f.write(f"| {AD[m]} | {sonuc[m]['egitilebilir_param_M']:.1f} | {sonuc[m]['bas_gecikme_ms']:.1f} | {sonuc[m]['egitim_sure_sn'] / 60:.1f} |\n")
print(open(f"{CIKTI}/tablolar.md", encoding="utf-8").read())
