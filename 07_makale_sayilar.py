"""Deney sonuclarindan makale icin LaTeX makrolari ve tablolari uretir, grafikleri kopyalar.

Ciktilar (../makale/):
  sonuclar.tex              \\newcommand ile sayilar (metin icinde kullanilir)
  tablo_karsilastirma.tex   Makale / tekrar / gelistirilmis karsilastirma tablosu
  tablo_ablation.tex        Ablation tablosu
  tablo_hiz.tex             Hiz ve kaynak tablosu
  sekiller/*.png            Grafikler
"""
import json
import os
import shutil

import numpy as np
import pandas as pd

from ortak import CIKTI, OLCUMLER, VERI

# DIL=en ile Ingilizce makale (../makale_en) icin ayni sayilar ve tablolar uretilir
EN = os.environ.get("DIL", "tr") == "en"
MAKALE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "makale_en" if EN else "makale")
GRAF = f"{CIKTI}/grafikler_en" if EN else f"{CIKTI}/grafikler"
os.makedirs(f"{MAKALE}/sekiller", exist_ok=True)
for f in os.listdir(GRAF):
    shutil.copy(f"{GRAF}/{f}", f"{MAKALE}/sekiller/{f}")

S = {m: json.load(open(f"{CIKTI}/{m}/sonuc.json")) for m in ["bin", "reg", "unc"]}
B = json.load(open(f"{CIKTI}/belirsizlik_ozet.json"))
HAD = {"IVSd": dict(MAE=1.36, RMSE=1.96, R2=0.56, r=0.75), "LVIDd": dict(MAE=2.77, RMSE=3.62, R2=0.78, r=0.89),
       "LVIDs": dict(MAE=3.05, RMSE=4.00, R2=0.77, r=0.88), "LVPWd": dict(MAE=1.16, RMSE=1.54, R2=0.55, r=0.74)}
VIC = {"IVSd": 1.82, "LVIDd": 3.62, "LVIDs": 3.88, "LVPWd": 1.86}


def tr(x, n=2):
    """Turkce ondalik: 3.14 -> 3{,}14 (Ingilizcede nokta kalir)"""
    return f"{x:.{n}f}" if EN else f"{x:.{n}f}".replace(".", "{,}")


def bin_ayir(n):
    return f"{n:,}" if EN else f"{n:,}".replace(",", ".")


m = {}
m["VERIKARE"] = bin_ayir(len(os.listdir(f"{VERI}/frames")))
for mod in ["bin", "reg", "unc"]:
    for t in ["tek", "tta"]:
        ad = {"bin": "Bin", "reg": "Reg", "unc": "Unc"}[mod] + ("Tta" if t == "tta" else "")
        s = S[mod][f"test_{t}"]
        m[f"{ad}MAE"] = tr(s["ORTALAMA_MAE"])
        m[f"{ad}UC"] = tr(s["UC_HATA_MM"])
        for c in OLCUMLER:
            m[f"{ad}{c}MAE"] = tr(s[c]["MAE"])
            m[f"{ad}{c}R"] = tr(s[c]["r"])
    m[f"{mod.capitalize()}Gecikme"] = tr(S[mod]["bas_gecikme_ms"], 1)
    m[f"{mod.capitalize()}Param"] = tr(S[mod]["egitilebilir_param_M"], 1)
    m[f"{mod.capitalize()}Sure"] = tr(S[mod]["egitim_sure_sn"] / 60, 0)


def yuzde(a, b):
    return tr(100 * (a - b) / a, 1)


o = lambda mod, t: S[mod][f"test_{t}"]["ORTALAMA_MAE"]
m["IyilesmeRegBin"] = yuzde(o("bin", "tek"), o("reg", "tek"))       # surekli vs kesikli
m["IyilesmeUncReg"] = yuzde(o("reg", "tek"), o("unc", "tek"))       # belirsizlik katkisi
m["KotulesmeUncReg"] = tr(100 * (o("unc", "tek") - o("reg", "tek")) / o("reg", "tek"), 1)
m["IyilesmeTtaReg"] = yuzde(o("reg", "tek"), o("reg", "tta"))       # TTA katkisi (reg)
m["IyilesmeToplam"] = yuzde(o("reg", "tek"), o("unc", "tta"))       # gelistirmenin toplami
m["IyilesmeTtaBin"] = yuzde(o("bin", "tek"), o("bin", "tta"))
m["HadOrtMAE"] = tr(np.mean([HAD[c]["MAE"] for c in OLCUMLER]))
m["VicOrtMAE"] = tr(np.mean(list(VIC.values())))
m["Spearman"] = tr(B["spearman_sigma_hata"])
m["Kapsama"] = tr(100 * B["kapsama_2sigma"], 1)
m["SeciciSifir"] = tr(B["secici"]["0.00"])
m["SeciciYirmi"] = tr(B["secici"]["0.20"])
m["SeciciYirmiIyilesme"] = yuzde(B["secici"]["0.00"], B["secici"]["0.20"])

HZ = json.load(open(f"{CIKTI}/hiz.json"))
m["UctanUcaTek"] = tr(HZ["uctan_uca_ms_tek"], 0)
m["UctanUcaTta"] = tr(HZ["uctan_uca_ms_tta"], 0)
m["BellekGB"] = tr(HZ["tepe_bellek_GB_tta"], 2)
m["KodlayiciFpOtuzIki"] = tr(HZ["kodlayici_64_ms_fp32"] / 1000, 2)
m["KodlayiciFpOnAlti"] = tr(HZ["kodlayici_64_ms_fp16"] / 1000, 2)
m["FpOran"] = tr(HZ["kodlayici_64_ms_fp16"] / HZ["kodlayici_64_ms_fp32"], 1)
m["FPSTek"] = tr(1000 / HZ["uctan_uca_ms_tek"], 0)
if os.path.exists(f"{CIKTI}/belirsizlik_karsilastirma.json"):
    BK = json.load(open(f"{CIKTI}/belirsizlik_karsilastirma.json"))
    m["SpLaplace"] = tr(BK["unc"]["laplace_sigma"]["spearman"])
    m["SpTtaUnc"] = tr(BK["unc"]["tta_std"]["spearman"])
    m["SpTtaReg"] = tr(BK["reg"]["tta_std"]["spearman"])
    m["SpBirlesik"] = tr(BK["unc"]["birlesik"]["spearman"])
    for c in OLCUMLER:
        m[f"SpLap{c}"] = tr(BK["unc"]["laplace_sigma"]["olcum_bazli_spearman"][c])
        m[f"SpTtaReg{c}"] = tr(BK["reg"]["tta_std"]["olcum_bazli_spearman"][c])
    for mod in ["reg", "unc"]:
        for ad in BK[mod]:
            if isinstance(BK[mod][ad], dict):
                k = {"tta_std": "Tta", "laplace_sigma": "Lap", "birlesik": "Bir"}[ad]
                m[f"Secici{mod.capitalize()}{k}"] = tr(BK[mod][ad]["secici20_MAE"])

with open(f"{MAKALE}/sonuclar.tex", "w", encoding="utf-8") as f:
    f.write("%% 07_makale_sayilar.py tarafindan otomatik uretildi - elle duzenlemeyin\n")
    for k, v in m.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------------------------------------------------------------- tablolar
with open(f"{MAKALE}/tablo_karsilastirma.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{llcccc}\n\\toprule\n"
            + ("Measurement & Metric & Paper's result & Our replication & Improved & Improved\\\\\n"
               " & & (HAD-VLM \\cite{Huang2026HADVLM}) & (continuous) & (continuous + TTA) & (+ uncertainty)\\\\\n\\midrule\n"
               if EN else
               "Ölçüm & Ölçüt & Makalenin sonucu & Bizim tekrarımız & Geliştirilmiş & Geliştirilmiş\\\\\n"
               " & & (HAD-VLM \\cite{Huang2026HADVLM}) & (sürekli) & (sürekli + TTA) & (+ belirsizlik)\\\\\n\\midrule\n"))
    for c in OLCUMLER:
        for i, k in enumerate(["MAE", "RMSE", "R2", "r"]):
            kad = {"MAE": "MAE (mm)", "RMSE": "RMSE (mm)", "R2": "$R^2$", "r": "$r$"}[k]
            ilk = f"\\multirow{{4}}{{*}}{{{c}}}" if i == 0 else ""
            f.write(f"{ilk} & {kad} & {tr(HAD[c][k])} & {tr(S['reg']['test_tek'][c][k])} & "
                    f"{tr(S['reg']['test_tta'][c][k])} & {tr(S['unc']['test_tta'][c][k])}\\\\\n")
        f.write("\\midrule\n" if c != OLCUMLER[-1] else "\\bottomrule\n")
    f.write("\\end{tabular}\n")

AD = ({"bin": "Discrete (token-like)", "reg": "Continuous", "unc": "Continuous + uncertainty"} if EN else
      {"bin": "Kesikli (token benzeri)", "reg": "Sürekli", "unc": "Sürekli + belirsizlik"})
with open(f"{MAKALE}/tablo_ablation.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{lccccccc}\n\\toprule\n" + ("Configuration" if EN else "Yapılandırma") + " & TTA & "
            + " & ".join(OLCUMLER) + (" & Mean & Endpoint" if EN else " & Ortalama & Uç nokta") + "\\\\\n\\midrule\n")
    for mod in ["bin", "reg", "unc"]:
        for t in ["tek", "tta"]:
            s = S[mod][f"test_{t}"]
            f.write(f"{AD[mod]} & {'\\checkmark' if t == 'tta' else '--'} & " +
                    " & ".join(tr(s[c]["MAE"]) for c in OLCUMLER) +
                    f" & \\textbf{{{tr(s['ORTALAMA_MAE'])}}} & {tr(s['UC_HATA_MM'])}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

with open(f"{MAKALE}/tablo_hiz.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{lcccc}\n\\toprule\n"
            + ("Model & Total param. & Trained param. & Training time & Head latency\\\\\n"
               " & (M) & (M) & (min) & (ms, 1 / 7 variants)\\\\\n\\midrule\n"
               "HAD-VLM \\cite{Huang2026HADVLM} & $\\approx$7,000 & -- & -- (A100) & --\\\\\n"
               if EN else
               "Model & Toplam param. & Eğitilen param. & Eğitim süresi & "
               "Başlık gecikmesi\\\\\n & (M) & (M) & (dk) & (ms, 1 / 7 varyant)\\\\\n\\midrule\n"
               "HAD-VLM \\cite{Huang2026HADVLM} & $\\approx$7.000 & -- & -- (A100) & --\\\\\n"))
    for mod in ["bin", "reg", "unc"]:
        s = S[mod]
        f.write(f"{AD[mod]} & 196 & {tr(s['egitilebilir_param_M'], 1)} & {tr(s['egitim_sure_sn'] / 60, 0)} & "
                f"{tr(s['bas_gecikme_ms'], 1)} / {tr(7 * s['bas_gecikme_ms'], 1)}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

for k, v in m.items():
    print(f"{k:24s} {v}")
