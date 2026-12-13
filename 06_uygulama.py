"""Calisan prototip: Gradio web arayuzu.

Kullanici bir ekokardiyografi (parasternal uzun eksen) goruntusu veya videosu yukler;
model secilen olcumlerin cetvel uclarini cizer, uzunlugu mm olarak ve belirsizligiyle verir.

Calistirma:
  C:/echonet/venv/Scripts/python.exe 06_uygulama.py  -> http://127.0.0.1:7860
"""
import os
import sys

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch

from ortak import (CIKTI, IMG, OLCUMLER, TTA, OlcumBasligi, biomedclip_yukle, donuk_ozellik, goruntu_hazirla,
                   sorgu_vektorleri)

MOD = sys.argv[1] if len(sys.argv) > 1 else "unc"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
VARSAYILAN_CM_PX = 0.0255     # EchoNet-LVH medyani (1024 genislikli orijinal goruntude)
# Belirsizlik kalibrasyonu (dogrulama kumesinden): sigma olcegi ve olcum bazli guven esikleri
KAL = {"olcek": 1.0, "esik": {c: [1.5, 3.0] for c in OLCUMLER}}
if os.path.exists(f"{CIKTI}/kalibrasyon.json"):
    import json
    KAL = json.load(open(f"{CIKTI}/kalibrasyon.json"))
RENK = {"IVSd": (255, 220, 0), "LVIDd": (0, 220, 0), "LVIDs": (255, 0, 255), "LVPWd": (255, 140, 0)}

clip, tok = biomedclip_yukle(DEV)
trunk = clip.visual.trunk
SORGU = sorgu_vektorleri(clip, tok, DEV).to(DEV)
model = OlcumBasligi(trunk, MOD).to(DEV).eval()
model.load_state_dict(torch.load(f"{CIKTI}/{MOD}/model.pt", map_location=DEV))


@torch.no_grad()
def olc(img_rgb, secilen, tta, cm_px):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    # cm/px degeri 1024 genislik icin verildiyse bu goruntunun cozunurlugune olcekle
    cpp = cm_px * 1024 / W if cm_px > 0 else VARSAYILAN_CM_PX * 1024 / W
    varyantlar = TTA if tta else TTA[:1]
    x = torch.stack([goruntu_hazirla(bgr, dx, dy, p) for dx, dy, p in varyantlar]).to(DEV)
    tok_ = donuk_ozellik(trunk, x)                                   # (V,197,768)
    ciz = img_rgb.copy()
    satirlar = []
    for c in secilen:
        q = SORGU[OLCUMLER.index(c)].expand(len(varyantlar), -1)
        mu, b = model.tahmin(model(tok_, q))
        kay = torch.tensor([[dx, dy, dx, dy] for dx, dy, _ in varyantlar], device=DEV, dtype=torch.float) / IMG
        mu = mu - kay
        if b is not None:
            w = 1 / b ** 2
            m = ((w * mu).sum(0) / w.sum(0)).cpu().numpy()
            s = torch.sqrt(b.mean(0) ** 2 + (mu.var(0) / 2 if len(mu) > 1 else 0)).cpu().numpy()
        else:
            m, s = mu.mean(0).cpu().numpy(), None
        p1 = (m[0] * W, m[1] * H)
        p2 = (m[2] * W, m[3] * H)
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L = np.hypot(dx, dy)
        uzunluk = L * cpp * 10
        satir = {"Olcum": c, "Deger (mm)": round(float(uzunluk), 1)}
        if s is not None:
            gx, gy = dx / (L + 1e-6) * W, dy / (L + 1e-6) * H
            sig = np.sqrt(gx ** 2 * 2 * (s[0] ** 2 + s[2] ** 2) + gy ** 2 * 2 * (s[1] ** 2 + s[3] ** 2)) * cpp * 10
            sig = float(sig) * KAL["olcek"]
            e1, e2 = KAL["esik"][c]
            satir["Belirsizlik (+/- mm, 1 sigma)"] = round(sig, 1)
            satir["Guven"] = "Yuksek" if sig < e1 else ("Orta" if sig < e2 else "Dusuk - uzman kontrolu onerilir")
        satirlar.append(satir)
        t = max(2, W // 300)
        cv2.line(ciz, tuple(map(int, p1)), tuple(map(int, p2)), RENK[c], t)
        for p in (p1, p2):
            cv2.circle(ciz, tuple(map(int, p)), t + 2, RENK[c], -1)
        cv2.putText(ciz, f"{c} {uzunluk:.1f}mm", (int(p2[0]) + 6, int(p2[1])), 0, W / 1400, RENK[c], max(1, t // 2))
    return ciz, pd.DataFrame(satirlar)


def video_kare(video, kare_no):
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(kare_no), max(n - 1, 0)))
    ok, img = cap.read()
    cap.release()
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if ok else None


def olc_arayuz(kaynak, img, video, kare_no, secilen, tta, cm_px):
    """Olc dugmesi: Video sekmesi aciksa videonun secili karesini, degilse yuklenen goruntuyu olcer."""
    if kaynak == "video":
        if video is None:
            raise gr.Error("Önce bir video yükleyin.")
        img = video_kare(video, kare_no)
    if img is None:
        raise gr.Error("Önce bir görüntü yükleyin.")
    if not secilen:
        raise gr.Error("En az bir ölçüm seçin.")
    return olc(img, secilen, tta, cm_px)


def video_yuklendi(video):
    if video is None:
        return gr.update(), None
    n = int(cv2.VideoCapture(video).get(cv2.CAP_PROP_FRAME_COUNT))
    return gr.update(maximum=max(n - 1, 1), value=0), video_kare(video, 0)


with gr.Blocks(title="Ekokardiyografi Olcum Asistani") as demo:
    gr.Markdown(
        "# Ekokardiyografi Ölçüm Asistanı (BiomedCLIP tabanlı görüntü-dil modeli)\n"
        "Parasternal uzun eksen görüntüsü veya videosu yükleyin. Model seçilen ölçümlerin cetvel uçlarını "
        "tahmin eder; **belirsizlik** değeri yüksekse sonuç uzman kontrolü gerektirir.\n\n"
        "⚠️ Araştırma prototipidir; klinik kullanım için değildir.")
    with gr.Row():
        with gr.Column():
            kaynak = gr.State("goruntu")
            with gr.Tab("Görüntü") as sekme_goruntu:
                giris = gr.Image(type="numpy", label="Ultrason karesi")
            with gr.Tab("Video") as sekme_video:
                video = gr.Video(label="Ekokardiyografi videosu")
                kare = gr.Slider(0, 1, step=1, label="Kare numarası")
            secim = gr.CheckboxGroup(OLCUMLER, value=["IVSd", "LVIDd", "LVPWd"], label="Ölçümler")
            tta = gr.Checkbox(value=True, label="Test-time augmentation (TTA)")
            cmpx = gr.Number(value=VARSAYILAN_CM_PX, label="Piksel boyutu (cm/piksel, 1024 genişlik için)")
            btn = gr.Button("Ölç", variant="primary")
        with gr.Column():
            cikti = gr.Image(label="Sonuç")
            tablo = gr.Dataframe(label="Ölçümler")
    video.change(video_yuklendi, video, [kare, giris])
    kare.release(video_kare, [video, kare], giris)
    sekme_goruntu.select(lambda: "goruntu", None, kaynak)
    sekme_video.select(lambda: "video", None, kaynak)
    btn.click(olc_arayuz, [kaynak, giris, video, kare, secim, tta, cmpx], [cikti, tablo])
    ornekler = sorted(os.listdir(f"{CIKTI}/ornekler")) if os.path.isdir(f"{CIKTI}/ornekler") else []
    if ornekler:
        gr.Examples([[f"{CIKTI}/ornekler/{o}"] for o in ornekler], inputs=giris)

if __name__ == "__main__":
    demo.launch()
