"""Uctan uca hiz ve bellek olcumu (tek goruntu, 4 olcum), GTX 1650.

Olculenler: on isleme, donuk ViT (10 blok), olcum basligi; TTA'siz ve 7 varyantli TTA ile.
Ayrica fp16 ve fp32 donuk kodlayici karsilastirmasi (64 goruntuluk yigin).
Cikti: C:/echonet/ciktilar/hiz.json
"""
import json
import time

import cv2
import pandas as pd
import torch

from ortak import CIKTI, OLCUMLER, TTA, VERI, OlcumBasligi, biomedclip_yukle, donuk_ozellik, goruntu_hazirla, sorgu_vektorleri

clip, tok = biomedclip_yukle("cuda")
trunk = clip.visual.trunk
sorgu = sorgu_vektorleri(clip, tok).cuda()
model = OlcumBasligi(trunk, "unc").cuda().eval()
model.load_state_dict(torch.load(f"{CIKTI}/unc/model.pt"))
img = cv2.imread(f"{VERI}/frames/" + pd.read_csv(f"{VERI}/etiketler.csv").image.iloc[0])


def zamanla(fn, n=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


sonuc = {}
for ad, varyant in [("tek", TTA[:1]), ("tta", TTA)]:
    @torch.no_grad()
    def calistir():
        x = torch.stack([goruntu_hazirla(img, dx, dy, p) for dx, dy, p in varyant]).cuda()
        f = donuk_ozellik(trunk, x)
        for i in range(len(OLCUMLER)):
            model.tahmin(model(f, sorgu[i].expand(len(varyant), -1)))

    @torch.no_grad()
    def sadece_onisleme():
        torch.stack([goruntu_hazirla(img, dx, dy, p) for dx, dy, p in varyant]).cuda()

    torch.cuda.reset_peak_memory_stats()
    sonuc[f"uctan_uca_ms_{ad}"] = zamanla(calistir)
    sonuc[f"onisleme_ms_{ad}"] = zamanla(sadece_onisleme)
    sonuc[f"tepe_bellek_GB_{ad}"] = torch.cuda.max_memory_allocated() / 1e9

x64 = torch.stack([goruntu_hazirla(img)] * 64).cuda()
for ad, amp in [("fp32", False), ("fp16", True)]:
    @torch.no_grad()
    def yigin():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            donuk_ozellik(trunk, x64)
    sonuc[f"kodlayici_64_ms_{ad}"] = zamanla(yigin, n=5)

sonuc["gpu"] = torch.cuda.get_device_name(0)
json.dump(sonuc, open(f"{CIKTI}/hiz.json", "w"), indent=1)
print(json.dumps(sonuc, indent=1))
