"""EchoNet-LVH.zip'i acmadan icerigini inceler.

Kullanim:
    C:\\echonet\\venv\\Scripts\\python.exe 01_zip_incele.py C:\\veri\\EchoNet-LVH.zip
"""
import sys
import zipfile
from collections import Counter

zip_yolu = sys.argv[1]
with zipfile.ZipFile(zip_yolu) as z:
    uyeler = z.infolist()
    print(f"Toplam dosya: {len(uyeler)}")

    # Klasor ve uzanti dagilimi
    klasorler = Counter(u.filename.split("/")[0] if "/" in u.filename else "(kok)" for u in uyeler)
    uzantilar = Counter(u.filename.rsplit(".", 1)[-1].lower() for u in uyeler if "." in u.filename)
    print("\nKlasorler:", dict(klasorler))
    print("Uzantilar:", dict(uzantilar))

    # Video disindaki dosyalar (CSV vb.)
    print("\nVideo olmayan dosyalar:")
    for u in uyeler:
        if not u.filename.lower().endswith((".avi", ".mp4")) and not u.is_dir():
            print(f"  {u.filename}  ({u.file_size / 1e6:.1f} MB)")

    # CSV dosyalarinin ilk satirlari
    for u in uyeler:
        if u.filename.lower().endswith(".csv"):
            print(f"\n=== {u.filename} (ilk 8 satir) ===")
            with z.open(u) as f:
                for i, satir in enumerate(f):
                    print(satir.decode("utf-8", "replace").rstrip())
                    if i >= 7:
                        break
