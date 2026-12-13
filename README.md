# Ekokardiyografik Ölçümler için Belirsizlik Farkındalıklı Hafif Görüntü-Dil Modeli

Görüntü İşleme dersi projesi (Teknik alan: **27 – Görüntü-dil modelleri**, Uygulama alanı: **32 – Sağlıkta Yapay Zekâ**).

**Temel makale:** D. Huang ve ark., *Beyond Discrete Tokens: Preserving Numerical Continuity in Medical Vision-Language Models*, arXiv:2610.32948, 2026. DOI: [10.48550/arXiv.2610.32948](https://doi.org/10.48550/arXiv.2610.32948)

Bu çalışmada temel makalenin şu hipotezini test ediyoruz: *Tıbbi görüntü-dil modellerinde sayısal ölçümler kesikli tokenler yerine sürekli değerler olarak üretilirse hata azalır.* Makalenin kodu paylaşılmadığı ve 7B parametreli modeli 4 GB'lık GPU'ya sığmadığı için hipotezi BiomedCLIP tabanlı, hafif bir modelle yeniden uyguladık. Makalenin gelecek çalışma olarak bıraktığı **belirsizlik tahminini** ve **test zamanı veri artırmayı (TTA)** ekledik.

## Yöntem

```
Ultrason karesi ──► BiomedCLIP ViT-B/16 (ilk 10 blok donuk, son 2 blok eğitilir) ──► 197 yama tokeni ─┐
                                                                                                        ├─► 2 katmanlı cross-attention ─► çıktı başlığı ─► cetvel uçları (x1,y1,x2,y2)
"LVIDd: left ventricular internal diameter..." ──► PubMedBERT metin kodlayıcı (donuk) ──► sorgu ────────┘
```

Üç çıktı başlığı karşılaştırılır:

| Mod | Açıklama | Rolü |
|---|---|---|
| `bin` | Her koordinat 100 kutucuğa bölünür, sınıflandırma (token benzeri) | Temel makaledeki token modelinin karşılığı |
| `reg` | Koordinatlar sürekli değer olarak tahmin edilir (L1 kaybı) | Temel makalenin fikri (tekrarlama) |
| `unc` | Sürekli değer + her koordinat için belirsizlik (Laplace NLL) | Geliştirme |

Ölçüm uzunluğu, tahmin edilen uç noktalardan ve videonun piksel boyutundan (cm/piksel) mm olarak hesaplanır.

## Sonuçlar (EchoNet-LVH test kümesi, 343 video, ortalama MAE)

| Yapılandırma | TTA'sız | TTA ile |
|---|---|---|
| Kesikli (token benzeri) | 4,12 mm | 3,44 mm |
| Sürekli (tekrarlama) | 3,29 mm | **3,21 mm** (geliştirilmiş) |
| Sürekli + belirsizlik | 3,43 mm | 3,33 mm |
| *Temel makale HAD-VLM (referans)* | *2,08 mm* | – |

- Sürekli çıktı, kesikli çıktıya göre hatayı **%20,1** azaltıyor (temel makale: %21,4–37,6).
- TTA, kesikli modelde %16,4, sürekli modelde %2,4 iyileşme sağlıyor.
- Uçtan uca çıkarım (4 ölçüm): GTX 1650'de TTA'sız 52 ms, TTA ile 261 ms; tepe bellek < 1 GB.
- Belirsizlik başlığı doğruluğu artırmadı ama her ölçüm türünde hatayla pozitif ilişkili bir güven değeri üretti (ölçüm türü içinde Spearman ρ = 0,08–0,19); en belirsiz %20 uzmana yönlendirilince MAE %5 azaldı.
- GTX 1650'de fp16, fp32'den ~5,4 kat **yavaş** çalıştı; tüm deneyler fp32 ile yapıldı.

![Yöntem karşılaştırması](docs/04_yontem_karsilastirma.png)

![Ablation](docs/05_ablation.png)

Ayrıntılı tablolar, ablation ve belirsizlik analizi makalede ve deney raporundadır. Tüm özet grafikler `docs/` klasöründedir (hasta görüntüsü içeren grafikler veri sözleşmesi gereği paylaşılmamıştır).

## Kurulum

Python 3.12 ve NVIDIA GPU (CUDA 12.6) ile test edilmiştir.

```bash
python -m venv venv
venv\Scripts\activate          # Linux/Mac: source venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Betiklerdeki veri ve çıktı klasörleri `ortak.py` içindeki `KOK` değişkeniyle ayarlanır (varsayılan `C:/echonet`).

## Veri

EchoNet-LVH veri seti **bu depoda yoktur**. Araştırma kullanım sözleşmesi verinin ve veriden türetilen dosyaların (kareler, eğitilmiş model ağırlıkları) paylaşılmasını yasaklar. Veriyi edinmek için:

1. https://stanford.redivis.com/datasets/cchq-0srz1fy9a adresinde hesap açın.
2. "AIMI membership" ve "Stanford Research Agreement" adımlarını tamamlayın.
3. `EchoNet-LVH.zip` dosyasını (74 GB) indirin.

## Çalıştırma

```bash
python 01_zip_incele.py  <EchoNet-LVH.zip yolu>   # zip içeriğini incele (isteğe bağlı)
python 02_veri_hazirla.py <EchoNet-LVH.zip yolu>  # ölçüm karelerini çıkar (~3 dk)
python 03_ozellik_cikar.py                         # donuk ViT özelliklerini önbelleğe al (~7 dk)
python 04_egit.py --mod bin                        # kesikli model (~45 dk, GTX 1650)
python 04_egit.py --mod reg                        # sürekli model
python 04_egit.py --mod unc                        # belirsizlikli model
python 05_grafikler.py                             # grafikler ve tablolar
python 08_hiz.py                                   # hız ölçümü
python 09_belirsizlik_analizi.py                   # belirsizlik ölçülerinin karşılaştırması
python 10_kalibrasyon.py                           # prototip için belirsizlik kalibrasyonu (doğrulama kümesi)
python 07_makale_sayilar.py                        # makale için LaTeX sayıları (Türkçe)
DIL=en python 05_grafikler.py                      # İngilizce makale için grafikler
DIL=en python 07_makale_sayilar.py                 # İngilizce makale için sayılar ve tablolar
```

## Prototip (Gradio)

```bash
python 06_uygulama.py          # varsayılan: unc modeli
# tarayıcıda http://127.0.0.1:7860
```

Kullanıcı bir parasternal uzun eksen görüntüsü veya videosu yükler. Uygulama seçilen ölçümlerin cetvellerini çizer, mm değerini, belirsizliğini ve güven etiketini gösterir. **Araştırma prototipidir, klinik kullanım için değildir.**

## Dosyalar

| Dosya | İşlev |
|---|---|
| `ortak.py` | Model, metrikler, ortak ayarlar |
| `01_zip_incele.py` | Zip içeriğini açmadan listeler |
| `02_veri_hazirla.py` | Videolardan ölçüm karelerini ve etiketleri çıkarır |
| `03_ozellik_cikar.py` | Donuk BiomedCLIP bloklarının çıktısını önbelleğe alır (TTA varyantları dahil) |
| `04_egit.py` | Eğitim, doğrulama, test |
| `05_grafikler.py` | Grafikler ve tablolar |
| `06_uygulama.py` | Gradio prototipi |
| `07_makale_sayilar.py` | Makale için LaTeX makroları ve tabloları |
| `08_hiz.py` | Hız ve bellek ölçümü |
| `09_belirsizlik_analizi.py` | Belirsizlik ölçülerinin karşılaştırılması |
| `10_kalibrasyon.py` | Prototip için belirsizlik ölçeği ve güven eşikleri |

## Temel çalışmadan sapmalar

1. Temel makalenin kodu/ağırlıkları paylaşılmadığından yöntem makaledeki açıklamalardan yeniden uygulandı.
2. Vicuna-7B yerine BiomedCLIP (~196M parametre, 34M'si eğitilen) kullanıldı; difüzyon başlığı yerine sürekli regresyon başlığı kullanıldı.
3. Verinin alt kümesi (4.000 eğitim / 600 doğrulama videosu, tüm resmi test kümesi) ve resmi video bazlı bölünme kullanıldı.
4. Uzunluk, uç noktalardan ve bilinen piksel boyutundan hesaplandı.
5. Temel makaledeki servikal omurga röntgen deneyi yapılmadı.

## Yapay zekâ kullanımı

Planlama, kod yazımı, kaynak doğrulama ve metin taslağında Claude (Anthropic) kullanılmıştır. Tüm deneyler yazarın bilgisayarında çalıştırılmış ve sonuçlar gözden geçirilmiştir.

## Kaynaklar

- Duffy G. ve ark., High-Throughput Precision Phenotyping of Left Ventricular Hypertrophy With Cardiovascular Deep Learning, *JAMA Cardiology*, 2022. DOI: [10.1001/jamacardio.2021.6059](https://doi.org/10.1001/jamacardio.2021.6059)
- Zhang S. ve ark., BiomedCLIP, arXiv:2303.00915, 2023. DOI: [10.48550/arXiv.2303.00915](https://doi.org/10.48550/arXiv.2303.00915)
