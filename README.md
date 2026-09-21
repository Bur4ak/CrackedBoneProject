<div align="right">

**🇹🇷 Türkçe** · [🇬🇧 English](README.en.md)

</div>

# 🦴 Acil Servis Röntgen Triyaj Asistanı

**Çocuk el bileği röntgenlerinde kırık için öncelik skoru üreten bir triyaj sistemi.**
Teşhis koymaz — acil serviste bekleyen röntgen kuyruğunu "önce şuna bak" diye sıralar.
Nihai karar her zaman hekimindir.

---

> ### TL;DR
>
> | | |
> |---|---|
> | **İç test** (Graz, mühürlü) | AUROC **0,969** · duyarlılık **%94,0** · özgüllük **%88,2** |
> | **Triyaj kazancı** | Kırıklı vaka ortalama **25,4 sıra** öne çekiliyor — teorik tavanın **%94'ü** |
> | **%10 prevalansta** | İlk 10 okumada kırıkların **%87,3'ü** bulunuyor (FIFO: %10,1) |
> | **Isı haritası isabeti** | Yüksek skorlu vakalarda tepe nokta **%76,3** gerçek kırık kutusunda — şansın **35 katı** |
> | **Dış doğrulama** (FracAtlas, Bangladeş) | AUROC **0,58** — model kendi merkezinin dışına **genellenmiyor** |
>
> Son satır bir başarısızlık değil, projenin **ana bulgusu**. Çoğu benzer proje bu ölçümü hiç yapmaz.

<sub>**EN:** A triage system that ranks pediatric wrist radiographs by fracture priority score. Not a diagnostic tool. Internal test AUROC 0.969 (sens 94.0% at a threshold locked on validation); Grad-CAM peak falls inside the true fracture box 76.3% of the time in the high-score band (chance: 1.9%); external validation on an independent dataset from a different country drops to AUROC 0.58 — reported openly as the project's central finding.</sub>

---

## Neden bu proje farklı

GitHub'da "MURA ile %85 doğruluk" yapan yüzlerce proje var. Bu projeyi ayıran model mimarisi değil, **metodoloji**:

| | |
|---|---|
| 🎯 **Duyarlılık sabitlendi** | Eşik %95 duyarlılığa göre validasyonda **kilitlendi**, test setinde asla yeniden ayarlanmadı |
| ⏱️ **Metrik doğruluk değil, zaman** | 100 tetkiklik gece nöbeti kuyruğu simüle edildi; ölçülen şey *kazanılan zaman* |
| 🌍 **Dış doğrulama yapıldı** | Farklı ülke/hastane/cihaz. Sonuç kötü çıktı ve **olduğu gibi raporlandı** |
| 🔍 **Kısayollar avlandı** | Alçı, implant, L/R işaretçisi, lateralite dengesizliği — tespit edildi ve **ablasyonla ölçüldü** |
| 📍 **Açıklama doğrulandı** | Isı haritasının doğru bölgeyi gösterip göstermediği şans tabanına karşı ölçüldü |
| 📉 **Hatalar analiz edildi** | Kaçırılan vakalar sınıflandırıldı, görselleriyle raporlandı |

---

## 📊 Sonuçlar

### İç test — mühürlü, tek sefer açıldı

869 tetkik / 743 hasta. Eşik validasyonda kilitlendi (`t = 0,1283`), test üzerinde **hiçbir ayar yapılmadı**.

| Metrik | Validasyon | **Test** |
|---|---|---|
| AUROC (tetkik) | 0,9755 | **0,9694** `[0,957–0,981]` |
| Duyarlılık | %95,0 | **%94,0** `[%91,7–%96,3]` |
| Özgüllük | %89,1 | **%88,2** `[%85,2–%91,2]` |
| PPV / NPV | %88,2 / %95,4 | **%87,3 / %94,5** |

Duyarlılıktaki düşüş **önceden tahmin edilmişti**: eşik validasyonda tam %95'i tutturacak şekilde seçildiği için yeni veride bir miktar kayıp beklenir. Güven aralığı %95'i kapsıyor.

![ROC ve PR eğrisi](runs/baseline_convnext_ed/figs/09_roc_pr.png)

**Duyarlılık–özgüllük ödünleşimi (validasyon):**

| Hedef duyarlılık | Eşik | Özgüllük | PPV | İşaretlenen |
|---|---|---|---|---|
| %90,0 | 0,3200 | %95,7 | %94,8 | %44,0 |
| %92,5 | 0,1960 | %94,4 | %93,5 | %45,9 |
| **%95,0** | **0,1283** | **%89,1** | **%88,2** | **%49,9** |
| %97,5 | 0,0726 | %63,7 | %69,9 | %64,6 |
| %99,0 | 0,0608 | %46,8 | %61,6 | %74,4 |

%95'ten %97,5'e çıkmak özgüllüğün dörtte birini yiyor. **%95 tercihi bu dirseğin üstünde duruyor** — keyfî değil.

---

### 🔢 Skor ne anlama geliyor? — ampirik bant tablosu

Kalibre olasılık soyut bir sayı. Asıl anlamı, o skoru alan görüntülerde **radyoloğun ne sıklıkta kırık bildirdiği**:

| Skor bandı | Görüntü | Kırıklı | Kırıksız | **Gözlenen oran** | %95 GA |
|---|---|---|---|---|---|
| ≥ 0,90 | 585 | 575 | 10 | **%98,3** | %96,9–99,1 |
| 0,50 – 0,90 | 38 | 25 | 13 | %65,8 | %49,9–78,8 |
| 0,13 – 0,50 | 111 | 45 | 66 | %40,5 | %31,9–49,8 |
| < 0,13 | 919 | 37 | 882 | **%4,0** | %2,9–5,5 |

Ayrım keskin ve monoton. Alt bant, "düşük öncelik skoru kırık olmadığı anlamına gelmez" uyarısının sayısal karşılığı: **919 görüntünün 37'sinde gerçekten kırık vardı.**

Arayüz ve PDF raporu bu cümleyi her vakada gösterir — "%98,3" değil, *"bu skoru alan 585 görüntünün 575'inde radyolog kırık bildirdi."*

---

### ⏱️ Triyaj simülasyonu — asıl çıktı

100 tetkiklik gece nöbeti kuyruğu, 2000 tekrar, tetkik başına 4 dk okuma varsayımı.

![Kuyruk ilerleme eğrisi](runs/baseline_convnext_ed/figs/11_lift_curve.png)

Sol grafikte model eğrisi, ilk ~38 tetkike kadar **mükemmel sıralama eğrisiyle neredeyse çakışıyor.**

**Gözlenen prevalansta (%46,4):**

| | Model | FIFO | Fark |
|---|---|---|---|
| Kırıklı vakanın ort. sırası | **25,1** | 50,5 | **+25,3 sıra** |
| Kırıkların %80'ine ulaşma | **37,2** | 79,4 | +42,2 sıra |
| İlk 25 okumada bulunan kırık | **%54,3** | %24,9 | +29,4 puan |

Mükemmel sıralama bu prevalansta ortalamayı en fazla 23,5'e indirebilir. Model 25,1'e indiriyor — **elde edilebilir kazancın %94'ü.**

**Prevalans düştükçe kazanç büyüyor:**

![Prevalans duyarlılık analizi](runs/baseline_convnext_ed/figs/12_prevalence.png)

| Prevalans | İlk 10 okumada bulunan kırık | Kırıkların %50'sine ulaşma |
|---|---|---|
| %46 | %21,7 *(FIFO %9,9)* | 23. sıra *(FIFO 49,3)* |
| %30 | %33,3 | 15. sıra |
| %20 | %50,0 | 10. sıra |
| **%10** | **%87,3** *(FIFO %10,1)* | **5. sıra** *(FIFO 45,6)* |

> ⚠️ **Dürüstlük notu:** Nöbetin toplam süresi değişmiyor — 100 tetkik yine 400 dakika. Kazanç, kırıklı vakaların *ne zaman* görüldüğünde. Ayrıca düşük prevalans, aynı test pozitiflerinden yeniden örneklenerek simüle edildi; gerçek düşük-prevalanslı bir kuyruk muhtemelen daha silik kırıklar içerir, yani bu rakamlar iyimser olabilir.

---

### 📍 Isı haritası doğru yeri mi gösteriyor?

Arayüz kutu çiziyor — ama gerçekten kırığın olduğu yeri mi işaretliyor? Ölçüldü.
**Metrik:** ısı haritasının tepe noktası, radyoloğun çizdiği kırık kutusunun içine düşüyor mu?

**Şans tabanı kritik:** kırık kutuları görüntünün ortalama **%1,9'unu** kaplar. Bu taban olmadan hiçbir isabet oranı yorumlanamaz.

![Lokalizasyon isabeti](runs/baseline_convnext_ed/figs/19_localization.png)

| Skor bandı | n | Tam isabet | Gevşek (%25 genişletilmiş) |
|---|---|---|---|
| **≥ 0,90** | 608 | **%76,3** | **%94,7** |
| 0,50–0,90 | 13 | %15,4 | %38,5 |
| 0,13–0,50 | 15 | %26,7 | %40,0 |
| < 0,13 (kaçan) | 70 | %4,3 | %4,3 |

**Genel: %67,0 tam isabet — şansın 35 katı.**

İki bulgu önemli:

1. **Kutu, güvenilmesi gereken yerde güvenilir.** Kuyruğun tepesindeki vakalarda tepe nokta dört seferde üçünde gerçek kırığın *içine*, yirmi seferde on dokuzunda yakınına düşüyor.
2. **Açıklama, tahminle birlikte çöküyor.** Model kırığı bulamadığında (skor < 0,13) isabet %4,3 — şans seviyesi. Yani sistem yanlış bir yeri kendinden emin şekilde işaretlemiyor. Bir açıklanabilirlik yönteminden istenen davranış tam olarak budur.

![Lokalizasyon örnekleri](runs/baseline_convnext_ed/figs/20_loc_examples.png)

Alt sıradaki "ıska"ların çoğunda tepe nokta kutunun **hemen kenarında** — yanlış anatomide değil, sınırın birkaç piksel dışında. Gevşek isabetin %94,7'ye fırlaması bunu doğruluyor.

**Bu ölçüm bir ürün kararına dönüştü:** arayüz artık skor eşiğin altındaysa **kutu göstermiyor**, "model belirgin bir odak bulamadı" yazıyor.

---

### 🧪 Alçı kısayolu — ablasyon (tahmin tutmadı)

**İddia:** *"Alçılı görüntülerle eğitseydik model 'alçı görürsem kırık de' kısayolunu öğrenirdi."*
Aynı mimari/hiperparametre/seed ile tüm veriyle (13.897 görüntü, ED kohortunun 1,93 katı) ikinci bir model eğitilip aynı ED test setinde karşılaştırıldı.

| ED test seti | ED kohortu ile eğitilen | Tüm veri ile eğitilen |
|---|---|---|
| AUROC (görüntü) | 0,9649 | **0,9699** |
| AUROC (tetkik) | 0,9694 | 0,9701 |

**İddia desteklenmedi.** Fark, test AUROC'unun güven aralığının (±0,012) çok altında — pratikte eşitler. Alçılı veri modeli bozmuyor.

**Ama kısayol sondası bambaşka bir şey buldu:**

![Alçı ablasyonu](runs/baseline_convnext_ed/figs/18_ablation.png)

| Kırıksız görüntülerde ortanca skor | n | ED modeli | Tüm veri modeli |
|---|---|---|---|
| alçısız & kırıksız | 977 | 0,012 | 0,023 |
| **ALÇILI & kırıksız** | 38 | **0,856** | **0,989** |

**Her iki model de alçılı-kırıksız görüntülere neredeyse kesin "kırık" diyor.** Tüm veri modeli için bu beklenen (eğitimde alçılıların %95,9'u kırıklıydı). ED modeli hiç alçı görmediği halde 0,856 veriyor — kısayolu öğrenmemiş ama alçılı görüntü onun için **dağılım dışı**.

**Sonuç bir dağıtım gereksinimi:** gerçek bir acil servis kuyruğuna takip çekimleri karışır ve karıştığında sistem onları tepeye koyar — zaten teşhis almış hastalar acil vakaların önüne geçer. **Kuyruğa girmeden önce `initial_exam` filtresi veya alçı sınıflandırıcısı ile ayıklanmalıdır.**

*(38 alçılı-kırıksız görüntü az; etki büyük olduğu için anlamlı ama tek başına dayanak değil.)*

---

### 🔎 Yanlış negatif analizi

![Kaçırılan pozitifler](runs/baseline_convnext_ed/figs/10_fn_gallery.png)

| | Kaçırılan (20) | Yakalanan (382) |
|---|---|---|
| `diagnosis_uncertain` | **%30,0** | %2,1 |
| Min. kutu alanı (yüzdelik) | 33,6 | 38,1 |
| Ortanca yaş | 11,6 | 10,6 |

**15 kat zenginleşme:** model, radyoloğun da emin olamadığı vakalarda tereddüt ediyor. Hatalar rastgele değil.

Başlangıçtaki hipotez — *"küçük kırıkları kaçırıyoruzdur"* — **veriyle çürütüldü**: kutu boyutu iki grupta aynı.

---

### 📐 Kalibrasyon

Ham sigmoid çıktıları aşırı özgüvenli. Üç yöntem 5-katlı CV ile **out-of-fold** karşılaştırıldı:

![Güvenilirlik diyagramı](runs/baseline_convnext_ed/figs/08_reliability.png)

| Yöntem | OOF ECE | Brier | AUROC | Benzersiz skor |
|---|---|---|---|---|
| Ham | 0,0494 | 0,0569 | 0,9755 | 284/868 |
| **Platt** ✅ | 0,0300 | 0,0527 | 0,9748 | **566/868** |
| Isotonic | **0,0172** | **0,0494** | 0,9701 | ⚠️ **49/868** |

Isotonic daha iyi kalibre ediyor **ama** 868 tetkiki 49 farklı skora eziyor — sıralı kuyrukta bu "önceliği eşit" demek. Ürün sıralama olduğu için **Platt seçildi: kalibrasyondan biraz feda edip sıralamayı koruyoruz.**

---

## 🌍 Dış doğrulama — ve dürüst başarısızlık

**FracAtlas** (Bangladeş, 3 hastane, 4.083 görüntü, CC-BY 4.0). Eğitimde asla kullanılmadı. Kilitli eşik ve kalibratörle, **hiçbir ayar yapılmadan**:

![Dış doğrulama ROC](runs/baseline_convnext_ed/figs/13_external_roc.png)

| Kohort | n | Kırık | AUROC |
|---|---|---|---|
| `hand` (ana) | 1.538 | %28,6 | **0,579** `[0,546–0,612]` |
| Tüm vücut bölgeleri | 4.083 | %17,6 | 0,572 |

**AUROC 0,969 → 0,579.** Şansın biraz üstü.

### Teşhis: sıralama mı, kalibrasyon mu?

Bu ayrım baştan planlanmıştı. FracAtlas üzerinde **yeniden kalibre edilseydi** bile %95 duyarlılıkta özgüllük yalnızca **%8,6**. Yani sorun kalibrasyon kayması değil — **sıralama bilgisi yok.**

### Boru hattı hatası mı, gerçek bulgu mu?

Skor neyle korele? (Spearman, `hand` kohortu)

```
KIRIK ETİKETİ      ρ = +0,123   ← en güçlü sinyal, ama zayıf
siyah dolgu oranı  ρ = −0,042
ölçek faktörü      ρ = +0,007
görüntü alanı      ρ = +0,046
```

Format değişkenlerinin hepsi sıfıra yakın → **ön işleme sahte sinyal üretmiyor.** Gerçek bir genelleme başarısızlığı.

### Neden? — ölçülen alan farkları

![Alan farkı](runs/baseline_convnext_ed/figs/16_domain_gap.png)

Üst sıra Graz (eğitim), alt sıra FracAtlas. **Aynı şeye bakmıyorlar.**

| | Graz | FracAtlas |
|---|---|---|
| Ortalama parlaklık | 102,3 | **42,6** |
| Keskinlik (gradyan) | 2,87 | **1,58** |
| Büyütülen görüntü oranı | %1,3 | **%66,1** |
| Kırık kutusu (medyan alan) | %1,648 | **%0,401** |

> ⚠️ **Kohort uyuşmazlığı — önemli çekince:** FracAtlas'ta `hand=1` etiketi "görüntüde üst ekstremite var" demek; **bilek yakın çekimi değil.** Alt sıradaki görüntülerde dirsek, göğüs kafesi ve tek dosyada iki ayrı çekim var. Bu nedenle 0,58 rakamı **merkez değişimine dayanıklılığı ölçmez** — kadraj, vücut bölgesi ve merkez farkını birlikte ölçer.
>
> Ayrıca FracAtlas'ta yaş anonimleştirilmiş, dolayısıyla pediatrik alt küme çıkarılamıyor.

![Alt gruplar](runs/baseline_convnext_ed/figs/14_external_subgroups.png)

---

## 📁 Veri

### GRAZPEDWRI-DX — eğitim/validasyon/test
[Figshare](https://doi.org/10.6084/m9.figshare.14825193) · 20.327 görüntü · 10.699 tetkik · 6.091 hasta · Graz/Avusturya · CC-BY 4.0

- **Etiket doğrulaması:** YOLO `fracture` kutuları ile CSV `fracture_visible` **%100 uyumlu** (6.777 negatif / 13.550 pozitif, tek uyuşmazlık yok)
- **Sınıf indeksi:** `fracture = 3` — 0 değil (`boneanomaly, bonelesion, foreignbody, fracture, metal, …`)
- Cihaz: 20.215 Siemens / 112 Agfa → fiilen tek merkez
- Yaş: 0,2–19, ortanca 11,2

### FracAtlas — dış doğrulama, eğitimde ASLA kullanılmadı
[Figshare](https://doi.org/10.6084/m9.figshare.22363012) · 4.083 görüntü · 717 kırıklı · Bangladeş · CC-BY 4.0

### ED kohortu

Tüm veride kırık oranı %66,7, ama bu acil servis dağılımı değil: verinin yarısı takip çekimi ve **alçılı görüntülerin %95,9'u kırıklı.**

```
initial_exam = 1  &  cast = 0  &  metal = 0   →   10.842 görüntü, prevalans %42,0
```

Ablasyon (yukarıda) bu kohortun doğruluk kazandırmadığını ama geçerlilik alanını net tanımladığını gösterdi.

---

## 🔬 Yöntem ve tasarım kararları

| Karar | Gerekçe |
|---|---|
| **Hasta bazlı split** (70/15/15) | 6.091 hastadan 10.699 tetkik çıkıyor; aynı çocuk hem ilk çekimde hem kontrolde var. Sızıntı `assert` ile kanıtlandı |
| **Triyaj birimi = tetkik**, skor = projeksiyonların max'ı | Hekim iki projeksiyona birden bakar. Tetkiklerin %6,3'ünde kırık yalnızca bir projeksiyonda görünüyor |
| **Letterbox 384×640** | Aspect dağılımı 0,34–0,93; doğrudan resize verinin %26'sını yamultuyordu. Geometri kaydediliyor, koordinat dönüşümü QC ile doğrulandı |
| **Yüzdelik pencereleme** (%0,5–99,5) | Görüntüler 16-bit ve her birinde doygun beyaz pikseller var. Sabit aralık yerine görüntünün kendi dağılımı |
| **`text` maskeleme + hflip** | Kırıklıların %57,6'sı sol bilek → gömülü L/R harfi bedava sinyal olurdu. Çift kilit |
| **`diagnosis_uncertain` eğitimden çıkarıldı**, val/test'te kaldı | Radyoloğun emin olamadığı 0'lar kaçırılmış silik kırık olabilir; modele "kesin sağlam" öğretmek %95 duyarlılık hedefinin tersine iter |
| **Label smoothing YOK** | Kalibrasyon açıkça yapılıyor; smoothing olasılıkları yapay olarak 0,5'e çeker |
| **Eşik altında kutu gösterilmiyor** | Ölçüm: o bantta isabet %4,3 = şans seviyesi. Güvenilmeyecek bir açıklamayı göstermemek daha dürüst |

**Model:** ConvNeXt-Tiny (timm, ImageNet ön-eğitimli, `in_chans=1`), 384×640, AdamW, 12 epoch, bf16 autocast.

![EDA — kırık konumu](eda/06_konum.png)

Kırık kutu merkezleri: projeksiyon 1'de iki tepe (radius + ulna yan yana), projeksiyon 2'de tek merkezi tepe (kemikler üst üste). **Etiketler anatomik olarak tutarlı.**

---

## 🖥️ Arayüz

```bash
streamlit run 11_app.py
```

Röntgenler yüklenir → öncelik skoruna göre sıralı kuyruk → her vakada ampirik oran, ilgi bölgesi kutusu ve ısı haritası → tek tuşla PDF rapor.

**PDF raporu:** kapak sayfası, skor çubuklu özet tablo, vaka başına sayfa, sonda metodoloji eki (bant tablosu, doğrulama, sınırlar). Tamamen **deterministik** — aynı girdi her zaman aynı raporu üretir.

**Opsiyonel yapay zekâ açıklaması (Ollama, yerel):** kullanıcı skorların ne anlama geldiğini sorabilir. Model **röntgeni görmez**, yalnızca ölçülmüş sayıları okur; tanı ifadesi, anatomi tarifi ve tedavi tavsiyesi istem düzeyinde yasaklanmıştır. PDF rapora dahil edilmez.

**Örnek çalıştırma** (12 tetkiklik test kuyruğu, `12_demo_queue.py`):

```
#   Skor    Gerçek    Dosya
1   0.998   KIRIK ✅   5909_...073
2   0.998   KIRIK ✅   3600_...006
3   0.996   KIRIK ✅   5909_...037
4   0.995   KIRIK ✅   4206_...276
5   0.986   KIRIK ✅   0349_...897
6   0.241   KIRIK ✅   3414_...650
7   0.171   temiz  ⚠️  4268_...900   (diagnosis_uncertain = 1)
8   0.152   KIRIK ✅   4206_...248
9-23 ≤0.122  temiz (15 görüntü)
```

7 kırığın 7'si de ilk 8'de. **Tetkik seviyesinde ilk 5 sıra = 5 kırıklı tetkiğin tamamı.**
Tek yanlış alarm, radyoloğun da emin olamadığı vaka.

Aynı bileğin iki projeksiyonu ayrı skorlandı: `0349_1` → L1 (kırık yok) **0,116**, L2 (kırık var) **0,986**.
Model hastanın genel görünümünden değil, **görüntüden** karar veriyor.

---

## ⚙️ Kurulum

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> RTX 50 serisi (Blackwell, `sm_120`) **cu128** derlemesi gerektirir; aksi halde
> `no kernel image for sm_120` hatası alınır.

**Veri yerleşimi:**

```
BonesCrackDetect/
├── archive/                 GRAZPEDWRI-DX (15,2 GB)
├── fracatlas/               FracAtlas (323 MB)
└── CrackedBoneProject/      ← script'ler burada
```

**Çalıştırma sırası:**

```bash
python 00_explore.py           # veri keşfi, sınıf indekslerini doğrula
python 01_index.py             # ana indeks + etiket çapraz kontrolü
python 02_split.py             # hasta bazlı split + ED kohortu
python 03_eda.py               # görsel inceleme, kısayol avı
python 04_preprocess.py        # 16-bit → letterbox önbellek (~1 dk)
python 05_train_baseline.py    # ConvNeXt-Tiny eğitimi (~10 dk, RTX 5070 Ti)
python 06_calibrate.py         # Platt kalibrasyon + %95 duyarlılık eşiği
python 07_triage_sim.py        # mühürlü test + kuyruk simülasyonu
python 08_external_fracatlas.py
python 09_external_eval.py     # dış doğrulama
python 10_domain_gap.py        # alan farkı teşhisi
python 13_ablation.py          # alçı kısayolu ablasyonu (~13 dk)
python 14_localization.py      # ısı haritası isabeti (~2 dk)
python 15_band_stats.py        # ampirik bant oranları
python 12_demo_queue.py        # demo kuyruğu hazırla
streamlit run 11_app.py        # arayüz
```

> Model ağırlıkları (`best.pt`, ~112 MB) GitHub'ın dosya sınırını aştığı için repoda yok.
> `05_train_baseline.py` ile ~10 dakikada yeniden üretilir.

---

## 📂 Yapı

```
CrackedBoneProject/
├── 00_explore.py … 10_domain_gap.py    ardışık işlem hattı
├── 13_ablation.py, 14_localization.py, 15_band_stats.py
├── 12_demo_queue.py                    adil test kuyruğu üretici
├── calib.py                            kalibratör sınıfları (ortak modül)
├── 11_app.py                           Streamlit arayüzü + PDF rapor
├── requirements.txt, LICENSE (MIT)
├── eda/                                01–07 keşif görselleri
└── runs/
    ├── ablation_results.json
    └── baseline_convnext_ed/
        ├── log.csv, config.json
        ├── calibration.json            kalibratör parametreleri + eşik
        ├── band_stats.json             ampirik bant oranları
        ├── localization.json           ısı haritası isabeti
        ├── triage_results.json
        ├── external_results.json
        └── figs/                       08–20 sonuç görselleri
```

---

## ⚠️ Bilinen sınırlar

- **Kapsam:** yalnızca 0–19 yaş çocuk el bileği. Yetişkin, kalça, omuz, bacak için **geçerli değil**
- **Tek merkez:** Graz/Avusturya, ağırlıklı Siemens. Dış doğrulama başarısız oldu (yukarıda)
- **Alçılı/implantlı takip çekimleri geçerlilik alanı dışında.** Ölçüldü: her iki model de bu görüntülere yüksek skor veriyor. Kuyruğa girmeden ayıklanmalıdır
- **Açık büyüme plakaları** kırığa benzer; yetişkin anatomisinde davranış bilinmiyor
- **bf16 niceleme:** logitler bfloat16'da hesaplandığı için 869 tetkikte 275 benzersiz skor; en büyük plato 16 tetkik (kuyruğun tepesinde, etkisi sınırlı)
- **Isı haritası** 12×20'lik kaba bir Grad-CAM'dir; kırığın yerini işaretlemez, modelin baktığı bölgeyi gösterir. İsabet ölçüldü (%76,3 yüksek bantta) ama düşük bantta şans seviyesindedir
- **Simülasyon varsayımları:** sabit okuma süresi, kesintisiz kuyruk, FIFO = rastgele sıra. Model klinik bağlamı (mekanizma, muayene bulgusu) görmüyor; gerçek hekim görür

---

## 🚫 Etik

- Bu sistem **teşhis koymaz** ve hekimin yerine geçmez
- Çıktı **"öncelik skoru"** olarak adlandırılır, "kırık var" olarak değil
- Düşük öncelik skoru kırık olmadığı anlamına gelmez — ölçüldü: en düşük bantta **%4,0** kırık var
- Kaçırılan vakalar gizlenmez, analiz edilip raporlanır
- Veri setinin sınırları her raporda ve arayüzde açıkça belirtilir
- Yapay zekâ açıklaması röntgene erişemez ve tanı ifadesi kullanamaz

---

## 📚 Atıf

**GRAZPEDWRI-DX** — Nagy, E. et al. *A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning.* Scientific Data 9, 222 (2022). CC-BY 4.0.

**FracAtlas** — Abedeen, I. et al. *FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs.* Scientific Data 10, 521 (2023). CC-BY 4.0.

---

## 📄 Lisans

Kod **MIT** lisansıyla dağıtılır — bkz. [LICENSE](LICENSE).

Figürlerdeki röntgen görüntüleri yukarıdaki iki veri setinden alınmıştır; ikisi de **CC-BY 4.0** lisanslıdır ve anonimleştirilmiş olarak yayımlanmıştır. Veri setlerinin kendisi bu repoda **yer almaz**; ilgili Figshare bağlantılarından indirilmelidir.

> ⚠️ Bu yazılım bir araştırma/portföy projesidir. **Tıbbi cihaz değildir**, klinik kullanım için onaylanmamıştır ve hekim kararının yerine geçmez.
