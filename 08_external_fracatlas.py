"""
08_external_fracatlas.py — ADIM 8a: Dis dogrulama setini tani
---------------------------------------------------------------
v1 -> v2 DUZELTMELERI (ilk calistirmada ortaya cikan 2 veri sorunu):

  1) BOZUK JPEG: en az bir dosya eksik bayt ile bitiyor
     ("image file is truncated"). PIL varsayilan olarak reddediyor.
     -> ImageFile.LOAD_TRUNCATED_IMAGES = True ile tolere ediliyor ve
        BUTUN dosyalar taranip kac tanesinin bozuk oldugu raporlaniyor.

  2) CIFT DOSYA ADI: klasorlerde 719 + 3366 = 4085 JPG var ama CSV'de
     4083 satir. Yani 2 dosya adi HEM Fractured HEM Non_fractured
     klasorunde bulunuyor. v1 sozluge yazarken sonraki oncekini eziyordu
     -> sahte "uyumsuzluk" uretiyordu.
     -> v2 CSV'yi otorite kabul edip dosyayi ETIKETIN gosterdigi
        klasorden aliyor, cakismalari ayrica listeliyor.

BILINEN ALAN KAYMALARI (raporlanacak):
  1. Yas ANONIMLESTIRILMIS -> pediatrik filtre yapilamaz (model 0-19 gordu)
  2. DICOM -> JPG: 8-bit, baskasinin pencerelemesinden gecmis
  3. 'text' (L/R isaretci) etiketi yok -> maskeleme yapilamaz
  4. Farkli ulke (Banglades), 3 hastane, farkli cihazlar
  5. hand kohortu bilek + parmaklari kapsar; model sadece BILEK gordu
  6. multiscan: tek dosyada birden fazla cekim yan yana

Cikti: fracatlas_index.csv
Calistirma: python 08_external_fracatlas.py
"""
import os
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True      # bozuk JPEG'leri tolere et

HERE = Path(__file__).resolve().parent
FA = HERE.parent / "fracatlas"
if not (FA / "dataset.csv").exists():
    cands = list(FA.rglob("dataset.csv")) if FA.exists() else []
    if cands:
        FA = cands[0].parent
assert FA.exists(), f"BULUNAMADI: {FA}"
print("FracAtlas kok:", FA, "\n")

# ---------- 1) dataset.csv ----------
df = pd.read_csv(FA / "dataset.csv", encoding="utf-8-sig")
df.columns = [c.strip() for c in df.columns]
df["stem"] = df["image_id"].astype(str).str.replace(r"\.(jpg|png)$", "", regex=True)
print(f"=== dataset.csv: {len(df)} satir ===")

# ---------- 2) VUCUT BOLGESI x KIRIK ----------
print("\n=== VUCUT BOLGESI x KIRIK ===")
print(f"{'bolge':<12}{'goruntu':>9}{'kirik':>8}{'oran':>8}")
for c in ["hand", "leg", "hip", "shoulder", "mixed"]:
    s = df[df[c] == 1]
    print(f"{c:<12}{len(s):>9}{int(s.fractured.sum()):>8}{100*s.fractured.mean():>7.1f}%")
print(f"{'TUMU':<12}{len(df):>9}{int(df.fractured.sum()):>8}{100*df.fractured.mean():>7.1f}%")

# ---------- 3) CIFT DOSYA ADI TESPITI ----------
by_stem = defaultdict(list)
for p in (FA / "images").rglob("*.jpg"):
    by_stem[p.stem].append(p)
dups = {k: v for k, v in by_stem.items() if len(v) > 1}
print(f"\n=== DOSYA ESLESTIRME ===")
print(f"diskteki JPG: {sum(len(v) for v in by_stem.values())} | benzersiz isim: {len(by_stem)}")
print(f"AYNI ISIM BIRDEN FAZLA KLASORDE: {len(dups)}")
for k, v in list(dups.items())[:5]:
    lab = df.loc[df.stem == k, "fractured"]
    print(f"  {k}: {[p.parent.name for p in v]}  | csv fractured={lab.iloc[0] if len(lab) else '?'}")

def resolve(stem, fx):
    """CSV etiketini otorite kabul et: dosyayi dogru klasorden sec."""
    cands = by_stem.get(stem, [])
    if not cands:
        return None
    want = "Fractured" if fx == 1 else "Non_fractured"
    for p in cands:
        if p.parent.name == want:
            return str(p)
    return str(cands[0])          # klasor uymuyorsa yine de dosyayi ver

df["img_path"] = [resolve(s, f) for s, f in zip(df.stem, df.fractured)]
print(f"eslesen: {df.img_path.notna().sum()} / {len(df)}")

df["folder"] = df.img_path.map(lambda p: Path(p).parent.name if p else None)
mismatch = df[(df.folder == "Fractured") != (df.fractured == 1)]
print(f"klasor-etiket uyumsuzlugu (cozumden sonra): {len(mismatch)}")
if len(mismatch):
    print(mismatch[["image_id", "fractured", "folder"]].head().to_string(index=False))

# ---------- 4) BUTUNLUK TARAMASI (tum dosyalar) ----------
print(f"\n=== BUTUNLUK TARAMASI ({len(df)} dosya, ~1 dk) ===")
rows, broken = [], []
for i, r in enumerate(df.itertuples(), 1):
    try:
        im = Image.open(r.img_path)
        a = np.asarray(im)
        rows.append((r.stem, im.mode, im.size[0], im.size[1], int(a.max()), int(a.min())))
    except Exception as e:
        broken.append((r.stem, repr(e)[:70]))
        rows.append((r.stem, None, np.nan, np.nan, np.nan, np.nan))
    if i % 1000 == 0:
        print(f"  {i}/{len(df)}")
meta = pd.DataFrame(rows, columns=["stem", "mode", "W", "H", "pix_max", "pix_min"])
df = df.merge(meta, on="stem", how="left")

print(f"BOZUK/UYARILI dosya: {len(broken)}")
for b in broken[:5]:
    print("  ", b[0], b[1])
print("(LOAD_TRUNCATED_IMAGES=True ile okunabilenler 'bozuk' sayilmadi)")

# ---------- 5) GORUNTU OZELLIKLERI ----------
ok = df[df.W.notna()]
ars = (ok.W / ok.H).values
print(f"\n=== GORUNTU OZELLIKLERI ({len(ok)} dosya) ===")
print("mod/kanal:", dict(Counter(ok["mode"])))
print(f"piksel max: medyan {ok.pix_max.median():.0f}  (8-bit ise <=255)")
print(f"genislik : %5={np.percentile(ok.W,5):.0f} medyan={ok.W.median():.0f} %95={np.percentile(ok.W,95):.0f}")
print(f"yukseklik: %5={np.percentile(ok.H,5):.0f} medyan={ok.H.median():.0f} %95={np.percentile(ok.H,95):.0f}")
print(f"aspect W/H: %5={np.percentile(ars,5):.3f} medyan={np.median(ars):.3f} %95={np.percentile(ars,95):.3f}")
print(f"  GRAZPEDWRI: aspect medyan 0.558 | letterbox hedefi 0.600")
print(f"  aspect'i >1.0 olan (YATAY goruntu): {100*(ars>1).mean():.1f}%  <- bilekte neredeyse yoktu")

print("\naspect, alt gruplara gore:")
for c in ["hand", "leg", "hip", "shoulder", "multiscan"]:
    s = ok[ok[c] == 1]
    if len(s):
        a = (s.W/s.H).values
        print(f"  {c:<11} n={len(s):>5}  medyan aspect {np.median(a):.3f}  yatay %{100*(a>1).mean():.0f}")

# ---------- 6) YOLO etiketleri ----------
ydir = FA / "Annotations" / "YOLO"
ytxt = sorted(ydir.glob("*.txt")) if ydir.exists() else []
print(f"\n=== YOLO ETIKETLERI ===")
print(f"dosya: {len(ytxt)}  (4083 etiket + muhtemelen classes.txt)")
extra = [p.name for p in ytxt if not p.stem.startswith("IMG")]
if extra:
    print("IMG* olmayan dosyalar:", extra[:5])
cls_c, areas = Counter(), []
for t in ytxt:
    if not t.stem.startswith("IMG"):
        continue
    for l in t.read_text().splitlines():
        q = l.split()
        if len(q) == 5:
            cls_c[int(float(q[0]))] += 1
            areas.append(float(q[3]) * float(q[4]))
print(f"toplam kutu: {sum(cls_c.values())} | sinif dagilimi: {dict(cls_c)}")
if areas:
    areas = np.array(areas)
    print("kutu alani (goruntu alanina oran):")
    for q in [10, 25, 50, 75, 90]:
        a = np.percentile(areas, q)
        print(f"  %{q:<3} alan {100*a:>6.3f}%  ~kenar {100*np.sqrt(a):>5.2f}%")
    print("  GRAZPEDWRI kirik medyani: alan %1.648, kenar %12.84")

# ---------- 7) ANA KOHORT ----------
h = df[df.hand == 1]
h_clean = h[(h.multiscan == 0) & (h.hardware == 0)]
print(f"\n=== DIS DOGRULAMA KOHORTLARI ===")
print(f"{'hand (tumu)':<28}{len(h):>6} goruntu  kirik %{100*h.fractured.mean():.1f}")
print(f"{'hand & !multiscan & !hardware':<28}{len(h_clean):>6} goruntu  kirik %{100*h_clean.fractured.mean():.1f}")
print(f"{'TUM VUCUT BOLGELERI':<28}{len(df):>6} goruntu  kirik %{100*df.fractured.mean():.1f}")
print("\nANA olcum: hand kohortu (ayni vucut bolgesi, farkli ulke/cihaz/yas)")
print("IKINCIL : tum bolgeler -> modelin KAPSAM DISI davranisi (beklenti: kotu)")

# ---------- 8) Kaydet ----------
keep = ["image_id", "stem", "img_path", "fractured", "fracture_count",
        "hand", "leg", "hip", "shoulder", "mixed", "hardware", "multiscan",
        "frontal", "lateral", "oblique", "mode", "W", "H"]
df[keep].to_csv(HERE / "fracatlas_index.csv", index=False, encoding="utf-8")
print(f"\nKAYDEDILDI: fracatlas_index.csv ({len(df)} satir)")