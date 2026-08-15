"""
01_index.py — ADIM 1: Ana indeks tablosu
-----------------------------------------
Ne yapar: YOLO etiketleri + dataset.csv + PNG yollarini TEK bir tabloda birlestirir.
Iki bagimsiz etiket kaynagini (YOLO sinif 3 kutusu vs CSV fracture_visible)
capraz kontrol eder. Karistiricilari (cast/metal/initial_exam) raporlar.

Neden: Hedef degiskenimizin dogrulugunu egitimden ONCE kanitlamak icin.
Iki kaynak uyusmuyorsa etiket mantigimizda hata var demektir.

Cikti: index_master.csv
Calistirma: python 01_index.py   (gerekir: pip install pandas)
"""
from pathlib import Path
from collections import Counter
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "archive"
assert ROOT.is_dir(), f"BULUNAMADI: {ROOT}"

LBL = ROOT / "folder_structure" / "yolov5" / "labels"
FRACTURE = 3                      # 00_explore.py ile DOGRULANDI
NAMES = ['boneanomaly', 'bonelesion', 'foreignbody', 'fracture', 'metal',
         'periostealreaction', 'pronatorsign', 'softtissue', 'text']

# ---------- 1) YOLO etiketleri ----------
recs, box_c, img_c = [], Counter(), Counter()
empty = 0
for t in LBL.glob("*.txt"):
    lines = [l for l in t.read_text().splitlines() if l.strip()]
    if not lines:
        empty += 1
    here = Counter(int(float(l.split()[0])) for l in lines)
    box_c.update(here)
    img_c.update(here.keys())
    recs.append({"filestem": t.stem,
                 "yolo_fx_boxes": here[FRACTURE],
                 "yolo_fx": int(here[FRACTURE] > 0),
                 "n_boxes": len(lines)})
yolo = pd.DataFrame(recs)

print("=== SINIF DAGILIMI ===")
print(f"toplam etiket dosyasi: {len(yolo)} | tamamen bos: {empty}")
print(f"{'idx':<4}{'isim':<20}{'kutu':>8}{'goruntu':>9}{'%':>7}")
for c in range(9):
    print(f"{c:<4}{NAMES[c]:<20}{box_c[c]:>8}{img_c[c]:>9}{100*img_c[c]/len(yolo):>6.1f}%")

# ---------- 2) Goruntu yollari (4 parcaya bolunmus) ----------
img_map = {p.stem: str(p) for part in sorted(ROOT.glob("images_part*"))
                          for p in part.glob("*.png")}
print(f"\nbulunan PNG: {len(img_map)}")

# ---------- 3) CSV ----------
meta = pd.read_csv(ROOT / "dataset.csv", encoding="utf-8-sig")   # BOM temizligi
meta.columns = [c.strip() for c in meta.columns]
for c in ["cast", "metal", "fracture_visible", "diagnosis_uncertain",
          "osteopenia", "initial_exam"]:
    meta[c] = meta[c].fillna(0).astype(int)

df = meta.merge(yolo, on="filestem", how="outer", indicator=True)
print("\n=== ESLESME ===")
print(df["_merge"].value_counts().to_dict())
df["img_path"] = df["filestem"].map(img_map)
print("goruntusu bulunamayan:", df["img_path"].isna().sum())
df = df.drop(columns="_merge")

# ---------- 4) KRITIK: iki etiket kaynagi uyusuyor mu? ----------
print("\n=== YOLO(sinif 3) vs CSV(fracture_visible) ===")
ct = pd.crosstab(df["yolo_fx"], df["fracture_visible"],
                 rownames=["yolo_fx"], colnames=["csv_fx"])
print(ct)
n = len(df)
agree = (df["yolo_fx"] == df["fracture_visible"]).sum()
print(f"uyum: {agree}/{n} = {100*agree/n:.2f}%")
print("\nUYUSMAYANLARDAN ORNEKLER:")
mism = df[df["yolo_fx"] != df["fracture_visible"]]
if len(mism):
    print(mism[["filestem", "yolo_fx", "yolo_fx_boxes", "fracture_visible",
                "diagnosis_uncertain", "cast", "metal",
                "ao_classification"]].head(8).to_string(index=False))

# ---------- 5) Karistiricilar ----------
print("\n=== KARISTIRICILAR (goruntu sayisi) ===")
for c in ["cast", "metal", "osteopenia", "diagnosis_uncertain", "initial_exam"]:
    print(f"{c:<22}{df[c].sum():>7}  ({100*df[c].mean():.1f}%)")

print("\ncast=1 olanlarda kirik orani  :", f"{df.loc[df['cast']==1,'fracture_visible'].mean():.3f}")
print("cast=0 olanlarda kirik orani  :", f"{df.loc[df['cast']==0,'fracture_visible'].mean():.3f}")
print("metal=1 olanlarda kirik orani :", f"{df.loc[df['metal']==1,'fracture_visible'].mean():.3f}")

# ---------- 6) Hasta / tetkik yapisi ----------
df["study_uid"] = df["patient_id"].astype(str) + "_" + df["study_number"].astype(str)
print("\n=== YAPI ===")
print("goruntu :", len(df))
print("tetkik  :", df["study_uid"].nunique())
print("hasta   :", df["patient_id"].nunique())
print("\ntetkik basina goruntu:")
print(df.groupby("study_uid").size().value_counts().sort_index().head(8).to_string())

st = df.groupby("study_uid")["fracture_visible"].agg(["min", "max", "size"])
split = st[(st["min"] == 0) & (st["max"] == 1)]
print(f"\nPROJEKSIYONLARI CELISEN TETKIK: {len(split)} / {len(st)} ({100*len(split)/len(st):.1f}%)")
print("  -> bir projeksiyonda kirik gorunuyor, digerinde gorunmuyor")
print(f"tetkik seviyesi kirik orani : {st['max'].mean():.3f}")
print(f"goruntu seviyesi kirik orani: {df['fracture_visible'].mean():.3f}")

# ---------- 7) Tek merkez mi? ----------
print("\n=== CIHAZ ===")
print(df["device_manufacturer"].value_counts(dropna=False).head().to_string())
print("\nyas:", f"{df['age'].min():.1f} - {df['age'].max():.1f}, ortanca {df['age'].median():.1f}")
print("cinsiyet:", df["gender"].value_counts().to_dict())
print("projeksiyon:", df["projection"].value_counts().to_dict())

# ---------- 8) Kaydet ----------
out = HERE / "index_master.csv"
df.to_csv(out, index=False, encoding="utf-8")
print(f"\nKAYDEDILDI: {out}  ({len(df)} satir, {len(df.columns)} kolon)")