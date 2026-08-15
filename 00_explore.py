"""
00_explore.py — ADIM 0: Veriyi tani
------------------------------------
Ne yapar: archive/ klasorunun agacini cikarir, meta.yaml'i okur (sinif isimleri),
dataset.csv'nin kolonlarini gosterir, 20.327 YOLO etiket dosyasini tarayip
sinif dagilimini raporlar.

Neden: "fracture" sinifinin hangi indekste oldugunu TAHMIN ETMEDEN dogrulamak icin.
Yanlis indeks = tum etiket setinin sessizce bozulmasi.

Cikti: sadece ekrana yazar, dosya uretmez.
Calistirma: python 00_explore.py
"""
import os, csv
from pathlib import Path
from collections import Counter

# Script CrackedBoneProject/ icinde, archive/ bir ust klasorde
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "archive"

assert ROOT.is_dir(), f"BULUNAMADI: {ROOT}"
print("ROOT:", ROOT, "\n")

FS = ROOT / "folder_structure"

# ---------- 1) Klasor agaci ----------
print("=== AGAC (derinlik 4) ===")
for root, dirs, files in os.walk(FS):
    rel = os.path.relpath(root, FS)
    depth = 0 if rel == "." else rel.count(os.sep) + 1
    if depth <= 4:
        ext = Counter(os.path.splitext(f)[1].lower() for f in files)
        print(f"[{depth}] {rel[:60]:<60} {len(files):>6}  {dict(ext.most_common(3))}")

# ---------- 2) meta.yaml -> sinif indeksleri ----------
print("\n=== YAML ===")
for y in FS.rglob("*.yaml"):
    print("PATH:", y)
    print(y.read_text(encoding="utf-8", errors="replace"))

# ---------- 3) dataset.csv -> kolonlar ----------
print("=== CSV ===")
csvs = list(ROOT.rglob("*.csv"))
print("bulunan:", [str(c) for c in csvs])
if csvs:
    with open(csvs[0], newline="", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [next(r) for _ in range(3)]
        n = sum(1 for _ in r) + 4
    print("satir sayisi:", n)
    print("kolonlar:", header)
    for row in rows:
        print(dict(zip(header, row)))

# ---------- 4) YOLO etiketleri -> sinif dagilimi ----------
txts = list(FS.rglob("*.txt"))
print(f"\n=== ETIKET TARAMASI ({len(txts)} dosya) ===")
if txts:
    print("ORNEK PATH:", txts[0])
    print(txts[0].read_text().strip()[:300], "\n")

box_per_cls, img_per_cls = Counter(), Counter()
empty = 0
for t in txts:
    lines = [l for l in t.read_text().splitlines() if l.strip()]
    if not lines:
        empty += 1
        continue
    here = set()
    for l in lines:
        c = int(float(l.split()[0]))
        box_per_cls[c] += 1
        here.add(c)
    for c in here:
        img_per_cls[c] += 1

print(f"bos etiket dosyasi: {empty}")
print(f"{'idx':<5}{'kutu':>8}{'goruntu':>10}")
for c in sorted(box_per_cls):
    print(f"{c:<5}{box_per_cls[c]:>8}{img_per_cls[c]:>10}")