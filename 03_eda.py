"""
03_eda.py — ADIM 3: Goruntulere gozle bak, kisayol avla
--------------------------------------------------------
Ne yapar:
  1. Kirik kutularinin boyut dagilimi -> giris cozunurlugu karari
  2. 'text' (L/R isaretcisi) kutulari etiketle korele mi? -> kisayol riski
  3. Goruntu boyutu etiketi ele veriyor mu? -> sizinti kontrolu
  4. Kontak sayfalari (pozitif/negatif/alci/metal/en kucuk kirik)
  5. Kirik konumu isi haritasi -> etiketler anatomik olarak anlamli mi?

Neden: Model kurmadan once veriyi GORMEK sart. GitHub'daki projelerin
atladigi adim tam olarak bu.

Cikti: eda/01..06_*.png
Calistirma: python 03_eda.py   (gerekir: pip install pillow matplotlib)
"""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "archive"
LBL  = ROOT / "folder_structure" / "yolov5" / "labels"
OUT  = HERE / "eda"; OUT.mkdir(exist_ok=True)
FRACTURE, TEXT = 3, 8

df = pd.read_csv(HERE / "index_split.csv", encoding="utf-8")

# ---------- 1) Kutu geometrisi ----------
rows = []
for t in LBL.glob("*.txt"):
    for l in t.read_text().splitlines():
        p = l.split()
        if len(p) == 5:
            rows.append((t.stem, int(float(p[0])), *map(float, p[1:])))
box = pd.DataFrame(rows, columns=["filestem", "cls", "xc", "yc", "w", "h"])
box["area"] = box.w * box.h

fx = box[box.cls == FRACTURE]
print("=== KIRIK KUTUSU BOYUTU (goruntu alanina oran) ===")
print(f"adet: {len(fx)}")
for q in [1, 5, 10, 25, 50, 75, 95]:
    a = np.percentile(fx.area, q)
    print(f"  %{q:<3} alan {100*a:>6.3f}%   ~kenar {100*np.sqrt(a):>5.2f}% "
          f"(512px'de {512*np.sqrt(a):>5.1f}px)")

# ---------- 2) KISAYOL: 'text' isaretcisi etiketle korele mi? ----------
txt = box[box.cls == TEXT].groupby("filestem").agg(
    n_text=("cls", "size"), tx=("xc", "mean"),
    ty=("yc", "mean"), tarea=("area", "mean")).reset_index()
d = df.merge(txt, on="filestem", how="left")
print("\n=== 'text' KUTUSU vs ETIKET ===")
print(d.groupby("fracture_visible")[["n_text", "tx", "ty", "tarea"]].mean().round(4).to_string())
print("\nlateralite dagilimi (etikete gore):")
print(pd.crosstab(d.laterality, d.fracture_visible, normalize="columns").round(3).to_string())

# ---------- 3) SIZINTI: goruntu boyutu etiketi ele veriyor mu? ----------
smp = df.sample(min(4000, len(df)), random_state=42).copy()
dims = [Image.open(p).size for p in smp.img_path]
smp["W"] = [w for w, h in dims]; smp["H"] = [h for w, h in dims]
smp["AR"] = smp.W / smp.H
print("\n=== GORUNTU BOYUTU (4000 ornek) ===")
print(smp[["W", "H"]].describe().loc[["min", "50%", "max"]].round(0).to_string())
print("\nen sik 5 boyut:", smp.groupby(["W", "H"]).size().nlargest(5).to_dict())
print("\netikete gore ortalama boyut:")
print(smp.groupby("fracture_visible")[["W", "H", "AR"]].mean().round(1).to_string())
print("\nmod/kanal:", Image.open(smp.img_path.iloc[0]).mode)

# ---------- 4) Kontak sayfalari ----------
def sheet(sub, title, fname, draw_box=True):
    n = min(8, len(sub))
    if n == 0: return
    fig, ax = plt.subplots(2, 4, figsize=(16, 9))
    for a, (_, r) in zip(ax.ravel(), sub.head(n).iterrows()):
        im = Image.open(r.img_path); W, H = im.size
        a.imshow(im, cmap="gray"); a.axis("off")
        a.set_title(f"{r.age:.0f}y {r.laterality} p{r.projection}"
                    f"{' CAST' if r.cast else ''}{' METAL' if r.metal else ''}", fontsize=9)
        if draw_box:
            for _, b in box[(box.filestem == r.filestem) & (box.cls == FRACTURE)].iterrows():
                a.add_patch(mpatches.Rectangle(((b.xc-b.w/2)*W, (b.yc-b.h/2)*H),
                            b.w*W, b.h*H, fill=False, lw=2, color="red"))
    for a in ax.ravel()[n:]: a.axis("off")
    fig.suptitle(title, fontsize=13); fig.tight_layout()
    fig.savefig(OUT / fname, dpi=90); plt.close(fig)
    print("  yazildi:", fname)

ed = df[df.ed_cohort == 1]
print("\n=== KONTAK SAYFALARI ===")
sheet(ed[ed.fracture_visible == 1].sample(8, random_state=1), "ED KOHORTU - KIRIK (kirmizi kutu)", "01_pozitif.png")
sheet(ed[ed.fracture_visible == 0].sample(8, random_state=1), "ED KOHORTU - KIRIK YOK", "02_negatif.png", False)
sheet(df[df.cast == 1].sample(8, random_state=1), "ALCILI (takip cekimi)", "03_alci.png")
sheet(df[df.metal == 1].sample(8, random_state=1), "IMPLANT", "04_metal.png")
fxs = fx.merge(df, on="filestem")
sheet(fxs.nsmallest(8, "area"), "EN KUCUK KIRIK KUTULARI (zor vakalar)", "05_kucuk_kirik.png")

# ---------- 5) Kirik konumu isi haritasi ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a, (c, ttl) in zip(ax, [(1, "projeksiyon 1"), (2, "projeksiyon 2")]):
    s = fx.merge(df[df.projection == c][["filestem"]], on="filestem")
    a.hexbin(s.xc, 1 - s.yc, gridsize=28, cmap="magma", extent=(0, 1, 0, 1))
    a.set_title(f"{ttl} (n={len(s)})"); a.set_aspect("equal")
fig.suptitle("Kirik kutu merkezlerinin konumu"); fig.tight_layout()
fig.savefig(OUT / "06_konum.png", dpi=90); plt.close(fig)
print("  yazildi: 06_konum.png")
print(f"\nHEPSI BURADA: {OUT}")