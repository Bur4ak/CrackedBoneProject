"""
04_preprocess.py — ADIM 4 (v2): 16-bit PNG -> 8-bit LETTERBOX onbellek
-----------------------------------------------------------------------
v1 -> v2 DEGISIKLIGI: dogrudan resize yerine LETTERBOX.
Sondaj gosterdi ki goruntulerin %26'sinin aspect'i hedeften %25+ sapiyor
(dagilim 0.34 - 0.93; ortalama 0.6 iki ucu gizliyordu). Dogrudan resize
verinin dortte birini ciddi bicimde yamultuyordu -> hekime gosterilecek
isi haritalari bozuk olurdu, YOLO asamasiyla geometri uyusmazdi.

Ne yapar (her goruntu icin):
  1. Yuzdelik pencereleme (%0.5-%99.5) ile 16-bit -> 8-bit
     (her goruntude doygun 65535 pikseller var: isaretciler/cilt kenari.
      %99.5 kirpma bunlari temizliyor)
  2. Aspect'i KORUYARAK 384x640 icine sigdir, kalani siyahla doldur
     (kolimasyon kenarlari zaten siyah)
  3. Gomulu L/R isaretcilerini (YOLO sinif 8) cevre medyaniyla maskele
     (lateralite kisayolu: kiriklilarin %57.6'si sol)
  4. Geometriyi kaydet: orig_w, orig_h, new_w, new_h, pad_x, pad_y
     -> ileride YOLO etiketlerini ayni donusumle uretecegiz

KOORDINAT DONUSUMU (orijinal normalize -> onbellek normalize):
  xc' = (xc * new_w + pad_x) / TW      w' = w * new_w / TW
  yc' = (yc * new_h + pad_y) / TH      h' = h * new_h / TH
QC gorseli kirik kutularini BU donusumle cizer -> donusumun dogruluk testi.

Cikti: C:\\bone_cache\\img640\\*.png + index_cache.csv + eda/07_qc_onbellek.png
Calistirma: python 04_preprocess.py   (~1 dk; YARIDA KESME, tum dosyalar
ayni gecirmeli yoksa eski/yeni geometri karisir)
"""
from pathlib import Path
import numpy as np, pandas as pd, time
from PIL import Image
import concurrent.futures as cf

HERE  = Path(__file__).resolve().parent
ROOT  = HERE.parent / "archive"
LBL   = ROOT / "folder_structure" / "yolov5" / "labels"

CACHE = Path(r"C:\bone_cache\img640")   # <<< ONEDRIVE DISINDA OLMALI
TW, TH = 384, 640
P_LO, P_HI = 0.5, 99.5
FRACTURE, TEXT = 3, 8


def load_boxes(stem):
    out = {}
    for l in (LBL / f"{stem}.txt").read_text().splitlines():
        p = l.split()
        if len(p) == 5:
            out.setdefault(int(float(p[0])), []).append(tuple(map(float, p[1:])))
    return out


def to_canvas(box, g):
    """Orijinal normalize kutu -> onbellek normalize kutu.
    g: (new_w, new_h, pad_x, pad_y). YOLO etiket uretimi de BUNU kullanacak."""
    xc, yc, w, h = box
    nw, nh, px, py = g
    return ((xc * nw + px) / TW, (yc * nh + py) / TH, w * nw / TW, h * nh / TH)


def process(args):
    stem, src, dst, tboxes = args
    try:
        a = np.asarray(Image.open(src)).astype(np.float32)
        if a.ndim == 3:
            a = a.mean(2)
        H0, W0 = a.shape

        # --- 1) pencereleme ---
        lo, hi = np.percentile(a, [P_LO, P_HI])
        if hi <= lo:
            hi = lo + 1.0
        a = np.clip((a - lo) / (hi - lo), 0, 1) * 255.0

        # --- 2) letterbox ---
        s = min(TW / W0, TH / H0)
        nw, nh = max(1, round(W0 * s)), max(1, round(H0 * s))
        small = Image.fromarray(a.astype(np.uint8), "L").resize((nw, nh), Image.LANCZOS)
        canvas = np.zeros((TH, TW), np.uint8)
        px, py = (TW - nw) // 2, (TH - nh) // 2
        canvas[py:py+nh, px:px+nw] = np.asarray(small)

        # --- 3) text maskeleme (canvas koordinatlarinda, cevre medyani) ---
        for xc, yc, w, h in tboxes:
            x0 = px + int((xc - w/2) * nw); x1 = px + int(np.ceil((xc + w/2) * nw))
            y0 = py + int((yc - h/2) * nh); y1 = py + int(np.ceil((yc + h/2) * nh))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(TW, x1), min(TH, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            mx, my = max(4, (x1-x0)//4), max(4, (y1-y0)//4)
            ex0, ey0 = max(0, x0-mx), max(0, y0-my)
            ex1, ey1 = min(TW, x1+mx), min(TH, y1+my)
            ring = canvas[ey0:ey1, ex0:ex1].astype(np.float32).copy()
            ring[y0-ey0:y1-ey0, x0-ex0:x1-ex0] = np.nan
            f = np.nanmedian(ring)
            canvas[y0:y1, x0:x1] = np.uint8(0 if np.isnan(f) else f)

        Image.fromarray(canvas, "L").save(dst)
        return stem, True, W0, H0, nw, nh, px, py, ""
    except Exception as e:
        return stem, False, -1, -1, -1, -1, -1, -1, repr(e)


if __name__ == "__main__":          # Windows'ta ProcessPoolExecutor icin ZORUNLU
    df = pd.read_csv(HERE / "index_split.csv", encoding="utf-8")
    CACHE.mkdir(parents=True, exist_ok=True)

    # ---- SONDAJ ----
    print("=== SONDAJ (300 goruntu) ===")
    s = df.sample(300, random_state=0)
    mx, ars = [], []
    for p in s.img_path:
        a = np.asarray(Image.open(p))
        mx.append(a.max()); ars.append(a.shape[1] / a.shape[0])
    mx, ars = np.array(mx), np.array(ars)
    print(f"ham max: min={mx.min()} medyan={np.median(mx):.0f} max={mx.max()}")
    print(f"aspect (W/H): %1={np.percentile(ars,1):.3f} medyan={np.median(ars):.3f} "
          f"%99={np.percentile(ars,99):.3f}  (letterbox hepsini bozulmadan tasir)")

    # ---- ISLEME ----
    print(f"\n=== ISLEME -> {CACHE} ===")
    boxes = {st: load_boxes(st) for st in df.filestem}
    jobs = [(r.filestem, r.img_path, str(CACHE / f"{r.filestem}.png"),
             boxes[r.filestem].get(TEXT, [])) for r in df.itertuples()]
    t0, res = time.time(), []
    with cf.ProcessPoolExecutor() as ex:
        for i, r in enumerate(ex.map(process, jobs, chunksize=32), 1):
            res.append(r)
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)}  {time.time()-t0:.0f}s")
    bad = [r for r in res if not r[1]]
    print(f"basarili {len(res)-len(bad)} | hatali {len(bad)} | {time.time()-t0:.0f}s")
    for b in bad[:5]:
        print("  HATA:", b[0], b[-1])
    assert not bad, "hatali goruntuler var, yukarida listelendi"

    # ---- geometriyi index'e yaz ----
    geo = pd.DataFrame([r[:8] for r in res],
                       columns=["filestem", "ok", "orig_w", "orig_h",
                                "new_w", "new_h", "pad_x", "pad_y"]).drop(columns="ok")
    df = df.merge(geo, on="filestem", how="left")
    df["cache_path"] = df.filestem.map(lambda s: str(CACHE / f"{s}.png"))
    df.to_csv(HERE / "index_cache.csv", index=False, encoding="utf-8")
    tot = sum(f.stat().st_size for f in CACHE.glob("*.png")) / 1e9
    print(f"onbellek boyutu: {tot:.2f} GB | index_cache.csv geometri kolonlariyla yazildi")

    # ---- QC: donusturulmus kutular onbellekte hizali mi? ----
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.patches as mp
    (HERE / "eda").mkdir(exist_ok=True)
    q = df[(df.ed_cohort == 1) & (df.fracture_visible == 1)].sample(6, random_state=3)
    fig, ax = plt.subplots(2, 6, figsize=(18, 10))
    for j, (_, r) in enumerate(q.iterrows()):
        g = (r.new_w, r.new_h, r.pad_x, r.pad_y)
        # ust sira: HAM goruntu + orijinal kutular
        im = np.asarray(Image.open(r.img_path)); H, W = im.shape[:2]
        ax[0, j].imshow(im, cmap="gray"); ax[0, j].axis("off")
        ax[0, j].set_title("HAM 16-bit", fontsize=8)
        for xc, yc, w, h in boxes[r.filestem].get(FRACTURE, []):
            ax[0, j].add_patch(mp.Rectangle(((xc-w/2)*W, (yc-h/2)*H), w*W, h*H,
                                            fill=False, lw=1.6, color="red"))
        # alt sira: ONBELLEK + DONUSTURULMUS kutular
        im2 = np.asarray(Image.open(r.cache_path))
        ax[1, j].imshow(im2, cmap="gray"); ax[1, j].axis("off")
        ax[1, j].set_title("ONBELLEK (letterbox)", fontsize=8)
        for b in boxes[r.filestem].get(FRACTURE, []):
            xc, yc, w, h = to_canvas(b, g)
            ax[1, j].add_patch(mp.Rectangle(((xc-w/2)*TW, (yc-h/2)*TH), w*TW, h*TH,
                                            fill=False, lw=1.6, color="red"))
    fig.suptitle("QC v2: pencereleme + letterbox + text maske + KOORDINAT DONUSUMU")
    fig.tight_layout(); fig.savefig(HERE / "eda" / "07_qc_onbellek.png", dpi=95)
    print("QC: eda/07_qc_onbellek.png  <- kutular alt sirada da kirigin ustundeyse donusum dogru")