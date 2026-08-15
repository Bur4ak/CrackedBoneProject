"""
10_domain_gap.py — ADIM 8c: Dis dogrulama cokusunun teshisi
-------------------------------------------------------------
DURUM: FracAtlas'ta AUROC 0.579 (ic testte 0.969). Skor dagilimi
kirikli/kiriksiz AYRIMSIZ sekilde 0.9-1.0'a yigilmis -> kademeli
bozulma degil, DAGILIM DISI DOYMA gorunumu.
Yeniden kalibrasyon da kurtarmiyor (%95 duyarlilikta ozgulluk %8.6)
-> sorun kalibrasyon kaymasi degil, siralama bilgisinin yoklugu.

SORU: Bu gercek bir genelleme basarisizligi mi, yoksa bizim on isleme
hattimiz FracAtlas'i mi bozuyor? Ikisi de mumkun ve ikisini KARISTIRMAK
kotu sonucu gizlemek kadar yanlis olur. Once BAKIYORUZ, sonra karar.

SUPHE: Graz 547x1004'ten KUCULTULEREK 348x640 oluyor (yumusama, az dolgu).
FracAtlas'in yarisi 373x454'ten BUYUTULEREK 384x467 oluyor + alt/ust
86'sar px SIYAH DOLGU. JPEG sikistirma izleri buyutmeyle belirginlesiyor.

Ne yapar:
  1. Iki onbellekten yan yana gorsel karsilastirma (poz/neg)
  2. Piksel istatistikleri: ortalama, std, dolgu orani, kenar keskinligi
  3. Logit dagilimi: ic test vs dis (doymanin nerede oldugu)
  4. Olcek dagilimi: buyutulen mi kucultulen mi
  5. Aktivasyon vs meta-degiskenler: skor neyle korele?
     (dolgu orani, olcek faktoru, goruntu boyutu -> icerikle mi,
      formatla mi ilgili oldugunu soyler)

Cikti: figs/16_domain_gap.png, 17_score_drivers.png
Calistirma: python 10_domain_gap.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = Path(__file__).resolve().parent
RUN  = HERE / "runs" / "baseline_convnext_ed"
FIG  = RUN / "figs"; FIG.mkdir(parents=True, exist_ok=True)
TW, TH = 384, 640
SEED = 42


def stats(path):
    a = np.asarray(Image.open(path), dtype=np.float32)
    pad = float((a == 0).mean())                       # siyah dolgu + kolimasyon
    body = a[a > 0]
    if body.size == 0:
        body = a
    gy = np.abs(np.diff(a, axis=0)).mean()             # dikey gradyan = keskinlik
    gx = np.abs(np.diff(a, axis=1)).mean()
    return dict(mean=float(body.mean()), std=float(body.std()),
                pad=pad, sharp=float((gx + gy) / 2),
                sat=float((a > 250).mean()))


if __name__ == "__main__":
    graz = pd.read_csv(HERE / "index_cache.csv", encoding="utf-8")
    gt = graz[(graz.split == "test") & (graz.ed_cohort == 1)].copy()
    fx = pd.read_csv(RUN / "preds_external.csv", encoding="utf-8")
    ext = fx[fx.hand == 1].copy()
    tj = json.loads((RUN / "triage_results.json").read_text())
    pt = pd.read_csv(RUN / "preds_test.csv", encoding="utf-8")

    rng = np.random.default_rng(SEED)

    # ---------- 1) GORSEL KARSILASTIRMA ----------
    gpos = gt[gt.fracture_visible == 1].sample(3, random_state=1)
    gneg = gt[gt.fracture_visible == 0].sample(3, random_state=1)
    epos = ext[ext.fractured == 1].sample(3, random_state=1)
    eneg = ext[ext.fractured == 0].sample(3, random_state=1)

    fig, ax = plt.subplots(2, 6, figsize=(17, 11))
    for j, (_, r) in enumerate(list(gpos.iterrows()) + list(gneg.iterrows())):
        ax[0, j].imshow(np.asarray(Image.open(r.cache_path)), cmap="gray", vmin=0, vmax=255)
        ax[0, j].axis("off")
        ax[0, j].set_title(f"GRAZ {'KIRIK' if r.fracture_visible else 'temiz'}\n"
                           f"{r.orig_w:.0f}x{r.orig_h:.0f} -> {r.new_w:.0f}x{r.new_h:.0f}",
                           fontsize=8)
    for j, (_, r) in enumerate(list(epos.iterrows()) + list(eneg.iterrows())):
        ax[1, j].imshow(np.asarray(Image.open(r.cache_path)), cmap="gray", vmin=0, vmax=255)
        ax[1, j].axis("off")
        s = min(TW / r.W, TH / r.H)
        ax[1, j].set_title(f"FRACATLAS {'KIRIK' if r.fractured else 'temiz'}\n"
                           f"{r.W:.0f}x{r.H:.0f} olcek x{s:.2f}  p={r.cal:.2f}", fontsize=8)
    fig.suptitle("ONBELLEK KARSILASTIRMASI — ust: Graz (egitim alani), alt: FracAtlas (dis)",
                 fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "16_domain_gap.png", dpi=100); plt.close(fig)
    print("yazildi: figs/16_domain_gap.png")

    # ---------- 2) PIKSEL ISTATISTIKLERI ----------
    ng = min(400, len(gt)); ne = min(400, len(ext))
    G = pd.DataFrame([stats(p) for p in gt.cache_path.sample(ng, random_state=SEED)])
    E = pd.DataFrame([stats(p) for p in ext.cache_path.sample(ne, random_state=SEED)])

    print(f"\n=== PIKSEL ISTATISTIKLERI (Graz n={ng} / FracAtlas n={ne}) ===")
    print(f"{'':<22}{'GRAZ':>12}{'FRACATLAS':>12}{'FARK':>10}")
    for k, lbl in [("mean", "ortalama parlaklik"), ("std", "kontrast (std)"),
                   ("pad", "siyah piksel orani"), ("sharp", "keskinlik (gradyan)"),
                   ("sat", "doymus (>250) oran")]:
        g, e = G[k].median(), E[k].median()
        print(f"{lbl:<22}{g:>12.3f}{e:>12.3f}{e-g:>+10.3f}")

    # ---------- 3) OLCEK ----------
    gs = np.minimum(TW / gt.orig_w, TH / gt.orig_h)
    es = np.minimum(TW / ext.W, TH / ext.H)
    print(f"\n=== OLCEK FAKTORU (1'den buyuk = BUYUTME) ===")
    print(f"Graz     : medyan {np.median(gs):.3f}  buyutulen %{100*(gs>1).mean():.1f}")
    print(f"FracAtlas: medyan {np.median(es):.3f}  buyutulen %{100*(es>1).mean():.1f}")

    # ---------- 4) LOGIT DAGILIMI + SKOR SURUCULERI ----------
    ext["scale"] = es.values
    ext["pad_frac"] = [stats(p)["pad"] for p in ext.cache_path]
    ext["area"] = ext.W * ext.H

    print(f"\n=== LOGIT DAGILIMI ===")
    print(f"{'':<14}{'%5':>9}{'medyan':>9}{'%95':>9}")
    print(f"{'Graz test':<14}{np.percentile(pt.rank_score,5):>9.2f}"
          f"{np.median(pt.rank_score):>9.2f}{np.percentile(pt.rank_score,95):>9.2f}")
    print(f"{'FracAtlas':<14}{np.percentile(ext.logit,5):>9.2f}"
          f"{np.median(ext.logit):>9.2f}{np.percentile(ext.logit,95):>9.2f}")

    print(f"\n=== SKOR NEYLE KORELE? (FracAtlas hand, Spearman) ===")
    print("  icerikle mi (kirik etiketi) yoksa FORMATLA mi (dolgu/olcek/boyut)?")
    for c, lbl in [("fractured", "KIRIK ETIKETI  <- olmasi gereken"),
                   ("pad_frac", "siyah dolgu orani"), ("scale", "olcek faktoru"),
                   ("area", "goruntu alani"), ("W", "genislik"), ("H", "yukseklik"),
                   ("multiscan", "multiscan"), ("hardware", "implant")]:
        if c in ext.columns:
            r = ext[["logit", c]].corr(method="spearman").iloc[0, 1]
            print(f"  {lbl:<32} rho = {r:+.3f}")

    # ---------- 5) grafik ----------
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax[0, 0].hist(pt.rank_score, bins=50, alpha=.6, density=True, label="Graz test")
    ax[0, 0].hist(ext.logit, bins=50, alpha=.6, density=True, label="FracAtlas hand")
    ax[0, 0].set_xlabel("logit"); ax[0, 0].set_ylabel("yogunluk")
    ax[0, 0].set_title("Logit dagilimi: dis set doyuyor mu?"); ax[0, 0].legend()

    ax[0, 1].hist(G["sharp"], bins=40, alpha=.6, density=True, label="Graz")
    ax[0, 1].hist(E["sharp"], bins=40, alpha=.6, density=True, label="FracAtlas")
    ax[0, 1].set_xlabel("ortalama gradyan (keskinlik)"); ax[0, 1].set_title("Doku/keskinlik farki")
    ax[0, 1].legend()

    ax[1, 0].hist(G["pad"], bins=40, alpha=.6, density=True, label="Graz")
    ax[1, 0].hist(E["pad"], bins=40, alpha=.6, density=True, label="FracAtlas")
    ax[1, 0].set_xlabel("siyah piksel orani"); ax[1, 0].set_title("Letterbox dolgu farki")
    ax[1, 0].legend()

    ax[1, 1].scatter(ext.pad_frac, ext.logit, s=4, alpha=.3)
    ax[1, 1].set_xlabel("siyah dolgu orani"); ax[1, 1].set_ylabel("logit")
    ax[1, 1].set_title("Skor formatla mi suruluyor?")
    fig.tight_layout(); fig.savefig(FIG / "17_score_drivers.png", dpi=110); plt.close(fig)
    print("\nyazildi: figs/17_score_drivers.png")