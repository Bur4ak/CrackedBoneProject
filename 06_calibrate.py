"""
06_calibrate.py — ADIM 6 (v2): Kalibrasyon + %95 duyarlilik esigi (VAL)
------------------------------------------------------------------------
v1 -> v2 DEGISIKLIKLERI (v1'in urettigi iki artefakt duzeltildi):

  1) GUVENILIRLIK DIYAGRAMI ARTIK DURUST.
     v1 isotonic'i val'e fit edip yine val'de cizdi -> ECE 0.000 ciktI.
     Kendi egitim verisine bakan kalibrator elbette kosegene oturur.
     v2 out-of-fold (CV) tahminleriyle cizer. Gercek ECE ~0.03-0.04.

  2) VARSAYILAN KALIBRATOR: PLATT (isotonic degil).
     Kanit: v1'de %90 ve %92.5 hedefleri AYNI esigi (0.5238) verdi ->
     isotonic 0.15-0.52 arasini duz platoya ezmis, yuzlerce tetkik
     birebir ayni skoru almis. Bizim urunumuz SIRALI KUYRUK; beraberlik
     demek "onceligi esit" demek, yani sira rastgele demek.
     Ayrica v1'de kalibre AUROC (0.9781) ham AUROC'tan (0.9755) YUKSEK
     ciktI - monoton donusum siralamayi iyilestiremez; bu, isotonic'in
     ters-korele bolgeleri beraberlige ezmesinden gelen sahte kazanc
     (AUROC beraberligi yarim puan sayar). Test'te buharlasir.
     Platt: 2 parametre, kesin monoton, beraberlik uretmez, siralamayi
     bit bit korur, 868 ornekte asiri uyum riski minimum.
     CV'de kalibrasyon kalitesi isotonic'le ayni mertebede.

  3) BERABERLIK TESHISI eklendi: benzersiz skor sayisi + en buyuk plato.

DURUSTLUK NOTU: esik val'de secildigi icin val'deki sens/spec bir miktar
iyimserdir. Yansiz tahmin MUHURLU TEST'ten gelecek (Adim 7).

Cikti: runs/<run>/calibrator.joblib, calibration.json,
       figs/08_reliability.png, 09_roc_pr.png, 10_fn_gallery.png
Calistirma: python 06_calibrate.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve, precision_recall_curve
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from PIL import Image

HERE = Path(__file__).resolve().parent
RUN  = HERE / "runs" / "baseline_convnext_ed"
FIG  = RUN / "figs"; FIG.mkdir(parents=True, exist_ok=True)
LBL  = HERE.parent / "archive" / "folder_structure" / "yolov5" / "labels"
TW, TH = 384, 640
FRACTURE = 3
SEED = 42
TARGET_SENS = 0.95
CAL_METHOD = "platt"        # "platt" (varsayilan, siralama korur) | "isotonic" | "raw"


# ============================================================ kalibratorler
# Siniflar calib.py'ye tasindi. Sebep: pickle sinifi MODULE YOLUYLA kaydeder;
# burada (__main__'de) tanimli olsalardi 07_triage_sim.py yukleyemezdi
# ("AttributeError: Can't get attribute 'Platt' on __main__").
from calib import Ident, Platt, Iso, METHODS, logit


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i+1]) if i < bins-1 else (p <= edges[i+1]))
        if m.sum():
            e += abs(y[m].mean() - p[m].mean()) * m.sum() / len(p)
    return e


def pick_threshold(prob, y, target):
    """En dusuk skorlu pozitiflerden baslayarak hedef duyarliligi tutan esik."""
    pos = np.sort(prob[y == 1])
    k = int(np.floor((1 - target) * len(pos)))
    t = pos[k]
    while (prob[y == 1] >= t).mean() < target and k > 0:
        k -= 1
        t = pos[k]
    return float(t)


def fx_areas_of(stem):
    areas = []
    f = LBL / f"{stem}.txt"
    if f.exists():
        for l in f.read_text().splitlines():
            q = l.split()
            if len(q) == 5 and int(float(q[0])) == FRACTURE:
                areas.append(float(q[3]) * float(q[4]))
    return areas


def to_canvas(box, g):
    xc, yc, w, h = box
    nw, nh, px, py = g
    return ((xc*nw+px)/TW, (yc*nh+py)/TH, w*nw/TW, h*nh/TH)


# ============================================================
if __name__ == "__main__":
    pv = pd.read_csv(RUN / "preds_val.csv", encoding="utf-8")
    idx = pd.read_csv(HERE / "index_cache.csv", encoding="utf-8")
    pv = pv.merge(idx[["filestem", "cache_path", "new_w", "new_h", "pad_x", "pad_y",
                       "yolo_fx"]], on="filestem", how="left")

    st = (pv.groupby("study_uid")
            .agg(y=("fracture_visible", "max"), prob=("prob", "max"),
                 n_img=("filestem", "size"), unc=("diagnosis_uncertain", "max"),
                 age=("age", "first"))
            .reset_index())
    y = st.y.values.astype(int)
    p_raw = st.prob.values.astype(float)
    print(f"val tetkik: {len(st)} | pozitif {y.sum()} (%{100*y.mean():.1f}) "
          f"| AUROC(tetkik, HAM) {roc_auc_score(y, p_raw):.4f}")

    # ---------- CV: hem karsilastirma hem DURUST reliability icin OOF ----------
    print("\n=== KALIBRASYON KARSILASTIRMASI (5-katli CV, out-of-fold) ===")
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = list(skf.split(p_raw, y))
    oof, cv_table = {}, []
    for name, M in METHODS.items():
        q = np.zeros_like(p_raw)
        for tri, tei in folds:
            c = M().fit(p_raw[tri], y[tri])
            q[tei] = np.clip(c.predict(p_raw[tei]), 0, 1)
        oof[name] = q
        nu = int(len(np.unique(np.round(q, 6))))
        cv_table.append(dict(method=name, ece=float(ece(q, y)),
                             brier=float(brier_score_loss(y, q)),
                             auroc=float(roc_auc_score(y, q)), n_unique=nu))
        print(f"{name:<10} ECE {ece(q,y):.4f}  Brier {brier_score_loss(y,q):.4f}  "
              f"AUROC {roc_auc_score(y,q):.4f}  benzersiz skor {nu:>4}/{len(q)}")

    print("\nNOT: AUROC yalnizca isotonic'te ham degerden sapabilir -> beraberlik")
    print("     yaratmasindan gelen SAHTE kazanctir, siralama bilgisi artmaz.")

    # ---------- secilen kalibrator ----------
    cal_model = METHODS[CAL_METHOD]().fit(p_raw, y)
    joblib.dump(cal_model, RUN / "calibrator.joblib")
    p_cal = np.clip(cal_model.predict(p_raw), 0, 1)

    uniq = len(np.unique(np.round(p_cal, 6)))
    _, cnts = np.unique(np.round(p_cal, 6), return_counts=True)
    print(f"\nSECILEN KALIBRATOR: {CAL_METHOD}  -> calibrator.joblib")
    print(f"BERABERLIK TESHISI: {uniq}/{len(p_cal)} benzersiz skor, "
          f"en buyuk plato {cnts.max()} tetkik")
    print("  (kuyruk siralamasi icin plato = rastgele sira; Platt'ta plato olmaz)")

    # ---------- %95 duyarlilik esigi ----------
    t = pick_threshold(p_cal, y, TARGET_SENS)
    sens = (p_cal[y == 1] >= t).mean()
    spec = (p_cal[y == 0] < t).mean()
    flag = p_cal >= t
    ppv = y[flag].mean() if flag.any() else float("nan")
    npv = (1 - y[~flag]).mean() if (~flag).any() else float("nan")

    rng = np.random.default_rng(SEED)
    b_sens, b_spec = [], []
    n = len(st)
    for _ in range(2000):
        b = rng.integers(0, n, n)
        yb, cb = y[b], p_cal[b]
        if 0 < yb.sum() < len(yb):
            b_sens.append((cb[yb == 1] >= t).mean())
            b_spec.append((cb[yb == 0] < t).mean())
    ci_s = np.percentile(b_sens, [2.5, 97.5])
    ci_p = np.percentile(b_spec, [2.5, 97.5])

    print("\n=== ESIK (val uzerinde kilitlendi) ===")
    print(f"t = {t:.4f} (kalibre olasilik)")
    print(f"duyarlilik {100*sens:.1f}%  [CI {100*ci_s[0]:.1f}-{100*ci_s[1]:.1f}]")
    print(f"ozgulluk   {100*spec:.1f}%  [CI {100*ci_p[0]:.1f}-{100*ci_p[1]:.1f}]")
    print(f"PPV {100*ppv:.1f}%  NPV {100*npv:.1f}%  isaretlenen {100*flag.mean():.1f}%")
    print(f"kacirilan pozitif: {int((p_cal[y==1] < t).sum())} / {int(y.sum())}")
    print("DIKKAT: esik val'de secildi -> buradaki sens/spec IYIMSER.")
    print("        Yansiz tahmin muhurlu TEST'ten gelecek (Adim 7).")

    # ---------- sens-spec tablosu ----------
    print("\n=== DUYARLILIK-OZGULLUK TABLOSU (val) ===")
    print(f"{'hedef':>7} {'esik':>8} {'sens':>7} {'spec':>7} {'PPV':>7} {'isaretli%':>10}")
    table = []
    for s_t in [0.90, 0.925, 0.95, 0.975, 0.99]:
        tt = pick_threshold(p_cal, y, s_t)
        ss = (p_cal[y == 1] >= tt).mean()
        sp = (p_cal[y == 0] < tt).mean()
        fl = p_cal >= tt
        pp = y[fl].mean() if fl.any() else float("nan")
        table.append(dict(target=s_t, thr=tt, sens=float(ss), spec=float(sp),
                          ppv=float(pp), flagged=float(fl.mean())))
        print(f"{100*s_t:>6.1f}% {tt:>8.4f} {100*ss:>6.1f}% {100*sp:>6.1f}% "
              f"{100*pp:>6.1f}% {100*fl.mean():>9.1f}%")

    # ---------- grafik 08: DURUST reliability (OOF) ----------
    def rel_pts(p, bins=10):
        qs = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
        xs, ys_ = [], []
        for i in range(len(qs) - 1):
            m = (p >= qs[i]) & ((p < qs[i+1]) if i < len(qs)-2 else (p <= qs[i+1]))
            if m.sum():
                xs.append(p[m].mean()); ys_.append(y[m].mean())
        return xs, ys_

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, key in zip(ax, ["raw", "platt", "isotonic"]):
        q = oof[key]
        xs, ys_ = rel_pts(q)
        a.plot([0, 1], [0, 1], "k--", lw=1)
        a.plot(xs, ys_, "o-")
        a.set_title(f"{key.upper()} — OOF ECE {ece(q, y):.3f}")
        a.set_xlabel("tahmin edilen olasilik"); a.set_ylabel("gercek kirik orani")
        a.set_xlim(0, 1); a.set_ylim(0, 1)
    fig.suptitle("Guvenilirlik diyagrami — OUT-OF-FOLD (v1'deki ECE 0.000 artefakti giderildi)")
    fig.tight_layout(); fig.savefig(FIG / "08_reliability.png", dpi=110); plt.close(fig)

    # ---------- grafik 09: ROC + PR ----------
    fpr, tpr, _ = roc_curve(y, p_cal)
    pr_p, pr_r, _ = precision_recall_curve(y, p_cal)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].scatter([1-spec], [sens], c="red", zorder=5,
                  label=f"t={t:.3f}\nsens {100*sens:.1f}% spec {100*spec:.1f}%")
    ax[0].set_xlabel("1 - ozgulluk"); ax[0].set_ylabel("duyarlilik")
    ax[0].set_title(f"ROC (AUROC {roc_auc_score(y, p_cal):.4f})")
    ax[0].legend(loc="lower right")
    ax[1].plot(pr_r, pr_p); ax[1].scatter([sens], [ppv], c="red", zorder=5)
    ax[1].set_xlabel("duyarlilik"); ax[1].set_ylabel("PPV")
    ax[1].set_title("Precision-Recall (tetkik, val)")
    fig.tight_layout(); fig.savefig(FIG / "09_roc_pr.png", dpi=110); plt.close(fig)

    # ---------- FN analizi ----------
    allA = []
    for f in LBL.glob("*.txt"):
        for l in f.read_text().splitlines():
            q_ = l.split()
            if len(q_) == 5 and int(float(q_[0])) == FRACTURE:
                allA.append(float(q_[3]) * float(q_[4]))
    allA = np.sort(np.array(allA))
    area_pct = lambda a: 100.0 * np.searchsorted(allA, a) / len(allA)

    st["cal"] = p_cal
    sp_ = st[st.y == 1].copy()
    mn, one = [], []
    for _, r in sp_.iterrows():
        imgs = pv[pv.study_uid == r.study_uid]
        ars = [a for s_ in imgs.filestem for a in fx_areas_of(s_)]
        mn.append(min(ars) if ars else np.nan)
        one.append(int(len(imgs) == 1))
    sp_["min_area"] = mn
    sp_["single_img"] = one
    sp_["area_pct"] = [area_pct(a) if np.isfinite(a) else np.nan for a in sp_.min_area]

    miss = sp_[sp_.cal < t].sort_values("cal")
    catch = sp_[sp_.cal >= t]
    print(f"\n=== YANLIS NEGATIF ANALIZI (val, t={t:.3f}) ===")
    print(f"{'':<26}{'KACIRILAN':>12}{'YAKALANAN':>12}")
    print(f"{'tetkik sayisi':<26}{len(miss):>12}{len(catch):>12}")
    print(f"{'min kutu alani (pctl)':<26}{miss.area_pct.median():>12.1f}{catch.area_pct.median():>12.1f}")
    print(f"{'diagnosis_uncertain %':<26}{100*miss.unc.mean():>11.1f}%{100*catch.unc.mean():>11.1f}%")
    print(f"{'tek goruntulu tetkik %':<26}{100*miss.single_img.mean():>11.1f}%{100*catch.single_img.mean():>11.1f}%")
    print(f"{'ortanca yas':<26}{miss.age.median():>12.1f}{catch.age.median():>12.1f}")

    g = miss.head(12)
    if len(g):
        rows_ = int(np.ceil(len(g)/4))
        fig, axes = plt.subplots(rows_, 4, figsize=(16, 4.6*rows_))
        axes = np.atleast_2d(axes)
        for a in axes.ravel():
            a.axis("off")
        for a, (_, r) in zip(axes.ravel(), g.iterrows()):
            imgs = pv[pv.study_uid == r.study_uid]
            pick = imgs[imgs.yolo_fx == 1]
            row = (pick if len(pick) else imgs).iloc[0]
            a.imshow(np.asarray(Image.open(row.cache_path)), cmap="gray"); a.axis("off")
            geo = (row.new_w, row.new_h, row.pad_x, row.pad_y)
            for b in [tuple(map(float, l.split()[1:]))
                      for l in (LBL / f"{row.filestem}.txt").read_text().splitlines()
                      if len(l.split()) == 5 and int(float(l.split()[0])) == FRACTURE]:
                xc, yc, w, h = to_canvas(b, geo)
                a.add_patch(mp.Rectangle(((xc-w/2)*TW, (yc-h/2)*TH), w*TW, h*TH,
                                         fill=False, lw=1.8, color="red"))
            a.set_title(f"p={r.cal:.3f}  {r.age:.0f}y  alan%{r.area_pct:.0f}"
                        f"{'  UNC' if r.unc else ''}", fontsize=9)
        fig.suptitle(f"KACIRILAN POZITIFLER (val, t={t:.3f})")
        fig.tight_layout(); fig.savefig(FIG / "10_fn_gallery.png", dpi=100); plt.close(fig)

    # ---------- kaydet ----------
    (RUN / "calibration.json").write_text(json.dumps(dict(
        method=CAL_METHOD, calibrator_params=cal_model.params(),
        cv_table=cv_table, threshold_95=t,
        n_unique_scores=uniq, largest_plateau=int(cnts.max()),
        val=dict(n_studies=int(len(st)), n_pos=int(y.sum()),
                 sens=float(sens), sens_ci=[float(x) for x in ci_s],
                 spec=float(spec), spec_ci=[float(x) for x in ci_p],
                 ppv=float(ppv), npv=float(npv), flagged=float(flag.mean()),
                 auroc_study_raw=float(roc_auc_score(y, p_raw)),
                 note="esik val'de secildi; val metrikleri iyimser"),
        fn_analysis=dict(n_missed=int(len(miss)),
                         missed_uncertain_pct=float(100*miss.unc.mean()),
                         caught_uncertain_pct=float(100*catch.unc.mean()),
                         missed_area_pctl=float(miss.area_pct.median()),
                         caught_area_pctl=float(catch.area_pct.median())),
        sens_spec_table=table, seed=SEED), indent=2))
    print("\nKAYDEDILDI: calibrator.joblib, calibration.json, figs/08-09-10*.png")
    print("SONRAKI: 07_triage_sim.py — kuyruk simulasyonu + muhurlu testin acilisi.")