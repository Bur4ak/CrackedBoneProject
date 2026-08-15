"""
09_external_eval.py — ADIM 8b: FracAtlas dis dogrulama
--------------------------------------------------------
Ne yapar:
  1. FracAtlas goruntulerini AYNI on isleme hattindan gecirir
     (yuzdelik pencereleme + letterbox 384x640), onbellege alir
  2. Egitilmis modeli calistirir
  3. Adim 6'da KILITLENEN kalibrator + esigi aynen uygular
  4. Uc kohortta raporlar: hand (ANA), hand-temiz, tum bolgeler (IKINCIL)
  5. SIRALAMA BOZULMASI ile KALIBRASYON KAYMASINI ayirir:
       - AUROC korunuyor ama kilitli esikte duyarlilik cokuyorsa
         -> sorun kalibrasyonda, saha bazli yeniden kalibrasyon COZER
       - AUROC de cokuyorsa -> model gercekten transfer olmuyor
     Bunun icin "yeniden kalibre edilseydi" senaryosu KESIFSEL olarak
     hesaplanir (ust sinir gostergesi; asla dagitima girmez)
  6. Alt grup analizi: projeksiyon, yatay/dikey, implant, multiscan,
     kirik kutu boyutu

ONCEDEN YAPILAN TAHMIN (sonuc gorulmeden yazildi):
  FracAtlas kiriklari ham veride cizgisel olarak ~3.6 kat daha kucuk
  (medyan kutu alani %0.401 vs %1.648; goruntu 373x454 vs 547x1004).
  Onbellekte ~27 px vs ~60 px. Model 60 px'lik kiriklara bakmayi ogrendi.
  DUSUS OLURSA BIRINCI SUPHELI BU OLCEK UYUMSUZLUGUDUR.

ALAN KAYMALARI (hepsi raporlanacak):
  - Yas anonim: model 0-19 gordu, burada yetiskin+cocuk karisik
  - JPG 8-bit, baskasinin pencerelemesinden gecmis
  - text (L/R isaretci) maskesi YOK -> model isaretci gorecek
  - %27 yatay goruntu (egitimde neredeyse yoktu)
  - hand kohortu bilek + parmaklari kapsar; model sadece bilek gordu
  - Hasta/tetkik ID yok -> sadece GORUNTU seviyesi degerlendirme

ASLA: FracAtlas uzerinde hicbir ayar yapilmaz. Esik ve kalibrator val'den.

Cikti: preds_external.csv, external_results.json,
       figs/13_external_roc.png, 14_external_subgroups.png, 15_external_fn.png
Calistirma: python 09_external_eval.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calib import METHODS, Platt

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = Path(__file__).resolve().parent
RUN  = HERE / "runs" / "baseline_convnext_ed"
FIG  = RUN / "figs"; FIG.mkdir(parents=True, exist_ok=True)
CACHE = Path(r"C:\bone_cache\fracatlas640")
TW, TH = 384, 640
P_LO, P_HI = 0.5, 99.5
MEAN, STD = 0.5, 0.25
SEED = 42


def preprocess_one(src, dst):
    """Egitimdekiyle AYNI hat: gri + yuzdelik pencereleme + letterbox.
    FARK: text maskeleme YOK (FracAtlas'ta isaretci etiketi yok)."""
    im = Image.open(src)
    if im.mode != "L":
        im = im.convert("L")
    a = np.asarray(im).astype(np.float32)
    lo, hi = np.percentile(a, [P_LO, P_HI])
    if hi <= lo:
        hi = lo + 1.0
    a = np.clip((a - lo) / (hi - lo), 0, 1) * 255.0
    H0, W0 = a.shape
    s = min(TW / W0, TH / H0)
    nw, nh = max(1, round(W0 * s)), max(1, round(H0 * s))
    small = Image.fromarray(a.astype(np.uint8), "L").resize((nw, nh), Image.LANCZOS)
    canvas = np.zeros((TH, TW), np.uint8)
    px, py = (TW - nw) // 2, (TH - nh) // 2
    canvas[py:py+nh, px:px+nw] = np.asarray(small)
    Image.fromarray(canvas, "L").save(dst)
    return nw, nh, s


class DS(Dataset):
    def __init__(self, frame):
        self.df = frame.reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = torch.from_numpy(
            np.asarray(Image.open(r.cache_path), dtype=np.float32) / 255.0)[None]
        return (x - MEAN) / STD, torch.tensor(float(r.fractured))


@torch.no_grad()
def infer(model, loader, dev):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x).squeeze(1).float().cpu().numpy())
    return np.concatenate(out)


def boot_ci(fn, *arr, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    N = len(arr[0]); out = []
    for _ in range(n):
        b = rng.integers(0, N, N)
        try:
            v = fn(*[a[b] for a in arr])
            if np.isfinite(v):
                out.append(v)
        except Exception:
            pass
    return np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)


def report(name, y, cal, rank, thr):
    """Bir kohort icin metrikleri hesapla ve yazdir."""
    if y.sum() == 0 or y.sum() == len(y):
        return None
    auc = roc_auc_score(y, rank)
    ap = average_precision_score(y, rank)
    ci = boot_ci(lambda a, b: roc_auc_score(a, b), y, rank)
    sens = (cal[y == 1] >= thr).mean()
    spec = (cal[y == 0] < thr).mean()
    fl = cal >= thr
    ppv = y[fl].mean() if fl.any() else np.nan
    print(f"\n--- {name} (n={len(y)}, kirik {int(y.sum())}, %{100*y.mean():.1f}) ---")
    print(f"AUROC {auc:.4f} [CI {ci[0]:.4f}-{ci[1]:.4f}]   AP {ap:.4f}")
    print(f"KILITLI esikte: duyarlilik {100*sens:.1f}%  ozgulluk {100*spec:.1f}%  "
          f"PPV {100*ppv:.1f}%  isaretlenen {100*fl.mean():.1f}%")
    return dict(name=name, n=int(len(y)), n_pos=int(y.sum()), prev=float(y.mean()),
                auroc=float(auc), auroc_ci=[float(x) for x in ci], ap=float(ap),
                sens=float(sens), spec=float(spec), ppv=float(ppv),
                flagged=float(fl.mean()))


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    assert torch.cuda.is_available(), "CUDA yok"
    dev = torch.device("cuda")

    df = pd.read_csv(HERE / "fracatlas_index.csv", encoding="utf-8")
    CACHE.mkdir(parents=True, exist_ok=True)

    # ---------- 1) on isleme ----------
    print(f"=== ON ISLEME -> {CACHE} ===")
    paths, geos = [], []
    for i, r in enumerate(df.itertuples(), 1):
        dst = CACHE / f"{r.stem}.png"
        if not dst.exists():
            preprocess_one(r.img_path, dst)
        paths.append(str(dst))
        if i % 1000 == 0:
            print(f"  {i}/{len(df)}")
    df["cache_path"] = paths
    print(f"hazir: {len(df)}")

    # ---------- 2) model ----------
    ck = torch.load(RUN / "best.pt", map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = timm.create_model(cfg["model"], pretrained=False, num_classes=1, in_chans=1)
    model.load_state_dict(ck["model"])
    model = model.to(dev).to(memory_format=torch.channels_last)

    dl = DataLoader(DS(df), batch_size=64, shuffle=False,
                    num_workers=cfg["workers"], pin_memory=True)
    df["logit"] = infer(model, dl, dev)
    df["prob"] = 1 / (1 + np.exp(-df.logit))

    cj = json.loads((RUN / "calibration.json").read_text())
    cal_model = METHODS[cj["method"]].from_params(cj["calibrator_params"])
    THR = cj["threshold_95"]
    df["cal"] = np.clip(cal_model.predict(df.prob.values), 0, 1)
    df.to_csv(RUN / "preds_external.csv", index=False, encoding="utf-8")

    tj = json.loads((RUN / "triage_results.json").read_text())
    print(f"\n=== IC TEST REFERANSI (Graz) ===")
    print(f"AUROC {tj['test']['auroc']:.4f} | duyarlilik {100*tj['test']['sens']:.1f}% "
          f"| ozgulluk {100*tj['test']['spec']:.1f}% | prevalans %{100*tj['test']['prevalence']:.1f}")
    print(f"\n=== DIS DOGRULAMA (FracAtlas, Banglades) ===")
    print(f"kilitli esik t={THR:.4f}, kalibrator={cj['method']} — HICBIR AYAR YAPILMADI")

    res = []
    hand = df[df.hand == 1]
    clean = hand[(hand.multiscan == 0) & (hand.hardware == 0)]
    for nm, s in [("ANA: hand", hand),
                  ("hand & !multiscan & !hardware", clean),
                  ("IKINCIL: tum vucut bolgeleri", df)]:
        r = report(nm, s.fractured.values.astype(int), s.cal.values, s.logit.values, THR)
        if r:
            res.append(r)

    # ---------- 3) siralama mi kalibrasyon mu? ----------
    y = hand.fractured.values.astype(int)
    p_raw = hand.prob.values
    print(f"\n=== TESHIS: SIRALAMA MI, KALIBRASYON MU? ===")
    print(f"AUROC ic test {tj['test']['auroc']:.4f} -> dis {roc_auc_score(y, hand.logit.values):.4f}")
    # KESIFSEL: dis sette yeniden kalibre edilseydi ne olurdu (ust sinir)
    refit = Platt().fit(p_raw, y)
    q = np.clip(refit.predict(p_raw), 0, 1)
    pos = np.sort(q[y == 1]); k = int(np.floor(0.05 * len(pos))); t2 = pos[k]
    print(f"KESIFSEL (dagitima girmez): FracAtlas'ta yeniden kalibre edilip")
    print(f"  %95 duyarlilik esigi yeniden secilseydi -> ozgulluk "
          f"{100*(q[y==0] < t2).mean():.1f}%")
    print("  Bu sayi bir UST SINIR gostergesidir: sitede etiketli veri")
    print("  gerektirir. Kilitli esikteki sonuctan cok yuksekse sorun")
    print("  KALIBRASYON KAYMASI, model transferi degil.")

    # ---------- 4) alt gruplar ----------
    print(f"\n=== ALT GRUPLAR (hand kohortu, AUROC) ===")
    hand = hand.copy()
    hand["landscape"] = (hand.W > hand.H).astype(int)
    subs = []
    for col, labels in [("frontal", ("frontal degil", "frontal")),
                        ("lateral", ("lateral degil", "lateral")),
                        ("oblique", ("oblique degil", "oblique")),
                        ("landscape", ("dikey", "yatay")),
                        ("hardware", ("implant yok", "implant")),
                        ("multiscan", ("tek cekim", "multiscan"))]:
        for v in [0, 1]:
            s = hand[hand[col] == v]
            yy = s.fractured.values.astype(int)
            if len(s) >= 40 and 0 < yy.sum() < len(yy):
                a = roc_auc_score(yy, s.logit.values)
                subs.append(dict(group=f"{col}={labels[v]}", n=int(len(s)),
                                 prev=float(yy.mean()), auroc=float(a)))
                print(f"{labels[v]:<16} n={len(s):>5}  kirik %{100*yy.mean():>4.1f}  AUROC {a:.4f}")

    # ---------- 5) grafikler ----------
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for nm, s in [("FracAtlas hand", hand), ("FracAtlas tumu", df)]:
        yy = s.fractured.values.astype(int)
        fpr, tpr, _ = roc_curve(yy, s.logit.values)
        ax[0].plot(fpr, tpr, label=f"{nm} (AUROC {roc_auc_score(yy, s.logit.values):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].axhline(0.95, color="gray", ls=":", lw=1)
    ax[0].set_xlabel("1 - ozgulluk"); ax[0].set_ylabel("duyarlilik")
    ax[0].set_title(f"Dis dogrulama ROC\n(ic test AUROC {tj['test']['auroc']:.3f})")
    ax[0].legend(loc="lower right"); ax[0].grid(alpha=.3)

    ax[1].hist(hand.loc[hand.fractured == 0, "cal"], bins=40, alpha=.6,
               density=True, label="kirik yok")
    ax[1].hist(hand.loc[hand.fractured == 1, "cal"], bins=40, alpha=.6,
               density=True, label="kirik")
    ax[1].axvline(THR, color="red", ls="--", label=f"kilitli esik {THR:.3f}")
    ax[1].set_xlabel("kalibre olasilik"); ax[1].set_ylabel("yogunluk")
    ax[1].set_title("Skor dagilimi (hand kohortu)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "13_external_roc.png", dpi=110); plt.close(fig)

    if subs:
        fig, ax = plt.subplots(figsize=(8, max(4, .45*len(subs))))
        names = [s["group"] for s in subs]; vals = [s["auroc"] for s in subs]
        ax.barh(range(len(subs)), vals)
        ax.set_yticks(range(len(subs))); ax.set_yticklabels(names, fontsize=9)
        ax.axvline(tj["test"]["auroc"], color="red", ls="--", label="ic test")
        ax.set_xlim(0.4, 1.0); ax.set_xlabel("AUROC")
        ax.set_title("Alt grup performansi (FracAtlas hand)"); ax.legend()
        ax.invert_yaxis()
        fig.tight_layout(); fig.savefig(FIG / "14_external_subgroups.png", dpi=110); plt.close(fig)

    # kacirilan ornekler
    miss = hand[(hand.fractured == 1) & (hand.cal < THR)].nsmallest(12, "cal")
    if len(miss):
        rows_ = int(np.ceil(len(miss)/4))
        fig, axes = plt.subplots(rows_, 4, figsize=(16, 4.6*rows_))
        axes = np.atleast_2d(axes)
        for a in axes.ravel():
            a.axis("off")
        for a, (_, r) in zip(axes.ravel(), miss.iterrows()):
            a.imshow(np.asarray(Image.open(r.cache_path)), cmap="gray"); a.axis("off")
            a.set_title(f"p={r.cal:.3f}  {r.W:.0f}x{r.H:.0f}", fontsize=9)
        fig.suptitle(f"FracAtlas hand — kacirilan kiriklar (kilitli esik {THR:.3f})")
        fig.tight_layout(); fig.savefig(FIG / "15_external_fn.png", dpi=100); plt.close(fig)

    # ---------- 6) kaydet ----------
    (RUN / "external_results.json").write_text(json.dumps(dict(
        dataset="FracAtlas (Bangladesh, 3 hospitals, CC-BY 4.0)",
        internal_test=tj["test"],
        threshold_locked=float(THR), calibrator=cj["method"],
        cohorts=res, subgroups=subs,
        exploratory_recalibration=dict(
            note="UST SINIR gostergesi; dagitima girmez, sitede etiketli veri gerektirir",
            spec_at_95sens=float((q[y == 0] < t2).mean())),
        domain_shifts=[
            "yas anonim: model 0-19 gordu, burada yetiskin+cocuk karisik",
            "DICOM->JPG 8-bit, farkli pencereleme",
            "L/R isaretci maskesi yok",
            "%27 yatay goruntu",
            "hand kohortu bilek+parmak; model sadece bilek gordu",
            "kirik kutulari ~3.6x daha kucuk (onbellekte ~27px vs ~60px)",
            "hasta/tetkik ID yok -> goruntu seviyesi degerlendirme",
        ], seed=SEED), indent=2))
    print(f"\nKAYDEDILDI: preds_external.csv, external_results.json, figs/13-15*.png")