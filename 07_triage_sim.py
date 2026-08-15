"""
07_triage_sim.py — ADIM 7: Muhurlu TEST + gece nobeti kuyruk simulasyonu
--------------------------------------------------------------------------
Ne yapar:
  1. TEST setini (ED kohortu) ilk ve tek kez acar, tahmin uretir
     -> preds_test.csv (logit + ham olasilik + kalibre olasilik)
  2. Adim 6'da KILITLENEN esigi ve kalibratoru aynen uygular
     (hicbir yeniden ayar yok - test uzerinde ayar yapmak testi yakar)
  3. Test metrikleri: AUROC, kilitli esikte sens/spec/PPV/NPV + bootstrap CI
  4. KUYRUK SIMULASYONU: 100 tetkiklik gece nobeti kuyrugu
       FIFO (gelis sirasi = rastgele)  vs  MODEL SIRASI (skora gore)
     Metrikler: kirikli vakalarin ortalama kac sira one cekildigi,
     ilk kiriga ulasma suresi, kiriklarin %50/%80/%90'ina ulasma suresi,
     ilk 10/25 okumada bulunan kirik orani
  5. PREVALANS DUYARLILIK ANALIZI: gozlenen / %30 / %20 / %10
     -> kazanilan zaman prevalansin fonksiyonu olarak

SIRALAMA NEDEN LOGIT ILE:
  bf16 autocast'te buyuyen logitler sigmoid()'de float32'de 1.0'a doyuyor
  -> val'de 868 tetkikte sadece 284 benzersiz olasilik, en buyuk plato 16.
  Logit doymuyor; kuyruk sirasi onunla kuruluyor. Esik ve ekranda
  gosterilen sayi ise kalibre OLASILIK olarak kaliyor.

VARSAYIMLAR (raporda acikca yazilacak):
  - Tetkik basina sabit okuma suresi (READ_MIN, varsayilan 4 dk)
  - Kuyruk kesintisiz ve sirayla okunuyor
  - FIFO referansi = rastgele gelis sirasi
  - Model klinik baglami (mekanizma, muayene bulgusu) GORMUYOR;
    gercek hekim gorur. Bu simulasyon bir ust sinir degil, bir gostergedir.

Cikti: runs/<run>/preds_test.csv, triage_results.json,
       figs/11_lift_curve.png, 12_prevalence.png
Calistirma: python 07_triage_sim.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score
import timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calib import METHODS

HERE = Path(__file__).resolve().parent
RUN  = HERE / "runs" / "baseline_convnext_ed"
FIG  = RUN / "figs"; FIG.mkdir(parents=True, exist_ok=True)
MEAN, STD = 0.5, 0.25
SEED = 42

# ---- simulasyon parametreleri ----
N_QUEUE   = 100      # gece nobetinde bekleyen tetkik sayisi
N_SIM     = 2000     # tekrar sayisi
READ_MIN  = 4.0      # tetkik basina okuma suresi (dakika) - VARSAYIM
PREVALENCES = [None, 0.30, 0.20, 0.10]   # None = test setinin gozlenen prevalansi


class XrayDS(Dataset):
    def __init__(self, frame):
        self.df = frame.reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = torch.from_numpy(
            np.asarray(Image.open(r.cache_path), dtype=np.float32) / 255.0)[None]
        return (x - MEAN) / STD, torch.tensor(float(r.fracture_visible))


@torch.no_grad()
def infer(model, loader, dev):
    model.eval()
    L = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).squeeze(1)
        L.append(lg.float().cpu().numpy())
    return np.concatenate(L)


def boot_ci(fn, *arrays, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    N = len(arrays[0])
    out = []
    for _ in range(n):
        b = rng.integers(0, N, N)
        try:
            v = fn(*[a[b] for a in arrays])
            if np.isfinite(v):
                out.append(v)
        except Exception:
            pass
    return np.percentile(out, [2.5, 97.5])


# ============================================================ simulasyon
def simulate(pos_rank, neg_rank, n_pos, n_neg, rng):
    """Bir kuyruk kurar, FIFO ve MODEL sirasini karsilastirir.
    pos_rank/neg_rank: o havuzdaki tetkiklerin siralama skorlari (logit)."""
    ps = rng.choice(pos_rank, n_pos, replace=len(pos_rank) < n_pos)
    ns = rng.choice(neg_rank, n_neg, replace=len(neg_rank) < n_neg)
    score = np.concatenate([ps, ns])
    label = np.concatenate([np.ones(n_pos, int), np.zeros(n_neg, int)])

    # MODEL: skora gore azalan sira
    order_m = np.argsort(-score, kind="stable")
    lab_m = label[order_m]
    # FIFO: rastgele gelis sirasi
    order_f = rng.permutation(len(score))
    lab_f = label[order_f]

    def metrics(lab):
        pos_positions = np.flatnonzero(lab) + 1          # 1-tabanli sira
        cum = np.cumsum(lab)
        tot = cum[-1]
        def reach(frac):
            need = int(np.ceil(frac * tot))
            return int(np.searchsorted(cum, need) + 1)
        return dict(
            mean_pos=float(pos_positions.mean()),
            first=int(pos_positions[0]),
            r50=reach(0.50), r80=reach(0.80), r90=reach(0.90),
            in10=float(cum[min(9, len(cum)-1)] / tot),
            in25=float(cum[min(24, len(cum)-1)] / tot),
        )

    return metrics(lab_m), metrics(lab_f), lab_m, lab_f


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    assert torch.cuda.is_available(), "CUDA yok"
    dev = torch.device("cuda")

    # ---------- 1) TESTI AC ----------
    df = pd.read_csv(HERE / "index_cache.csv", encoding="utf-8")
    te = df[(df.split == "test") & (df.ed_cohort == 1)].copy()
    print(f"=== MUHURLU TEST ACILDI ===")
    print(f"{len(te)} goruntu | {te.study_uid.nunique()} tetkik | "
          f"{te.patient_id.nunique()} hasta")

    ck = torch.load(RUN / "best.pt", map_location=dev, weights_only=False)
    cfg = ck["config"]
    model = timm.create_model(cfg["model"], pretrained=False, num_classes=1, in_chans=1)
    model.load_state_dict(ck["model"])
    model = model.to(dev).to(memory_format=torch.channels_last)

    dl = DataLoader(XrayDS(te), batch_size=64, shuffle=False,
                    num_workers=cfg["workers"], pin_memory=True)
    te["logit"] = infer(model, dl, dev)
    te["prob"] = 1 / (1 + np.exp(-te.logit))

    # ---------- 2) KILITLI kalibrator + esik ----------
    # Pickle YOK: parametreler calibration.json'dan okunuyor (git dostu,
    # surum bagimsiz, "Can't get attribute Platt on __main__" hatasina bagisik)
    calib_json = json.loads((RUN / "calibration.json").read_text())
    cal = METHODS[calib_json["method"]].from_params(calib_json["calibrator_params"])
    THR = calib_json["threshold_95"]
    print(f"kilitli esik (val'den): t = {THR:.4f} | kalibrator: {calib_json['method']}")

    st = (te.groupby("study_uid")
            .agg(y=("fracture_visible", "max"),
                 rank_score=("logit", "max"),      # SIRALAMA: logit (doymaz)
                 prob=("prob", "max"),
                 unc=("diagnosis_uncertain", "max"),
                 n_img=("filestem", "size"),
                 age=("age", "first"))
            .reset_index())
    st["cal"] = np.clip(cal.predict(st.prob.values), 0, 1)
    st.to_csv(RUN / "preds_test.csv", index=False, encoding="utf-8")

    y = st.y.values.astype(int)
    prev_obs = y.mean()
    print(f"test tetkik: {len(st)} | pozitif {y.sum()} (%{100*prev_obs:.1f})")
    print(f"beraberlik: olasilikta {len(np.unique(np.round(st.prob,6)))}/{len(st)} benzersiz, "
          f"logitte {len(np.unique(np.round(st.rank_score,4)))}/{len(st)}")

    # ---------- 3) TEST METRIKLERI (kilitli esikte) ----------
    auc = roc_auc_score(y, st.rank_score.values)
    ci_auc = boot_ci(lambda yy, ss: roc_auc_score(yy, ss), y, st.rank_score.values)
    c = st.cal.values
    sens = (c[y == 1] >= THR).mean(); spec = (c[y == 0] < THR).mean()
    fl = c >= THR
    ppv = y[fl].mean(); npv = (1 - y[~fl]).mean()
    ci_se = boot_ci(lambda yy, cc: (cc[yy == 1] >= THR).mean(), y, c)
    ci_sp = boot_ci(lambda yy, cc: (cc[yy == 0] < THR).mean(), y, c)

    print(f"\n=== TEST SONUCLARI (esik val'de kilitlendi, TEST'te ayar YOK) ===")
    print(f"AUROC (tetkik) {auc:.4f}  [CI {ci_auc[0]:.4f}-{ci_auc[1]:.4f}]")
    print(f"duyarlilik {100*sens:.1f}%  [CI {100*ci_se[0]:.1f}-{100*ci_se[1]:.1f}]  "
          f"(val'de %{100*calib_json['val']['sens']:.1f})")
    print(f"ozgulluk   {100*spec:.1f}%  [CI {100*ci_sp[0]:.1f}-{100*ci_sp[1]:.1f}]  "
          f"(val'de %{100*calib_json['val']['spec']:.1f})")
    print(f"PPV {100*ppv:.1f}%  NPV {100*npv:.1f}%  isaretlenen {100*fl.mean():.1f}%")
    print(f"kacirilan: {int((c[y==1] < THR).sum())} / {int(y.sum())}")

    # ---------- 4) KUYRUK SIMULASYONU ----------
    pos_r = st.loc[st.y == 1, "rank_score"].values
    neg_r = st.loc[st.y == 0, "rank_score"].values
    rng = np.random.default_rng(SEED)

    print(f"\n=== KUYRUK SIMULASYONU ===")
    print(f"{N_QUEUE} tetkiklik kuyruk, {N_SIM} tekrar, "
          f"tetkik basina {READ_MIN:.0f} dk (VARSAYIM)")

    results, curves = [], {}
    for prev in PREVALENCES:
        p = prev_obs if prev is None else prev
        n_pos = max(1, int(round(N_QUEUE * p)))
        n_neg = N_QUEUE - n_pos
        acc_m, acc_f = [], []
        cum_m = np.zeros(N_QUEUE); cum_f = np.zeros(N_QUEUE)
        for _ in range(N_SIM):
            m, f, lm, lf = simulate(pos_r, neg_r, n_pos, n_neg, rng)
            acc_m.append(m); acc_f.append(f)
            cum_m += np.cumsum(lm) / n_pos
            cum_f += np.cumsum(lf) / n_pos
        M = pd.DataFrame(acc_m).mean(); F = pd.DataFrame(acc_f).mean()
        Msd = pd.DataFrame(acc_m).std()
        curves[p] = (cum_m / N_SIM, cum_f / N_SIM)

        gain_pos = F.mean_pos - M.mean_pos
        results.append(dict(prevalence=float(p), n_pos=n_pos,
                            model={k: float(v) for k, v in M.items()},
                            fifo={k: float(v) for k, v in F.items()},
                            rank_gain=float(gain_pos),
                            minutes_saved_per_case=float(gain_pos * READ_MIN)))

        tag = "GOZLENEN" if prev is None else f"%{100*p:.0f}"
        print(f"\n--- prevalans {tag} (%{100*p:.1f}, kuyrukta {n_pos} kirik) ---")
        print(f"{'':<34}{'MODEL':>10}{'FIFO':>10}{'FARK':>10}")
        # DIKKAT: M["first"] bracket ile - M.first pandas'in Series.first METODU
        print(f"{'kirikli vakanin ort. sirasi':<34}{M['mean_pos']:>10.1f}{F['mean_pos']:>10.1f}"
              f"{F['mean_pos']-M['mean_pos']:>+10.1f}")
        print(f"{'  -> vaka basina kazanilan dk':<34}{'':>10}{'':>10}"
              f"{(F['mean_pos']-M['mean_pos'])*READ_MIN:>+10.0f}")
        print(f"{'ilk kiriga ulasma (sira)':<34}{M['first']:>10.1f}{F['first']:>10.1f}"
              f"{F['first']-M['first']:>+10.1f}")
        print(f"{'  -> dakika':<34}{M['first']*READ_MIN:>10.0f}{F['first']*READ_MIN:>10.0f}"
              f"{(F['first']-M['first'])*READ_MIN:>+10.0f}")
        for k, lbl in [("r50", "kiriklarin %50'sine"), ("r80", "kiriklarin %80'ine"),
                       ("r90", "kiriklarin %90'ina")]:
            print(f"{lbl+' (sira)':<34}{M[k]:>10.1f}{F[k]:>10.1f}{F[k]-M[k]:>+10.1f}")
        print(f"{'ilk 10 okumada bulunan kirik %':<34}{100*M['in10']:>9.1f}%{100*F['in10']:>9.1f}%"
              f"{100*(M['in10']-F['in10']):>+9.1f}%")
        print(f"{'ilk 25 okumada bulunan kirik %':<34}{100*M['in25']:>9.1f}%{100*F['in25']:>9.1f}%"
              f"{100*(M['in25']-F['in25']):>+9.1f}%")

    # ---------- 5) grafikler ----------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    p0 = prev_obs
    xs = np.arange(1, N_QUEUE + 1)
    ax[0].plot(xs, 100*curves[p0][0], label="Model sirasi", lw=2)
    ax[0].plot(xs, 100*curves[p0][1], label="FIFO (rastgele)", lw=2, ls="--")
    ax[0].plot(xs, 100*np.minimum(xs/max(1,int(round(N_QUEUE*p0))), 1),
               color="gray", lw=1, ls=":", label="Mukemmel siralama")
    ax[0].set_xlabel("okunan tetkik sayisi"); ax[0].set_ylabel("bulunan kirik %")
    ax[0].set_title(f"Kuyruk ilerleme egrisi (prevalans %{100*p0:.0f})")
    ax[0].legend(); ax[0].grid(alpha=.3)

    pv_ = [r["prevalence"] for r in results]
    gm_ = [r["minutes_saved_per_case"] for r in results]
    o = np.argsort(pv_)
    ax[1].plot(np.array(pv_)[o]*100, np.array(gm_)[o], "o-")
    ax[1].set_xlabel("kuyruk prevalansi (%)")
    ax[1].set_ylabel(f"kirikli vaka basina kazanilan dk\n({READ_MIN:.0f} dk/tetkik varsayimi)")
    ax[1].set_title("Kazanc prevalansa gore"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "11_lift_curve.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for p in sorted(curves):
        ax.plot(xs, 100*curves[p][0], label=f"model, prev %{100*p:.0f}")
    ax.plot(xs, 100*curves[p0][1], "k--", label="FIFO referans")
    ax.set_xlabel("okunan tetkik"); ax.set_ylabel("bulunan kirik %")
    ax.set_title("Prevalans duyarlilik analizi"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "12_prevalence.png", dpi=110); plt.close(fig)

    # ---------- 6) kaydet ----------
    (RUN / "triage_results.json").write_text(json.dumps(dict(
        test=dict(n_studies=int(len(st)), n_pos=int(y.sum()),
                  prevalence=float(prev_obs), auroc=float(auc),
                  auroc_ci=[float(x) for x in ci_auc],
                  threshold_locked=float(THR),
                  sens=float(sens), sens_ci=[float(x) for x in ci_se],
                  spec=float(spec), spec_ci=[float(x) for x in ci_sp],
                  ppv=float(ppv), npv=float(npv), flagged=float(fl.mean())),
        simulation=dict(n_queue=N_QUEUE, n_sim=N_SIM, read_min=READ_MIN,
                        results=results),
        assumptions=[
            "tetkik basina sabit okuma suresi",
            "kuyruk kesintisiz ve sirayla okunuyor",
            "FIFO referansi = rastgele gelis sirasi",
            "model klinik baglami gormuyor; gercek hekim gorur",
        ], seed=SEED), indent=2))
    print(f"\nKAYDEDILDI: preds_test.csv, triage_results.json, figs/11-12*.png")
    print("SONRAKI: 08_external_fracatlas.py — dis dogrulama (farkli ulke/hastane/cihaz).")