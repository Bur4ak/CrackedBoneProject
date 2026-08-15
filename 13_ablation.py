"""
13_ablation.py — ALÇI KISAYOLU ABLASYONU
------------------------------------------
IDDIA (simdiye kadar kanitlanmadi): "Alcili goruntulerle egitseydik model
'alci gorursem kirik de' kisayolunu ogrenirdi, o yuzden ED kohortuyla
egittik." Bu script iddiayi TEST EDER.

Ne yapar:
  1. AYNI mimari/hiperparametre/seed ile TUM egitim verisiyle bir model
     daha egitir (train_cohort="all": alcili + implantli + takip cekimleri
     dahil, ~14.000 goruntu vs ED kohortunun ~7.200'u)
  2. Iki modeli de AYNI ED test setinde karsilastirir
  3. KISAYOL SONDASI: alcili ama KIRIKSIZ goruntulerde iki modelin skoru.
     Kisayolu ogrenen model bunlara yuksek skor verir (cunku egitimde
     alcililarin %95,9'u kirikliydi).

BEKLENTI: "all" modeli iki kat veri gormesine ragmen ED testinde daha
kotu ya da esit cikmali; alcili-kiriksiz goruntulerde ise belirgin
sekilde daha yuksek skor vermeli. Cikmazsa iddiayi geri cekeriz.

Cikti: runs/ablation_all/best.pt, ablation_results.json,
       runs/baseline_convnext_ed/figs/18_ablation.png
Calistirma: python 13_ablation.py   (~12 dk egitim + ~1 dk degerlendirme)
"""
from pathlib import Path
import json, random, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score
import timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BASE = HERE / "runs" / "baseline_convnext_ed"
ABL  = HERE / "runs" / "ablation_all"
FIG  = BASE / "figs"; FIG.mkdir(parents=True, exist_ok=True)
MEAN, STD = 0.5, 0.25
SEED = 42

CFG = dict(model="convnext_tiny", img_w=384, img_h=640, batch=32,
           epochs=12, lr=1e-4, weight_decay=1e-4, workers=6, seed=SEED)


def seed_all(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class DS(Dataset):
    def __init__(self, frame, train):
        self.df = frame.reset_index(drop=True); self.train = train
        self.aug = v2.Compose([
            v2.RandomHorizontalFlip(0.5),
            v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=0.0),
            v2.ColorJitter(brightness=0.15, contrast=0.15)])
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = torch.from_numpy(np.asarray(Image.open(r.cache_path),
                                        dtype=np.float32) / 255.0)[None]
        if self.train: x = self.aug(x)
        return (x - MEAN) / STD, torch.tensor(float(r.fracture_visible))


@torch.no_grad()
def infer(model, frame, dev, bs=64):
    dl = DataLoader(DS(frame, False), batch_size=bs, shuffle=False,
                    num_workers=CFG["workers"], pin_memory=True)
    model.eval(); out = []
    for x, _ in dl:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x).squeeze(1).float().cpu().numpy())
    return np.concatenate(out)


def load_model(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = timm.create_model(CFG["model"], pretrained=False, num_classes=1, in_chans=1)
    m.load_state_dict(ck["model"])
    return m.to(dev).to(memory_format=torch.channels_last)


def study_auc(frame, logits):
    t = frame.assign(s=logits).groupby("study_uid").agg(
        y=("fracture_visible", "max"), s=("s", "max"))
    return roc_auc_score(t.y, t.s)


if __name__ == "__main__":
    seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    assert torch.cuda.is_available(), "CUDA yok"
    dev = torch.device("cuda")
    df = pd.read_csv(HERE / "index_cache.csv", encoding="utf-8")

    # ---------- 1) "all" modelini egit ----------
    ABL.mkdir(parents=True, exist_ok=True)
    if not (ABL / "best.pt").exists():
        tr = df[(df.split == "train") & (df.diagnosis_uncertain == 0)]
        va = df[(df.split == "val") & (df.ed_cohort == 1)]     # AYNI val
        print(f"=== ABLASYON EGITIMI (train_cohort='all') ===")
        print(f"train: {len(tr)} goruntu (%{100*tr.fracture_visible.mean():.1f} kirik)"
              f"  | alcili {int((tr.cast==1).sum())} implantli {int((tr.metal==1).sum())}")
        print(f"val  : {len(va)} goruntu (ED kohortu, baseline ile AYNI)\n")

        dl_tr = DataLoader(DS(tr, True), batch_size=CFG["batch"], shuffle=True,
                           num_workers=CFG["workers"], pin_memory=True,
                           persistent_workers=True, drop_last=True)
        model = timm.create_model(CFG["model"], pretrained=True,
                                  num_classes=1, in_chans=1)
        model = model.to(dev).to(memory_format=torch.channels_last)
        lossf = nn.BCEWithLogitsLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                                weight_decay=CFG["weight_decay"])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])
        best, rows = -1, []
        for ep in range(1, CFG["epochs"] + 1):
            model.train(); t0, tot, nb = time.time(), 0.0, 0
            for x, y in dl_tr:
                x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
                y = y.to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = lossf(model(x).squeeze(1), y)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); tot += loss.item(); nb += 1
            sch.step()
            lg = infer(model, va, dev)
            auc = roc_auc_score(va.fracture_visible.values, lg)
            flag = ""
            if auc > best:
                best = auc
                torch.save({"model": model.state_dict(), "config": CFG}, ABL / "best.pt")
                flag = "  <- best"
            print(f"ep{ep:02d}  loss {tot/nb:.4f} | val AUROC {auc:.4f} | "
                  f"{time.time()-t0:.0f}s{flag}")
            rows.append(dict(epoch=ep, loss=tot/nb, val_auroc=auc))
        pd.DataFrame(rows).to_csv(ABL / "log.csv", index=False)
        del model; torch.cuda.empty_cache()
    else:
        print("ablation_all/best.pt zaten var, egitim atlandi.\n")

    # ---------- 2) Iki modeli AYNI ED test setinde karsilastir ----------
    te = df[(df.split == "test") & (df.ed_cohort == 1)].copy()
    m_ed  = load_model(BASE / "best.pt", dev)
    m_all = load_model(ABL / "best.pt", dev)
    te["s_ed"] = infer(m_ed, te, dev)
    te["s_all"] = infer(m_all, te, dev)
    y = te.fracture_visible.values.astype(int)

    print(f"\n=== ANA KARSILASTIRMA — ED TEST SETI ({len(te)} goruntu, "
          f"{te.study_uid.nunique()} tetkik) ===")
    print(f"{'':<28}{'ED kohortu':>14}{'TUM veri':>14}{'fark':>10}")
    res = {}
    for lbl, fn in [("AUROC (goruntu)", lambda s: roc_auc_score(y, s)),
                    ("AUROC (tetkik)", lambda s: study_auc(te, s)),
                    ("AP (goruntu)", lambda s: average_precision_score(y, s))]:
        a, b = fn(te.s_ed.values), fn(te.s_all.values)
        res[lbl] = dict(ed=float(a), all=float(b))
        print(f"{lbl:<28}{a:>14.4f}{b:>14.4f}{b-a:>+10.4f}")

    n_ed = int(((df.split == "train") & (df.ed_cohort == 1) &
                (df.diagnosis_uncertain == 0)).sum())
    n_all = int(((df.split == "train") & (df.diagnosis_uncertain == 0)).sum())
    print(f"\negitim boyutu: ED {n_ed} vs TUM {n_all}  (x{n_all/n_ed:.2f})")

    # ---------- 3) KISAYOL SONDASI ----------
    # Alcili ama KIRIKSIZ goruntuler: kisayolu ogrenen model bunlara
    # yuksek skor verir (egitimde alcililarin %95,9'u kirikliydi).
    tst = df[df.split == "test"].copy()
    tst["s_ed"] = infer(m_ed, tst, dev)
    tst["s_all"] = infer(m_all, tst, dev)
    sig = lambda z: 1 / (1 + np.exp(-z))

    print(f"\n=== KISAYOL SONDASI (test bolunmesi, ortanca sigmoid skor) ===")
    print(f"{'grup':<34}{'n':>6}{'ED kohortu':>13}{'TUM veri':>12}")
    probe = {}
    for lbl, m in [("alcisiz & KIRIKSIZ", (tst.cast == 0) & (tst.fracture_visible == 0)),
                   ("ALCILI  & KIRIKSIZ", (tst.cast == 1) & (tst.fracture_visible == 0)),
                   ("alcisiz & kirikli",  (tst.cast == 0) & (tst.fracture_visible == 1)),
                   ("ALCILI  & kirikli",  (tst.cast == 1) & (tst.fracture_visible == 1))]:
        s = tst[m]
        a, b = np.median(sig(s.s_ed)), np.median(sig(s.s_all))
        probe[lbl] = dict(n=int(len(s)), ed=float(a), all=float(b))
        print(f"{lbl:<34}{len(s):>6}{a:>13.3f}{b:>12.3f}")

    cn = (tst.cast == 1) & (tst.fracture_visible == 0)
    nn_ = (tst.cast == 0) & (tst.fracture_visible == 0)
    d_ed = np.median(sig(tst[cn].s_ed)) - np.median(sig(tst[nn_].s_ed))
    d_all = np.median(sig(tst[cn].s_all)) - np.median(sig(tst[nn_].s_all))
    print(f"\nKIRIKSIZ goruntulerde ALCI'nin skora katkisi:")
    print(f"  ED kohortu modeli : {d_ed:+.3f}")
    print(f"  TUM veri modeli   : {d_all:+.3f}   <- buyukse kisayol var")

    # ---------- 4) grafik ----------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for a, col, ttl in [(ax[0], "s_ed", "ED kohortu ile egitilen"),
                        (ax[1], "s_all", "TUM veri ile egitilen")]:
        for m, lbl, c in [((tst.cast == 0) & (tst.fracture_visible == 0), "alçısız, kırıksız", "#2e86c1"),
                          ((tst.cast == 1) & (tst.fracture_visible == 0), "ALÇILI, kırıksız", "#c0392b")]:
            a.hist(sig(tst[m][col]), bins=40, alpha=.6, density=True, label=lbl, color=c)
        a.set_title(ttl); a.set_xlabel("sigmoid skor"); a.legend()
    ax[0].set_ylabel("yoğunluk")
    fig.suptitle("Alçı kısayolu sondası — kırıksız görüntülerde skor dağılımı")
    fig.tight_layout(); fig.savefig(FIG / "18_ablation.png", dpi=110); plt.close(fig)

    (HERE / "runs" / "ablation_results.json").write_text(json.dumps(dict(
        train_sizes=dict(ed=n_ed, all=n_all),
        ed_test=res, shortcut_probe=probe,
        cast_effect_on_negatives=dict(ed=float(d_ed), all=float(d_all)),
        seed=SEED), indent=2))
    print(f"\nKAYDEDILDI: runs/ablation_results.json, figs/18_ablation.png")