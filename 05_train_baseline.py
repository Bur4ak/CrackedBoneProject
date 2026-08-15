"""
05_train_baseline.py — ADIM 5: Baseline siniflandirici (kirik var/yok)
-----------------------------------------------------------------------
Ne yapar: Onbellekteki 384x640 goruntulerle ConvNeXt-Tiny egitir,
her epoch val AUROC olcer (goruntu + tetkik seviyesi), en iyi modeli ve
val tahminlerini kaydeder.

TASARIM KARARLARI (neden boyle):
- ED kohortuyla egitim (initial_exam=1, cast=0, metal=0): alci/implant
  kisayolu bastan kapali. Ablasyon icin train_cohort="all" bayragi var.
- diagnosis_uncertain EGITIMDEN cikarildi, val/test'te DURUYOR:
  radyologun emin olamadigi 0'lar kacirilmis silik kirik olabilir;
  onlari "kesin saglam" diye ogretmek %95 duyarlilik hedefinin tersine iter.
- ConvNeXt-Tiny pretrained, in_chans=1: timm ilk konvolusyonu tek kanala
  uyarlar (RGB agirliklarini toplar), gri rontgende kayip yok.
- hflip augmentasyonu SART: lateralite kisayolunun ikinci kilidi
  (kiriklilarin %57.6'si sol bilek + isaretci konumu dis tarafta).
- Label smoothing YOK: kalibrasyon Adim 6'da acikca yapilacak (Platt/
  isotonic); smoothing olasiliklari yapay olarak 0.5'e ceker.
- bf16 autocast: Blackwell'de hizli, GradScaler gerektirmez.
- TEST MUHURLU: bu script test setine hic dokunmaz. Esik secimi val'de
  (Adim 6), test tek sefer en sonda (Adim 7).

Cikti: runs/<run_name>/best.pt, log.csv, preds_val.csv, config.json
Calistirma: python 05_train_baseline.py
Gerekli:
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install timm
  (RTX 50 serisi = Blackwell = sm_120 -> cu128 derlemesi SART,
   yoksa "no kernel image for sm_120" hatasi alirsin)
Sure: ~15-25 dk. OOM olursa CFG["batch"] = 16 yap.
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

HERE = Path(__file__).resolve().parent

CFG = dict(
    run_name="baseline_convnext_ed",
    model="convnext_tiny",
    train_cohort="ed",              # "ed" | "all" (ablasyon)
    exclude_uncertain_train=True,
    img_w=384, img_h=640,
    batch=32,
    epochs=12,
    lr=1e-4,
    weight_decay=1e-4,
    workers=6,
    seed=42,
)
MEAN, STD = 0.5, 0.25


def seed_all(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class XrayDS(Dataset):
    def __init__(self, frame, train):
        self.df = frame.reset_index(drop=True)
        self.train = train
        self.aug = v2.Compose([
            v2.RandomHorizontalFlip(0.5),
            v2.RandomAffine(degrees=10, translate=(0.05, 0.05),
                            scale=(0.9, 1.1), fill=0.0),
            v2.ColorJitter(brightness=0.15, contrast=0.15),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = torch.from_numpy(
            np.asarray(Image.open(r.cache_path), dtype=np.float32) / 255.0)[None]
        if self.train:
            x = self.aug(x)
        x = (x - MEAN) / STD
        return x, torch.tensor(float(r.fracture_visible))


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(x).squeeze(1)
        ps.append(torch.sigmoid(logit.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)


def study_auroc(frame, probs):
    t = frame.assign(prob=probs).groupby("study_uid").agg(
        y=("fracture_visible", "max"), prob=("prob", "max"))
    return roc_auc_score(t.y, t.prob)


if __name__ == "__main__":                       # Windows workers icin ZORUNLU
    seed_all(CFG["seed"])
    torch.backends.cudnn.benchmark = True

    assert torch.cuda.is_available(), (
        "CUDA gorunmuyor. Kurulum:\n"
        "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")
    dev = torch.device("cuda")

    # ---------- veri ----------
    df = pd.read_csv(HERE / "index_cache.csv", encoding="utf-8")

    tr = df[df.split == "train"]
    if CFG["train_cohort"] == "ed":
        tr = tr[tr.ed_cohort == 1]
    n_unc = int((tr.diagnosis_uncertain == 1).sum())
    if CFG["exclude_uncertain_train"]:
        tr = tr[tr.diagnosis_uncertain == 0]
    va = df[(df.split == "val") & (df.ed_cohort == 1)]   # esik/kalibrasyon populasyonu

    print(f"train: {len(tr)} goruntu (%{100*tr.fracture_visible.mean():.1f} kirik)"
          f"  [uncertain cikarildi: {n_unc}]")
    print(f"val  : {len(va)} goruntu (%{100*va.fracture_visible.mean():.1f} kirik)"
          f"  {va.study_uid.nunique()} tetkik")

    dl_tr = DataLoader(XrayDS(tr, True), batch_size=CFG["batch"], shuffle=True,
                       num_workers=CFG["workers"], pin_memory=True,
                       persistent_workers=True, drop_last=True)
    dl_va = DataLoader(XrayDS(va, False), batch_size=CFG["batch"] * 2, shuffle=False,
                       num_workers=CFG["workers"], pin_memory=True,
                       persistent_workers=True)

    # ---------- model ----------
    model = timm.create_model(CFG["model"], pretrained=True,
                              num_classes=1, in_chans=1)
    model = model.to(dev).to(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(torch.zeros(2, 1, CFG["img_h"], CFG["img_w"], device=dev)
              .to(memory_format=torch.channels_last))
    print("GPU OK:", torch.cuda.get_device_name(0), "\n")

    lossf = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                            weight_decay=CFG["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])

    out = HERE / "runs" / CFG["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(CFG, indent=2))
    log_rows, best_auc = [], -1.0

    # ---------- egitim ----------
    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, y in dl_tr:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x).squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        sch.step()

        probs, ys = predict(model, dl_va, dev)
        auc_img = roc_auc_score(ys, probs)
        ap_img = average_precision_score(ys, probs)
        auc_st = study_auroc(va, probs)
        sec = time.time() - t0

        flag = ""
        if auc_img > best_auc:
            best_auc = auc_img
            torch.save({"model": model.state_dict(), "config": CFG}, out / "best.pt")
            flag = "  <- best kaydedildi"
        print(f"ep{ep:02d}  loss {tot/nb:.4f} | val AUROC goruntu {auc_img:.4f} "
              f"tetkik {auc_st:.4f} | AP {ap_img:.4f} | {sec:.0f}s{flag}")
        log_rows.append(dict(epoch=ep, train_loss=tot/nb, val_auroc_img=auc_img,
                             val_auroc_study=auc_st, val_ap_img=ap_img,
                             lr=sch.get_last_lr()[0], sec=sec))
        pd.DataFrame(log_rows).to_csv(out / "log.csv", index=False)

    # ---------- en iyi modelle val tahminleri (Adim 6'nin girdisi) ----------
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    probs, ys = predict(model, dl_va, dev)
    preds = va[["filestem", "study_uid", "patient_id", "fracture_visible",
                "diagnosis_uncertain", "age", "projection", "laterality"]].copy()
    preds["prob"] = probs
    preds.to_csv(out / "preds_val.csv", index=False, encoding="utf-8")

    print(f"\nEN IYI: val AUROC goruntu {best_auc:.4f} | tetkik {study_auroc(va, probs):.4f}")
    print(f"KAYDEDILDI: {out}\\best.pt, log.csv, preds_val.csv")
    print("SONRAKI: 06_calibrate.py bu preds_val.csv uzerinde kalibrasyon + "
          "%95 duyarlilik esigi secer. TEST HALA MUHURLU.")