"""
14_localization.py — ISI HARITASI LOKALIZASYON ISABETI
--------------------------------------------------------
Arayuzde kutu gosteriyoruz ama "dogru yeri gosteriyor mu" hic olculmedi.
Bu script olcer.

METRIK — "pointing game" (literaturde standart):
  Isi haritasinin TEPE NOKTASI, gercek kirik kutusunun icine dusuyor mu?

SANS TABANI SART: kutular goruntunun kucuk bir kismini kaplar. Rastgele
bir nokta secseydik isabet olasiligi = kutularin kapladigi alan orani.
Bu taban olmadan "%60 isabet" rakami yorumlanamaz.

Ek olarak:
  - Skor bandina gore isabet (dusuk skorlu vakalarda CAM anlamsizdir)
  - Gevsetilmis isabet: tepe, kutunun %25 genisletilmis halinde mi
  - Kutu-ici enerji orani: CAM kutlesinin ne kadari kutu icinde

Cikti: runs/baseline_convnext_ed/localization.json,
       figs/19_localization.png, 20_loc_examples.png
Calistirma: python 14_localization.py   (~2 dk)
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp

HERE = Path(__file__).resolve().parent
RUN  = HERE / "runs" / "baseline_convnext_ed"
FIG  = RUN / "figs"; FIG.mkdir(parents=True, exist_ok=True)
LBL  = HERE.parent / "archive" / "folder_structure" / "yolov5" / "labels"
TW, TH = 384, 640
MEAN, STD = 0.5, 0.25
FRACTURE = 3


def gt_boxes(stem, geo):
    """Orijinal normalize YOLO kutulari -> onbellek piksel koordinatlari."""
    nw, nh, px, py = geo
    out = []
    f = LBL / f"{stem}.txt"
    if not f.exists():
        return out
    for l in f.read_text().splitlines():
        q = l.split()
        if len(q) == 5 and int(float(q[0])) == FRACTURE:
            xc, yc, w, h = map(float, q[1:])
            cx, cy = xc * nw + px, yc * nh + py
            bw, bh = w * nw, h * nh
            out.append((cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2))
    return out


def cam_of(model, dev, canvas):
    x = torch.from_numpy(canvas.astype(np.float32) / 255.0)[None, None]
    x = ((x - MEAN) / STD).to(dev)
    feats = model.forward_features(x)
    feats.retain_grad()
    logit = model.forward_head(feats).squeeze()
    model.zero_grad(set_to_none=True)
    logit.backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = (w * feats).sum(1, keepdim=True).relu()
    cam = F.interpolate(cam, size=(TH, TW), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min()) if cam.max() > cam.min() \
        else np.zeros_like(cam)
    return cam, float(torch.sigmoid(logit.detach()).cpu())


def inside(pt, boxes, pad=0.0):
    x, y = pt
    for x0, y0, x1, y1 in boxes:
        w, h = x1 - x0, y1 - y0
        if x0 - pad*w <= x <= x1 + pad*w and y0 - pad*h <= y <= y1 + pad*h:
            return True
    return False


def box_mask(boxes):
    m = np.zeros((TH, TW), bool)
    for x0, y0, x1, y1 in boxes:
        m[max(0,int(y0)):min(TH,int(np.ceil(y1))),
          max(0,int(x0)):min(TW,int(np.ceil(x1)))] = True
    return m


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA yok"
    dev = torch.device("cuda")
    df = pd.read_csv(HERE / "index_cache.csv", encoding="utf-8")
    te = df[(df.split == "test") & (df.ed_cohort == 1) &
            (df.fracture_visible == 1)].copy()
    print(f"=== LOKALIZASYON ISABETI ===")
    print(f"degerlendirilen: {len(te)} kirikli goruntu (ED test kohortu)")

    ck = torch.load(RUN / "best.pt", map_location=dev, weights_only=False)
    model = timm.create_model(ck["config"]["model"], pretrained=False,
                              num_classes=1, in_chans=1)
    model.load_state_dict(ck["model"])
    model = model.to(dev).eval().to(memory_format=torch.channels_last)

    rows = []
    for i, r in enumerate(te.itertuples(), 1):
        boxes = gt_boxes(r.filestem, (r.new_w, r.new_h, r.pad_x, r.pad_y))
        if not boxes:
            continue
        canvas = np.asarray(Image.open(r.cache_path))
        cam, p = cam_of(model, dev, canvas)
        py_, px_ = np.unravel_index(cam.argmax(), cam.shape)
        bm = box_mask(boxes)
        rows.append(dict(
            filestem=r.filestem, prob=p,
            hit=int(inside((px_, py_), boxes)),
            hit_loose=int(inside((px_, py_), boxes, pad=0.25)),
            chance=float(bm.mean()),                    # kutu alan orani
            energy=float(cam[bm].sum() / max(cam.sum(), 1e-9)),
            n_box=len(boxes)))
        if i % 100 == 0:
            print(f"  {i}/{len(te)}")
    L = pd.DataFrame(rows)

    hit, loose = L.hit.mean(), L.hit_loose.mean()
    chance = L.chance.mean()
    print(f"\n=== SONUC ({len(L)} goruntu) ===")
    print(f"kutularin kapladigi ortalama alan (SANS TABANI) : {100*chance:>5.1f}%")
    print(f"tepe nokta kutunun ICINDE                       : {100*hit:>5.1f}%"
          f"   ({hit/chance:.1f}x sans)")
    print(f"tepe nokta %25 genisletilmis kutuda             : {100*loose:>5.1f}%")
    print(f"CAM enerjisinin kutu icinde kalan orani         : {100*L.energy.mean():>5.1f}%"
          f"   ({L.energy.mean()/chance:.1f}x sans)")

    print(f"\n=== SKOR BANDINA GORE (CAM dusuk skorlarda anlamsizdir) ===")
    print(f"{'skor bandi':<16}{'n':>6}{'isabet':>9}{'gevsek':>9}{'enerji':>9}")
    bands, out_bands = [(0.9, 1.01, "≥0.90"), (0.5, 0.9, "0.50–0.90"),
                        (0.128, 0.5, "0.13–0.50"), (0.0, 0.128, "<0.13 (kaçan)")], []
    for lo, hi, lbl in bands:
        s = L[(L.prob >= lo) & (L.prob < hi)]
        if len(s):
            out_bands.append(dict(band=lbl, n=int(len(s)), hit=float(s.hit.mean()),
                                  loose=float(s.hit_loose.mean()),
                                  energy=float(s.energy.mean())))
            print(f"{lbl:<16}{len(s):>6}{100*s.hit.mean():>8.1f}%"
                  f"{100*s.hit_loose.mean():>8.1f}%{100*s.energy.mean():>8.1f}%")

    # ---------- grafikler ----------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    b = [o["band"] for o in out_bands]
    x = np.arange(len(b))
    ax[0].bar(x - .2, [100*o["hit"] for o in out_bands], .4, label="tam isabet")
    ax[0].bar(x + .2, [100*o["loose"] for o in out_bands], .4, label="gevşek (%25)")
    ax[0].axhline(100*chance, color="red", ls="--", label=f"şans tabanı %{100*chance:.1f}")
    ax[0].set_xticks(x); ax[0].set_xticklabels(b, fontsize=9)
    ax[0].set_ylabel("isabet oranı (%)"); ax[0].legend()
    ax[0].set_title("Tepe noktası gerçek kutuda mı?")

    ax[1].scatter(L.prob, L.energy, s=6, alpha=.25)
    ax[1].axhline(chance, color="red", ls="--", label="şans tabanı")
    ax[1].set_xlabel("öncelik skoru"); ax[1].set_ylabel("kutu içi CAM enerjisi")
    ax[1].set_title("Skor arttıkça odak keskinleşiyor mu?"); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "19_localization.png", dpi=110); plt.close(fig)

    # ornekler: 4 isabet + 4 iska (yuksek skorlulardan)
    hi_ = L[L.prob >= 0.5]
    ex = pd.concat([hi_[hi_.hit == 1].head(4), hi_[hi_.hit == 0].head(4)])
    if len(ex):
        fig, axes = plt.subplots(2, 4, figsize=(16, 10))
        for a in axes.ravel(): a.axis("off")
        for a, (_, e) in zip(axes.ravel(), ex.iterrows()):
            r = te[te.filestem == e.filestem].iloc[0]
            canvas = np.asarray(Image.open(r.cache_path))
            cam, _ = cam_of(model, dev, canvas)
            a.imshow(canvas, cmap="gray"); a.imshow(cam, cmap="jet", alpha=.4)
            for x0, y0, x1, y1 in gt_boxes(r.filestem, (r.new_w, r.new_h, r.pad_x, r.pad_y)):
                a.add_patch(mp.Rectangle((x0, y0), x1-x0, y1-y0, fill=False,
                                         lw=2, color="lime"))
            py_, px_ = np.unravel_index(cam.argmax(), cam.shape)
            a.plot(px_, py_, "w*", ms=16, mec="k")
            a.axis("off")
            a.set_title(f"{'İSABET' if e.hit else 'ISKA'}  p={e.prob:.2f}", fontsize=10)
        fig.suptitle("Yeşil = gerçek kırık kutusu · Beyaz yıldız = ısı haritası tepesi")
        fig.tight_layout(); fig.savefig(FIG / "20_loc_examples.png", dpi=100); plt.close(fig)

    (RUN / "localization.json").write_text(json.dumps(dict(
        n=int(len(L)), chance_baseline=float(chance),
        pointing_hit=float(hit), pointing_hit_loose=float(loose),
        hit_over_chance=float(hit/chance),
        cam_energy_in_box=float(L.energy.mean()),
        by_band=out_bands,
        note="pointing game: CAM tepe noktasi gercek kirik kutusunun icinde mi"),
        indent=2))
    print(f"\nKAYDEDILDI: localization.json, figs/19-20*.png")