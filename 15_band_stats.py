"""
15_band_stats.py — SKOR BANDINA GÖRE AMPİRİK KIRIK ORANI
----------------------------------------------------------
NEDEN: "0,999" rakami hastaya da hekime de bir sey soylemiyor. Anlamli
cumle su: "Dogrulama setinde bu banttaki 412 goruntunun 401'inde (%97,3)
radyolog kirik bildirdi."

Bu, kalibre olasiligin ampirik karsiligidir. Kalibrasyon zaten bunu
hedefler ama GOZLENEN frekans daha durusttur: kalibrasyon hatasini
gizlemez ve "X vakadan Y'sinde" formu cok daha anlasilirdir.

VALIDASYON setinden hesaplanir (esik de orada secildi; test muhurlu kalir).
Wilson guven araligi ile birlikte raporlanir.

Cikti: runs/baseline_convnext_ed/band_stats.json
Calistirma: python 15_band_stats.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from calib import METHODS

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "baseline_convnext_ed"

cj = json.loads((RUN / "calibration.json").read_text(encoding="utf-8"))
cal = METHODS[cj["method"]].from_params(cj["calibrator_params"])
THR = float(cj["threshold_95"])

pv = pd.read_csv(RUN / "preds_val.csv", encoding="utf-8")
pv["cal"] = np.clip(cal.predict(pv.prob.values), 0, 1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


BANDS = [(0.90, 1.01, "≥ 0,90"),
         (0.50, 0.90, "0,50 – 0,90"),
         (THR,  0.50, f"{THR:.2f} – 0,50"),
         (0.00, THR,  f"< {THR:.2f}")]

print(f"=== AMPİRİK KIRIK ORANI (validasyon, {len(pv)} görüntü) ===")
print(f"{'skor bandı':<16}{'n':>7}{'kırıklı':>9}{'oran':>9}{'%95 GA':>18}")
out = []
for lo, hi, lbl in BANDS:
    s = pv[(pv.cal >= lo) & (pv.cal < hi)]
    n, k = len(s), int(s.fracture_visible.sum())
    if n == 0:
        continue
    ci = wilson(k, n)
    out.append(dict(lo=float(lo), hi=float(hi), label=lbl, n=n, n_fx=k,
                    rate=k / n, ci=[float(ci[0]), float(ci[1])]))
    print(f"{lbl:<16}{n:>7}{k:>9}{100*k/n:>8.1f}%"
          f"{100*ci[0]:>10.1f}–{100*ci[1]:.1f}")

# ince granul: 10 esit sayili kutu (guvenilirlik icin)
q = np.quantile(pv.cal, np.linspace(0, 1, 11))
fine = []
for i in range(10):
    m = (pv.cal >= q[i]) & ((pv.cal < q[i+1]) if i < 9 else (pv.cal <= q[i+1]))
    s = pv[m]
    if len(s):
        fine.append(dict(mean_score=float(s.cal.mean()), n=int(len(s)),
                         rate=float(s.fracture_visible.mean())))

(RUN / "band_stats.json").write_text(json.dumps(dict(
    source="validation split, image level",
    n_total=int(len(pv)), threshold=THR,
    prevalence=float(pv.fracture_visible.mean()),
    bands=out, fine=fine), indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nKAYDEDILDI: band_stats.json")