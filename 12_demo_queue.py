"""
12_demo_queue.py — Arayuzu ADIL kosulda denemek icin demo kuyrugu
-------------------------------------------------------------------
NEDEN GEREKLI: archive/ icinden rastgele secilen bir dosya alcili bir
kontrol cekimi olabilir. Model ED KOHORTU ile egitildi
(initial_exam=1 & cast=0 & metal=0) -> alcili/implantli goruntuler
modelin gecerlilik alani DISINDA. Olculen %94 duyarlilik / %88 ozgulluk
sadece ED kohortunda gecerli.

Ne yapar: test bolunmesinden, ED kohortundan, gercekci prevalansla
N tetkik secer, orijinal PNG'leri demo_queue/ klasorune kopyalar ve
cevap anahtarini yazar.

Cikti: demo_queue/*.png  +  demo_queue/_CEVAP_ANAHTARI.csv
Calistirma: python 12_demo_queue.py
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "demo_queue"
N_STUDIES = 12          # kac tetkik (her tetkik 1-2 goruntu)
PREVALENCE = None       # None = test setinin gercek orani; ya da 0.20 gibi
SEED = 7

df = pd.read_csv(HERE / "index_split.csv", encoding="utf-8")
te = df[(df.split == "test") & (df.ed_cohort == 1)].copy()

st = (te.groupby("study_uid")
        .agg(y=("fracture_visible", "max"), n=("filestem", "size"))
        .reset_index())
rng = np.random.default_rng(SEED)

if PREVALENCE is None:
    pick = st.sample(N_STUDIES, random_state=SEED)
else:
    npos = max(1, int(round(N_STUDIES * PREVALENCE)))
    pick = pd.concat([
        st[st.y == 1].sample(npos, random_state=SEED),
        st[st.y == 0].sample(N_STUDIES - npos, random_state=SEED)])

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()

rows = []
for uid in pick.study_uid:
    for r in te[te.study_uid == uid].itertuples():
        shutil.copy(r.img_path, OUT / f"{r.filestem}.png")
        rows.append(dict(dosya=f"{r.filestem}.png", tetkik=uid,
                         GERCEK_KIRIK=int(r.fracture_visible),
                         projeksiyon=r.projection, yas=r.age,
                         belirsiz=r.diagnosis_uncertain))

key = pd.DataFrame(rows).sort_values("dosya")
key.to_csv(OUT / "_CEVAP_ANAHTARI.csv", index=False, encoding="utf-8-sig")

print(f"KLASOR: {OUT}")
print(f"{len(key)} goruntu / {len(pick)} tetkik")
print(f"kirikli tetkik: {int(pick.y.sum())}/{len(pick)} (%{100*pick.y.mean():.0f})")
print(f"kirikli goruntu: {int(key.GERCEK_KIRIK.sum())}/{len(key)}")
print("\nSIMDI: streamlit uygulamasina bu klasordeki TUM PNG'leri yukle.")
print("Siralamayi gordukten SONRA _CEVAP_ANAHTARI.csv'yi ac ve karsilastir.")
print("(Once anahtara bakarsan kendini kandirmis olursun.)")