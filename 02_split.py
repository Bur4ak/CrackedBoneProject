"""
02_split.py — ADIM 2: Hasta bazli bolunme + ED kohortu
-------------------------------------------------------
Ne yapar: train/val/test bolunmesini HASTA bazinda kurar (70/15/15) ve
sizinti olmadigini assert ile kanitlar. Ayrica "ED kohortu" tanimlar:
initial_exam=1 & cast=0 & metal=0 -> gercek acil servis senaryosu.

Neden hasta bazli: 6091 hastadan 10699 tetkik cikmis. Ayni cocuk hem ilk
cekimde hem alci kontrolunde var. Tetkik bazli bolseydik ayni bilegi hem
egitir hem test ederdik -> test skoru sisirilir.

Neden ED kohortu: tum veride kirik orani %66.7 ama bunun buyuk kismi takip
cekimi. Alcili goruntulerin %95.9'u kirikli -> model "alci gorursem kirik de"
kisayolunu ogrenebilir. ED kohortunda prevalans %42'ye iniyor.

Cikti: index_split.csv (goruntu seviyesi), index_study.csv (tetkik seviyesi)
Calistirma: python 02_split.py   (gerekir: pip install pandas scikit-learn)
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "index_master.csv", encoding="utf-8")
SEED = 42

if "study_uid" not in df.columns:
    df["study_uid"] = df["patient_id"].astype(str) + "_" + df["study_number"].astype(str)

# ---------- 1) Kohortlar: prevalans nereye iniyor? ----------
df["ed_cohort"] = ((df["initial_exam"] == 1) &
                   (df["cast"] == 0) &
                   (df["metal"] == 0)).astype(int)

print("=== PREVALANS (goruntu seviyesi) ===")
def prev(mask, name):
    s = df[mask]
    print(f"{name:<40}{len(s):>7} gor.  kirik {100*s['fracture_visible'].mean():>5.1f}%")

prev(df["filestem"].notna(),                        "TUM VERI")
prev(df["initial_exam"] == 1,                       "initial_exam=1")
prev(df["cast"] == 0,                               "cast=0")
prev((df["initial_exam"] == 1) & (df["cast"] == 0), "initial_exam=1 & cast=0")
prev(df["ed_cohort"] == 1,                          "ED KOHORTU")

# ---------- 2) Hasta bazli split ----------
pat = df.groupby("patient_id").agg(
    n_img=("filestem", "size"),
    any_fx=("fracture_visible", "max"),
    any_ed=("ed_cohort", "max"),
).reset_index()

tr, tmp = train_test_split(pat, test_size=0.30, stratify=pat["any_fx"], random_state=SEED)
va, te  = train_test_split(tmp, test_size=0.50, stratify=tmp["any_fx"], random_state=SEED)

assign = {}
for name, sub in [("train", tr), ("val", va), ("test", te)]:
    assign.update({p: name for p in sub["patient_id"]})
df["split"] = df["patient_id"].map(assign)

# ---------- 3) SIZINTI KONTROLU ----------
sets = {k: set(df.loc[df.split == k, "patient_id"]) for k in ["train", "val", "test"]}
for a in ["train", "val", "test"]:
    for b in ["train", "val", "test"]:
        if a < b:
            assert not (sets[a] & sets[b]), f"SIZINTI: {a}-{b}"
assert df["split"].notna().all(), "atanmamis satir var"
print("\n[OK] hasta sizintisi yok")

# ---------- 4) Split raporu ----------
print("\n=== SPLIT ===")
print(f"{'split':<7}{'hasta':>7}{'tetkik':>8}{'goruntu':>9}{'kirik%':>8}{'ED_gor':>8}{'ED_kirik%':>10}")
for k in ["train", "val", "test"]:
    s = df[df.split == k]
    ed = s[s.ed_cohort == 1]
    print(f"{k:<7}{s.patient_id.nunique():>7}{s.study_uid.nunique():>8}{len(s):>9}"
          f"{100*s.fracture_visible.mean():>7.1f}%{len(ed):>8}{100*ed.fracture_visible.mean():>9.1f}%")

# ---------- 5) Tetkik seviyesi tablo ----------
# Triyaj birimi = TETKIK (hekim iki projeksiyona birden bakar).
# Etiket: herhangi bir projeksiyonda kirik gorunuyorsa tetkik pozitif (max).
study = (df.groupby(["study_uid", "patient_id", "split"])
           .agg(y=("fracture_visible", "max"),
                n_img=("filestem", "size"),
                ed=("ed_cohort", "max"),
                cast=("cast", "max"),
                age=("age", "first"))
           .reset_index())
print(f"\ntetkik tablosu: {len(study)} satir")
print("tetkik seviyesi kirik orani, ED kohortu:",
      f"{study.loc[study.ed==1,'y'].mean():.3f}")

# ---------- 6) Agfa (cihaz kaymasi mini-testi) ----------
agfa = df[df.device_manufacturer == "Agfa"]
print(f"\nAgfa: {len(agfa)} goruntu, {agfa.patient_id.nunique()} hasta, "
      f"kirik {100*agfa.fracture_visible.mean():.1f}%")
print("Agfa hastalarinin split dagilimi:", agfa.split.value_counts().to_dict())

# ---------- 7) Kaydet ----------
df.to_csv(HERE / "index_split.csv", index=False, encoding="utf-8")
study.to_csv(HERE / "index_study.csv", index=False, encoding="utf-8")
print(f"\nKAYDEDILDI: index_split.csv ({len(df)}), index_study.csv ({len(study)})")