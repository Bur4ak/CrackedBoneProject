<div align="right">

[🇹🇷 Türkçe](README.md) · **🇬🇧 English**

</div>

# 🦴 Emergency Department Radiograph Triage Assistant

**A triage system that produces a fracture priority score for pediatric wrist radiographs.**
It does not diagnose — it reorders the queue of waiting radiographs so the physician knows
what to look at first. The final decision always belongs to the clinician.

---

> ### TL;DR
>
> | | |
> |---|---|
> | **Internal test** (Graz, sealed) | AUROC **0.969** · sensitivity **94.0%** · specificity **88.2%** |
> | **Triage gain** | Fracture cases advance **25.4 positions** on average — **94%** of the theoretical maximum |
> | **At 10% prevalence** | **87.3%** of fractures found in the first 10 reads (FIFO: 10.1%) |
> | **Heatmap localization** | In high-score cases the peak lands inside the true fracture box **76.3%** of the time — **35×** chance |
> | **External validation** (FracAtlas, Bangladesh) | AUROC **0.58** — the model **does not generalize** beyond its own centre |
>
> That last row is not a failure; it is the project's **central finding**. Most comparable projects never run this measurement.

---

## What makes this project different

GitHub is full of "85% accuracy on MURA" projects. What sets this one apart is not the
architecture — it is the **methodology**:

| | |
|---|---|
| 🎯 **Sensitivity fixed in advance** | The threshold was **locked on validation** at 95% sensitivity and never retuned on the test set |
| ⏱️ **The metric is time, not accuracy** | A 100-study night-shift queue was simulated; what we measure is *time saved* |
| 🌍 **External validation performed** | Different country, hospital and device. The result was poor and is **reported as-is** |
| 🔍 **Shortcuts hunted** | Cast, implant, L/R marker, laterality imbalance — identified and **quantified by ablation** |
| 📍 **The explanation was validated** | Whether the heatmap points at the right region was measured against a chance baseline |
| 📉 **Errors analysed** | Missed cases were characterised and reported with images |

---

## 📊 Results

### Internal test — sealed, opened once

869 studies / 743 patients. The threshold was locked on validation (`t = 0.1283`);
**no tuning whatsoever** was performed on the test set.

| Metric | Validation | **Test** |
|---|---|---|
| AUROC (study level) | 0.9755 | **0.9694** `[0.957–0.981]` |
| Sensitivity | 95.0% | **94.0%** `[91.7–96.3]` |
| Specificity | 89.1% | **88.2%** `[85.2–91.2]` |
| PPV / NPV | 88.2% / 95.4% | **87.3% / 94.5%** |

The drop in sensitivity was **predicted in advance**: because the threshold was chosen to
hit exactly 95% on validation, some loss on unseen data is expected. The confidence
interval still covers 95%.

![ROC and PR curves](runs/baseline_convnext_ed/figs/09_roc_pr.png)

**Sensitivity–specificity trade-off (validation):**

| Target sensitivity | Threshold | Specificity | PPV | Flagged |
|---|---|---|---|---|
| 90.0% | 0.3200 | 95.7% | 94.8% | 44.0% |
| 92.5% | 0.1960 | 94.4% | 93.5% | 45.9% |
| **95.0%** | **0.1283** | **89.1%** | **88.2%** | **49.9%** |
| 97.5% | 0.0726 | 63.7% | 69.9% | 64.6% |
| 99.0% | 0.0608 | 46.8% | 61.6% | 74.4% |

Going from 95% to 97.5% costs a quarter of the specificity. **The 95% choice sits right at
that elbow** — it is not arbitrary.

---

### 🔢 What does the score mean? — empirical band table

A calibrated probability is an abstract number. Its real meaning is **how often a
radiologist reported a fracture** among images receiving that score:

| Score band | Images | With fracture | Without | **Observed rate** | 95% CI |
|---|---|---|---|---|---|
| ≥ 0.90 | 585 | 575 | 10 | **98.3%** | 96.9–99.1% |
| 0.50 – 0.90 | 38 | 25 | 13 | 65.8% | 49.9–78.8% |
| 0.13 – 0.50 | 111 | 45 | 66 | 40.5% | 31.9–49.8% |
| < 0.13 | 919 | 37 | 882 | **4.0%** | 2.9–5.5% |

The separation is sharp and monotone. The bottom row is the numerical meaning of the
warning "a low priority score does not mean there is no fracture": **37 of those 919
images did contain one.**

The interface and the PDF report show this sentence for every case — not "98.3%", but
*"of the 585 images in this band, a radiologist reported a fracture in 575."*

---

### ⏱️ Triage simulation — the real output

A 100-study night-shift queue, 2000 repetitions, assuming 4 minutes of reading per study.

![Queue progress curve](runs/baseline_convnext_ed/figs/11_lift_curve.png)

In the left panel the model curve tracks the **perfect-ordering curve almost exactly** for
the first ~38 studies.

**At the observed prevalence (46.4%):**

| | Model | FIFO | Difference |
|---|---|---|---|
| Mean queue position of a fracture case | **25.1** | 50.5 | **+25.3 positions** |
| Reaching 80% of fractures | **37.2** | 79.4 | +42.2 positions |
| Fractures found in first 25 reads | **54.3%** | 24.9% | +29.4 points |

Perfect ordering at this prevalence could lower the mean to at best 23.5. The model
reaches 25.1 — **94% of the achievable gain.**

**The lower the prevalence, the larger the gain:**

![Prevalence sensitivity analysis](runs/baseline_convnext_ed/figs/12_prevalence.png)

| Prevalence | Fractures found in first 10 reads | Reaching 50% of fractures |
|---|---|---|
| 46% | 21.7% *(FIFO 9.9%)* | position 23 *(FIFO 49.3)* |
| 30% | 33.3% | position 15 |
| 20% | 50.0% | position 10 |
| **10%** | **87.3%** *(FIFO 10.1%)* | **position 5** *(FIFO 45.6)* |

> ⚠️ **Honesty note:** the shift does not get shorter — 100 studies still take 400 minutes.
> The gain is in *when* fracture cases are seen. Also, the low-prevalence scenarios were
> simulated by resampling the same test positives; a genuinely low-prevalence queue would
> likely contain subtler fractures, so these figures may be optimistic.

---

### 📍 Does the heatmap point at the right place?

The interface draws a box — but does it mark where the fracture actually is? We measured it.
**Metric:** does the peak of the heatmap fall inside the box a radiologist drew?

**The chance baseline is essential:** fracture boxes cover on average **1.9%** of the image.
Without that baseline no hit rate can be interpreted.

![Localization accuracy](runs/baseline_convnext_ed/figs/19_localization.png)

| Score band | n | Exact hit | Loose (box expanded 25%) |
|---|---|---|---|
| **≥ 0.90** | 608 | **76.3%** | **94.7%** |
| 0.50–0.90 | 13 | 15.4% | 38.5% |
| 0.13–0.50 | 15 | 26.7% | 40.0% |
| < 0.13 (missed) | 70 | 4.3% | 4.3% |

**Overall: 67.0% exact hits — 35× chance.**

Two findings matter here:

1. **The box is reliable exactly where it needs to be.** For cases at the top of the queue,
   the peak lands *inside* the true fracture three times out of four, and near it nineteen
   times out of twenty.
2. **The explanation collapses together with the prediction.** When the model fails to find
   the fracture (score < 0.13), the hit rate is 4.3% — chance level. The system does not
   confidently mark a wrong location. That is precisely the behaviour one wants from an
   explainability method.

![Localization examples](runs/baseline_convnext_ed/figs/20_loc_examples.png)

In most of the "miss" examples in the bottom row the peak sits **just outside the box
border** — not in the wrong anatomy, a few pixels off. The jump of the loose hit rate to
94.7% confirms this.

**This measurement became a product decision:** when the score is below the threshold, the
interface now **shows no box** and states "the model found no distinct focus".

---

### 🧪 The cast shortcut — ablation (the prediction failed)

**Claim:** *"If we trained on casted images, the model would learn the shortcut 'if I see a
cast, say fracture'."*
A second model was trained with identical architecture, hyperparameters and seed on the
full data (13,897 images, 1.93× the ED cohort) and compared on the same ED test set.

| ED test set | Trained on ED cohort | Trained on all data |
|---|---|---|
| AUROC (image level) | 0.9649 | **0.9699** |
| AUROC (study level) | 0.9694 | 0.9701 |

**The claim was not supported.** The difference is far below the confidence interval of the
test AUROC (±0.012) — they are equivalent in practice. Casted data does not damage the model.

**But the shortcut probe found something else entirely:**

![Cast ablation](runs/baseline_convnext_ed/figs/18_ablation.png)

| Median score on fracture-free images | n | ED model | All-data model |
|---|---|---|---|
| no cast & no fracture | 977 | 0.012 | 0.023 |
| **CASTED & no fracture** | 38 | **0.856** | **0.989** |

**Both models call casted fracture-free images "fracture" with near certainty.** For the
all-data model this is expected (95.9% of casted images in training had fractures). The ED
model gives 0.856 despite never having seen a cast — it did not learn the shortcut, but a
casted image is simply **out of distribution** for it.

**The conclusion is a deployment requirement:** a real emergency queue will contain
follow-up radiographs, and when it does the system pushes them to the top — patients who
already have a diagnosis jump ahead of acute cases. **They must be filtered out before the
queue** (via an `initial_exam` flag or a cast classifier).

*(38 casted fracture-free images is a small sample; the effect is large enough to be
meaningful but should not carry the argument alone.)*

---

### 🔎 False negative analysis

![Missed positives](runs/baseline_convnext_ed/figs/10_fn_gallery.png)

| | Missed (20) | Caught (382) |
|---|---|---|
| `diagnosis_uncertain` | **30.0%** | 2.1% |
| Min. box area (percentile) | 33.6 | 38.1 |
| Median age | 11.6 | 10.6 |

**A 15-fold enrichment:** the model hesitates on exactly the cases where the radiologist
also hesitated. The errors are not random.

The initial hypothesis — *"we probably miss the small fractures"* — was **refuted by the
data**: box size is the same in both groups.

---

### 📐 Calibration

Raw sigmoid outputs are overconfident. Three methods were compared with 5-fold
**out-of-fold** cross-validation:

![Reliability diagram](runs/baseline_convnext_ed/figs/08_reliability.png)

| Method | OOF ECE | Brier | AUROC | Unique scores |
|---|---|---|---|---|
| Raw | 0.0494 | 0.0569 | 0.9755 | 284/868 |
| **Platt** ✅ | 0.0300 | 0.0527 | 0.9748 | **566/868** |
| Isotonic | **0.0172** | **0.0494** | 0.9701 | ⚠️ **49/868** |

Isotonic calibrates better **but** collapses 868 studies into 49 distinct scores — in a
ranked queue that means "equal priority". Since the product *is* the ranking, **Platt was
chosen: we give up a little calibration quality to preserve the ordering.**

---

## 🌍 External validation — and an honest failure

**FracAtlas** (Bangladesh, 3 hospitals, 4,083 images, CC-BY 4.0). Never used in training.
With the locked threshold and calibrator, and **no tuning at all**:

![External validation ROC](runs/baseline_convnext_ed/figs/13_external_roc.png)

| Cohort | n | Fracture | AUROC |
|---|---|---|---|
| `hand` (primary) | 1,538 | 28.6% | **0.579** `[0.546–0.612]` |
| All body regions | 4,083 | 17.6% | 0.572 |

**AUROC 0.969 → 0.579.** Barely above chance.

### Diagnosis: ranking or calibration?

This distinction was planned from the start. Even if the model were **recalibrated** on
FracAtlas, specificity at 95% sensitivity would be only **8.6%**. So the problem is not
calibration drift — **the ranking information is simply absent.**

### Pipeline bug or genuine finding?

What does the score correlate with? (Spearman, `hand` cohort)

```
FRACTURE LABEL      ρ = +0.123   ← strongest signal, yet weak
black padding ratio ρ = −0.042
scale factor        ρ = +0.007
image area          ρ = +0.046
```

Every format variable is near zero → **the preprocessing is not producing a spurious
signal.** This is a genuine generalization failure.

### Why? — the measured domain gap

![Domain gap](runs/baseline_convnext_ed/figs/16_domain_gap.png)

Top row Graz (training), bottom row FracAtlas. **They are not looking at the same thing.**

| | Graz | FracAtlas |
|---|---|---|
| Mean brightness | 102.3 | **42.6** |
| Sharpness (gradient) | 2.87 | **1.58** |
| Fraction upscaled | 1.3% | **66.1%** |
| Fracture box (median area) | 1.648% | **0.401%** |

> ⚠️ **Cohort mismatch — an important caveat:** in FracAtlas, `hand=1` means "an upper limb
> appears in the image"; it is **not a close-up of the wrist**. The bottom row contains
> elbows, a rib cage, and two separate exposures in a single file. The 0.58 figure therefore
> **does not measure robustness to a change of centre** — it measures framing, body region
> and centre all at once.
>
> FracAtlas also anonymised age, so a pediatric subset cannot be extracted.

![Subgroups](runs/baseline_convnext_ed/figs/14_external_subgroups.png)

---

## 📁 Data

### GRAZPEDWRI-DX — train / validation / test
[Figshare](https://doi.org/10.6084/m9.figshare.14825193) · 20,327 images · 10,699 studies ·
6,091 patients · Graz, Austria · CC-BY 4.0

- **Label verification:** the YOLO `fracture` boxes and the CSV `fracture_visible` field agree
  **100%** (6,777 negative / 13,550 positive, not a single mismatch)
- **Class index:** `fracture = 3` — not 0 (`boneanomaly, bonelesion, foreignbody, fracture, metal, …`)
- Device: 20,215 Siemens / 112 Agfa → effectively a single centre
- Age: 0.2–19, median 11.2

### FracAtlas — external validation, NEVER used in training
[Figshare](https://doi.org/10.6084/m9.figshare.22363012) · 4,083 images · 717 with fracture ·
Bangladesh · CC-BY 4.0

### The ED cohort

Across the full dataset the fracture rate is 66.7%, but that is not an emergency department
distribution: half the data are follow-up exposures and **95.9% of casted images contain a
fracture.**

```
initial_exam = 1  &  cast = 0  &  metal = 0   →   10,842 images, prevalence 42.0%
```

The ablation above showed that this cohort does not buy accuracy, but it does define the
domain of validity precisely.

---

## 🔬 Method and design decisions

| Decision | Rationale |
|---|---|
| **Patient-level split** (70/15/15) | 6,091 patients produce 10,699 studies; the same child appears both at first presentation and at follow-up. Leakage is proven by `assert` |
| **Triage unit = study**, score = max over projections | The clinician reads both projections. In 6.3% of studies the fracture is visible in only one |
| **Letterbox 384×640** | Aspect ratios range 0.34–0.93; a direct resize distorted 26% of the data. Geometry is stored and the coordinate transform is verified by a QC figure |
| **Percentile windowing** (0.5–99.5%) | Images are 16-bit and every one contains saturated white pixels. Each image's own distribution is used instead of a fixed range |
| **`text` masking + hflip** | 57.6% of fracture cases are left wrists → the embedded L/R letter would be a free signal. Two independent locks |
| **`diagnosis_uncertain` removed from training**, kept in val/test | Zeros the radiologist was unsure about may be missed subtle fractures; teaching the model "definitely normal" works against the 95% sensitivity goal |
| **No label smoothing** | Calibration is done explicitly; smoothing would artificially pull probabilities toward 0.5 |
| **No box shown below threshold** | Measured: hit rate there is 4.3% = chance. Not showing an explanation you cannot trust is the more honest option |

**Model:** ConvNeXt-Tiny (timm, ImageNet-pretrained, `in_chans=1`), 384×640, AdamW,
12 epochs, bf16 autocast.

![EDA — fracture locations](eda/06_konum.png)

Fracture box centres: two peaks in projection 1 (radius and ulna side by side), one central
peak in projection 2 (bones superimposed). **The labels are anatomically consistent.**

---

## 🖥️ Interface

```bash
streamlit run 11_app.py
```

Upload radiographs → a queue ordered by priority score → per case the empirical rate, the
region-of-interest box and the heatmap → one-click PDF report.

**PDF report:** cover page, summary table with score bars, one page per case, and a
methodology appendix (band table, validation, limitations). Fully **deterministic** — the
same input always produces the same report.

**Optional AI explanation (Ollama, local):** the user can ask what the scores mean. The
model **never sees the radiograph**; it reads only the measured numbers. Diagnostic
language, anatomical description and treatment advice are forbidden at the prompt level.
It is never included in the PDF.

**Example run** (12-study test queue produced by `12_demo_queue.py`):

```
#   Score   Truth      File
1   0.998   FRACTURE ✅  5909_...073
2   0.998   FRACTURE ✅  3600_...006
3   0.996   FRACTURE ✅  5909_...037
4   0.995   FRACTURE ✅  4206_...276
5   0.986   FRACTURE ✅  0349_...897
6   0.241   FRACTURE ✅  3414_...650
7   0.171   clean    ⚠️  4268_...900   (diagnosis_uncertain = 1)
8   0.152   FRACTURE ✅  4206_...248
9-23 ≤0.122  clean (15 images)
```

All 7 fractures appear within the top 8. **At study level the top 5 positions are exactly
the 5 fracture-positive studies.** The single false alarm is a case the radiologist was
also unsure about.

The two projections of the same wrist were scored independently: `0349_1` → L1 (no fracture)
**0.116**, L2 (fracture) **0.986**. The model decides from the *image*, not from the
patient's general appearance.

---

## ⚙️ Setup

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> RTX 50-series cards (Blackwell, `sm_120`) require the **cu128** build; otherwise you get
> `no kernel image for sm_120`.

**Data layout:**

```
BonesCrackDetect/
├── archive/                 GRAZPEDWRI-DX (15.2 GB)
├── fracatlas/               FracAtlas (323 MB)
└── CrackedBoneProject/      ← scripts live here
```

**Execution order:**

```bash
python 00_explore.py           # explore data, verify class indices
python 01_index.py             # master index + label cross-check
python 02_split.py             # patient-level split + ED cohort
python 03_eda.py               # visual inspection, shortcut hunt
python 04_preprocess.py        # 16-bit → letterbox cache (~1 min)
python 05_train_baseline.py    # ConvNeXt-Tiny training (~10 min, RTX 5070 Ti)
python 06_calibrate.py         # Platt calibration + 95% sensitivity threshold
python 07_triage_sim.py        # sealed test + queue simulation
python 08_external_fracatlas.py
python 09_external_eval.py     # external validation
python 10_domain_gap.py        # domain gap diagnosis
python 13_ablation.py          # cast shortcut ablation (~13 min)
python 14_localization.py      # heatmap localization accuracy (~2 min)
python 15_band_stats.py        # empirical band rates
python 12_demo_queue.py        # build a fair demo queue
streamlit run 11_app.py        # interface
```

> Model weights (`best.pt`, ~112 MB) exceed GitHub's file size limit and are not in the
> repository. `05_train_baseline.py` reproduces them in about 10 minutes.

---

## 📂 Structure

```
CrackedBoneProject/
├── 00_explore.py … 10_domain_gap.py    sequential pipeline
├── 13_ablation.py, 14_localization.py, 15_band_stats.py
├── 12_demo_queue.py                    fair test-queue builder
├── calib.py                            calibrator classes (shared module)
├── 11_app.py                           Streamlit interface + PDF report
├── requirements.txt, LICENSE (MIT)
├── eda/                                exploration figures 01–07
└── runs/
    ├── ablation_results.json
    └── baseline_convnext_ed/
        ├── log.csv, config.json
        ├── calibration.json            calibrator parameters + threshold
        ├── band_stats.json             empirical band rates
        ├── localization.json           heatmap localization accuracy
        ├── triage_results.json
        ├── external_results.json
        └── figs/                       result figures 08–20
```

---

## ⚠️ Known limitations

- **Scope:** pediatric wrist radiographs, ages 0–19, only. **Not valid** for adults, hips,
  shoulders or legs
- **Single centre:** Graz, Austria, predominantly Siemens equipment. External validation failed (above)
- **Casted and implanted follow-up exposures are outside the domain of validity.** Measured:
  both models assign them high scores. They must be filtered before the queue
- **Open growth plates** resemble fractures; behaviour on adult anatomy is unknown
- **bf16 quantization:** logits are computed in bfloat16, giving 275 distinct scores across
  869 studies; the largest tie group is 16 studies (at the top of the queue, so the impact is limited)
- **The heatmap** is a coarse 12×20 Grad-CAM; it does not mark the fracture's location, it
  shows where the model looked. Accuracy was measured (76.3% in the high band) but is at
  chance level in the low band
- **Simulation assumptions:** constant reading time, uninterrupted queue, FIFO = random order.
  The model does not see clinical context (mechanism, examination findings); a real clinician does

---

## 🚫 Ethics

- This system **does not diagnose** and does not replace a clinician
- The output is called a **"priority score"**, never "fracture present"
- A low priority score does not mean there is no fracture — measured: **4.0%** of the lowest
  band did contain one
- Missed cases are not hidden; they are analysed and reported
- The dataset's limitations are stated explicitly in every report and in the interface
- The AI explanation cannot access the radiograph and cannot use diagnostic language

---

## 📚 Citation

**GRAZPEDWRI-DX** — Nagy, E. et al. *A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX)
for machine learning.* Scientific Data 9, 222 (2022). CC-BY 4.0.

**FracAtlas** — Abedeen, I. et al. *FracAtlas: A Dataset for Fracture Classification,
Localization and Segmentation of Musculoskeletal Radiographs.* Scientific Data 10, 521
(2023). CC-BY 4.0.

---

## 📄 License

The code is released under the **MIT** license — see [LICENSE](LICENSE).

Radiographs shown in the figures come from the two datasets above; both are licensed
**CC-BY 4.0** and were published in anonymised form. The datasets themselves are **not**
included in this repository; download them from the Figshare links.

> ⚠️ This software is a research / portfolio project. It is **not a medical device**, has not
> been approved for clinical use, and does not replace clinical judgement.
