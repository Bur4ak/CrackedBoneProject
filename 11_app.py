"""
11_app.py — ARAYUZ: rontgen yukle -> oncelik skoru -> kutu + isi haritasi -> PDF
---------------------------------------------------------------------------------
Calistirma:
    pip install streamlit reportlab
    streamlit run 11_app.py

v1 -> v2 DUZELTMELERI:
  1) 16-BIT HATASI (kritik): v1 convert("L") kullaniyordu; PIL 16-bit PNG'yi
     255'te kesiyor -> goruntu tamamen BEYAZ oluyordu, model hicbir sey
     gormuyordu (tum skorlar 0.94 civari ciktI). Artik ham dizi okunup
     04_preprocess.py'deki ile AYNI yuzdelik pencereleme uygulaniyor.
  2) TURKCE KARAKTER: reportlab varsayilan fontu s/g/i harflerini icermiyor.
     DejaVu Sans (matplotlib ile gelir) kaydediliyor.
  3) ILGI BOLGESI KUTUSU: isi haritasindan en yuksek aktivasyonlu bolgeler
     dikdortgen olarak cizilir. DIKKAT: bu bir "kirik tespiti" kutusu DEGIL,
     modelin en cok baktigi alandir. Etiketleme buna gore yapilmistir.
"""
from pathlib import Path
import io
import json
from datetime import datetime

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageDraw
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.font_manager as fm
from scipy import ndimage

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image as RLImage, PageBreak)

from calib import METHODS

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "baseline_convnext_ed"
TW, TH = 384, 640
P_LO, P_HI = 0.5, 99.5
MEAN, STD = 0.5, 0.25

st.set_page_config(page_title="Röntgen Triyaj Asistanı", layout="wide")


# ============================================================ font
def register_font():
    """Turkce karakterler icin TTF. Basarisiz olursa Helvetica'ya duser."""
    try:
        reg = fm.findfont(fm.FontProperties(family="DejaVu Sans"))
        bold = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))
        pdfmetrics.registerFont(TTFont("Doc", reg))
        pdfmetrics.registerFont(TTFont("Doc-Bold", bold))
        pdfmetrics.registerFontFamily("Doc", normal="Doc", bold="Doc-Bold",
                                      italic="Doc", boldItalic="Doc-Bold")
        return "Doc", "Doc-Bold"
    except Exception:
        return "Helvetica", "Helvetica-Bold"


FONT, FONT_B = register_font()


# ============================================================ model
@st.cache_resource
def load_all():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(RUN / "best.pt", map_location=dev, weights_only=False)
    m = timm.create_model(ck["config"]["model"], pretrained=False,
                          num_classes=1, in_chans=1).to(dev).eval()
    m.load_state_dict(ck["model"])
    cj = json.loads((RUN / "calibration.json").read_text())
    cal = METHODS[cj["method"]].from_params(cj["calibrator_params"])
    return m, cal, cj["threshold_95"], dev


def to_gray_array(pil):
    """16-bit / RGB / palet -> float32 gri dizi. convert('L') KULLANMA:
    16-bit'i 255'te keser, goruntuyu bembeyaz yapar."""
    m = pil.mode
    if m in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        return np.asarray(pil).astype(np.float32)
    if m in ("RGB", "RGBA", "P", "LA", "PA"):
        return np.asarray(pil.convert("RGB")).astype(np.float32).mean(2)
    return np.asarray(pil.convert("L")).astype(np.float32)


def preprocess(pil):
    """Egitimdekiyle ayni: yuzdelik pencereleme + letterbox 384x640."""
    a = to_gray_array(pil)
    if a.ndim == 3:
        a = a.mean(2)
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
    canvas[py:py + nh, px:px + nw] = np.asarray(small)
    return canvas


def score_and_cam(model, dev, canvas):
    """Olasilik + Grad-CAM. fp32 (tek goruntu, hiz onemsiz)."""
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
    return float(torch.sigmoid(logit.detach()).cpu()), cam


def cam_boxes(cam, rel_thr=0.55, max_boxes=3, min_frac=0.004):
    """Isi haritasindan ILGI BOLGESI kutulari. Kirik tespiti degil:
    modelin en cok baktigi alanlarin sinirlayici dikdortgeni."""
    lab, n = ndimage.label(cam >= rel_thr)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) < min_frac * cam.size:
            continue
        out.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()),
                    float(cam[lab == i].max())))
    out.sort(key=lambda b: -b[4])
    return out[:max_boxes]


def draw_boxes(canvas, boxes):
    im = Image.fromarray(np.stack([canvas] * 3, -1))
    d = ImageDraw.Draw(im)
    for j, (x0, y0, x1, y1, pk) in enumerate(boxes):
        col = (220, 40, 40) if j == 0 else (240, 160, 40)
        for k in range(3):
            d.rectangle([x0 - k, y0 - k, x1 + k, y1 + k], outline=col)
    return np.asarray(im)


def overlay(canvas, cam, alpha=0.45):
    base = np.stack([canvas] * 3, -1).astype(np.float32) / 255.0
    heat = cm.jet(cam)[..., :3]
    mask = (cam ** 1.5)[..., None]
    return (np.clip(base * (1 - alpha * mask) + heat * (alpha * mask), 0, 1)
            * 255).astype(np.uint8)


def band(p, thr):
    if p >= max(thr, 0.5):
        return "YÜKSEK", colors.HexColor("#c0392b")
    if p >= thr:
        return "ORTA", colors.HexColor("#d68910")
    return "DÜŞÜK", colors.HexColor("#1e8449")


# ============================================================ PDF
DISCLAIMER = (
    "<b>Bu bir teşhis değildir.</b> Bu sistem kırık tanısı koymaz; acil serviste "
    "bekleyen röntgen kuyruğunu inceleme sırası önerisi üretmek için sıralar. "
    "Kutu ve ısı haritası modelin en çok baktığı bölgeyi gösterir; kırığın yerini "
    "işaretlemez. Nihai değerlendirme ve karar her zaman hekime aittir. Düşük "
    "öncelik skoru kırık olmadığı anlamına gelmez."
)

LIMITS = (
    "<b>Modelin kapsamı ve bilinen sınırları:</b> Model yalnızca 0–19 yaş "
    "<b>çocuk el bileği</b> röntgenleri üzerinde (GRAZPEDWRI-DX, tek merkez, "
    "Graz/Avusturya, ağırlıklı olarak Siemens cihazı) eğitilmiştir. Kendi "
    "merkezindeki mühürlü test setinde tetkik seviyesinde AUROC 0,969; seçilen "
    "çalışma noktasında duyarlılık %94,0 ve özgüllük %88,2 ölçülmüştür. Farklı "
    "bir ülke/hastane/cihazdan gelen bağımsız bir veri setinde (FracAtlas, "
    "Bangladeş) aynı ayarlarla ölçülen başarım <b>AUROC 0,58</b>'e düşmüştür; "
    "ancak o veri setindeki görüntüler bilek yakın çekimi değil, geniş kadrajlı "
    "üst ekstremite görüntüleridir. <b>Bu nedenle modelin başka bir merkezde, "
    "yetişkin hastalarda veya bilek dışı bölgelerde (kalça, omuz, bacak) nasıl "
    "davranacağı bilinmemektedir ve bu koşullarda kullanılmamalıdır.</b>"
)


def build_pdf(cases, thr):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="Röntgen Triyaj Raporu",
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm)
    ss = getSampleStyleSheet()
    for s in ss.byName.values():
        try:
            s.fontName = FONT_B if "Bold" in str(s.fontName) or \
                s.name in ("Title", "Heading1", "Heading2") else FONT
        except Exception:
            pass
    small = ParagraphStyle("small", parent=ss["Normal"], fontName=FONT,
                           fontSize=8.5, leading=11.5)
    warn = ParagraphStyle("warn", parent=small,
                          textColor=colors.HexColor("#7b241c"),
                          backColor=colors.HexColor("#fdf2f0"),
                          borderPadding=6, spaceAfter=8)
    story = []

    story.append(Paragraph("Röntgen Triyaj Raporu — Öncelik Sıralaması", ss["Title"]))
    story.append(Paragraph(
        f"Oluşturma: {datetime.now():%d.%m.%Y %H:%M} &nbsp;|&nbsp; "
        f"Tetkik sayısı: {len(cases)} &nbsp;|&nbsp; Eşik: {thr:.3f}", small))
    story.append(Spacer(1, 8))
    story.append(Paragraph(DISCLAIMER, warn))

    rows = [["#", "Dosya", "Öncelik skoru", "Bant"]]
    for i, c in enumerate(cases, 1):
        rows.append([str(i), c["name"][:44], f"{c['p']:.3f}", band(c["p"], thr)[0]])
    t = Table(rows, colWidths=[12 * mm, 92 * mm, 34 * mm, 24 * mm])
    stl = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaeded")),
           ("FONTNAME", (0, 0), (-1, -1), FONT),
           ("FONTNAME", (0, 0), (-1, 0), FONT_B),
           ("FONTSIZE", (0, 0), (-1, -1), 8.5),
           ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bfc9ca")),
           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
           ("TOPPADDING", (0, 0), (-1, -1), 4),
           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    for i, c in enumerate(cases, 1):
        stl.append(("TEXTCOLOR", (3, i), (3, i), band(c["p"], thr)[1]))
    t.setStyle(TableStyle(stl))
    story.append(t)
    story.append(Spacer(1, 10))
    story.append(Paragraph(LIMITS, small))

    for i, c in enumerate(cases, 1):
        story.append(PageBreak())
        lbl, col = band(c["p"], thr)
        story.append(Paragraph(f"{i}. {c['name']}", ss["Heading2"]))
        story.append(Paragraph(
            f'<font color="{col.hexval()}"><b>Öncelik skoru: {c["p"]:.3f} '
            f'({lbl})</b></font>', ss["Normal"]))
        story.append(Spacer(1, 6))

        ib, hb = io.BytesIO(), io.BytesIO()
        Image.fromarray(c["boxed"]).save(ib, "PNG")
        Image.fromarray(c["over"]).save(hb, "PNG")
        ib.seek(0); hb.seek(0)
        pair = Table([[RLImage(ib, width=72 * mm, height=120 * mm),
                       RLImage(hb, width=72 * mm, height=120 * mm)],
                      [Paragraph("İlgi bölgesi (modelin en çok baktığı alan)", small),
                       Paragraph("Isı haritası", small)]])
        pair.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                  ("TOPPADDING", (0, 1), (-1, 1), 3)]))
        story.append(pair)
        story.append(Spacer(1, 6))
        story.append(Paragraph(DISCLAIMER, warn))

    doc.build(story)
    buf.seek(0)
    return buf


# ============================================================ UI
st.title("🦴 Röntgen Triyaj Asistanı")
st.caption("Kuyruktaki röntgenleri öncelik skoruna göre sıralar. "
           "Teşhis koymaz — nihai karar hekimindir.")

try:
    model, cal, THR, dev = load_all()
except Exception as e:
    st.error(f"Model yüklenemedi: {e}\n\nruns/baseline_convnext_ed/best.pt var mı?")
    st.stop()

with st.sidebar:
    st.subheader("Model")
    st.write(f"Cihaz: `{dev}`  ·  Eşik: `{THR:.4f}`  ·  PDF fontu: `{FONT}`")
    st.info("**Kapsam:** 0–19 yaş çocuk el bileği. "
            "Yetişkin, kalça, omuz veya bacak röntgenlerinde geçerli değildir.")
    st.warning("İç test: AUROC 0,969 · duyarlılık %94 · özgüllük %88.\n\n"
               "Dış veri setinde (farklı ülke/cihaz) AUROC 0,58'e düşmüştür.")

files = st.file_uploader("Röntgen(leri) yükle — tek dosya da olur",
                         type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                         accept_multiple_files=True)

if files:
    cases = []
    bar = st.progress(0.0, "İşleniyor...")
    for i, f in enumerate(files):
        try:
            canvas = preprocess(Image.open(f))
            raw, cam = score_and_cam(model, dev, canvas)
            p = float(np.clip(cal.predict(np.array([raw]))[0], 0, 1))
            bx = cam_boxes(cam)
            cases.append(dict(name=f.name, canvas=canvas, p=p, boxes=bx,
                              boxed=draw_boxes(canvas, bx),
                              over=overlay(canvas, cam)))
        except Exception as e:
            st.warning(f"{f.name}: okunamadı ({e})")
        bar.progress((i + 1) / len(files), f"{i+1}/{len(files)}")
    bar.empty()

    if cases:
        cases.sort(key=lambda c: -c["p"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Tetkik", len(cases))
        c2.metric("Eşik üstü", sum(1 for c in cases if c["p"] >= THR))
        c3.metric("En yüksek skor", f"{cases[0]['p']:.3f}")

        st.download_button("📄 PDF raporu indir", build_pdf(cases, THR),
                           file_name=f"triyaj_raporu_{datetime.now():%Y%m%d_%H%M}.pdf",
                           mime="application/pdf", type="primary")

        st.subheader("Öncelik kuyruğu")
        for i, c in enumerate(cases, 1):
            lbl, _ = band(c["p"], THR)
            icon = {"YÜKSEK": "🔴", "ORTA": "🟠", "DÜŞÜK": "🟢"}[lbl]
            with st.expander(f"{icon} **{i}. {c['name']}** — öncelik skoru "
                             f"{c['p']:.3f} ({lbl})", expanded=(i == 1)):
                a, b = st.columns(2)
                a.image(c["boxed"], caption="İlgi bölgesi (modelin en çok baktığı alan)",
                        use_container_width=True)
                b.image(c["over"], caption="Isı haritası", use_container_width=True)
                st.caption("⚠️ Bu bir teşhis değildir. Kutu kırığın yerini işaretlemez, "
                           "modelin baktığı bölgeyi gösterir. Düşük skor kırık olmadığı "
                           "anlamına gelmez. Nihai karar hekimindir.")
else:
    st.info("Başlamak için bir veya daha fazla röntgen yükleyin.")