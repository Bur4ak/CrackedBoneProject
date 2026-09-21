"""
11_app.py — RÖNTGEN TRİYAJ ASİSTANI (arayüz v5)
=================================================
    pip install streamlit reportlab
    python 15_band_stats.py        # bir kez
    streamlit run 11_app.py

v4 -> v5:
  1) LLM ISTEMI YENIDEN YAZILDI. v4'te cevap yavan cikiyordu ("%40 oraninda
     kirik bildirilmistir" deyip birakiyordu). Artik model:
       - sayilari GUNLUK DILE cevirmek zorunda ("111 goruntuden 45'inde")
       - genel prevalansla KIYASLAMAK zorunda
       - pratik sonucu soylemek zorunda
       - ornek uslup verildi (few-shot)
     Hala tani ifadesi, anatomi tarifi ve tedavi tavsiyesi YASAK — model
     rontgeni gormuyor, gormedigi sey hakkinda klinik cumle kurmak uydurmadir.
  2) Arayuz elden gecirildi: sira rozeti, kart ici skor cubugu + esik
     isareti, bant efsanesi, daha temiz tipografi ve bosluklar.
"""
from pathlib import Path
import io, json
from datetime import datetime

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageDraw
import timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.font_manager as fm
from scipy import ndimage
import requests

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image as RLImage, PageBreak)

from calib import METHODS

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "baseline_convnext_ed"
TW, TH = 384, 640
P_LO, P_HI = 0.5, 99.5
MEAN, STD = 0.5, 0.25
STRONG = 0.90
OLLAMA = "http://localhost:11434"
C_HI, C_MID, C_LO = "#c0392b", "#d68910", "#1e8449"
C_DARK, C_GREY = "#16404d", "#6b7c85"

st.set_page_config(page_title="Röntgen Triyaj Asistanı", page_icon="🦴",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family:'Inter',sans-serif; }
#MainMenu, footer, header { visibility:hidden; }
.block-container { padding-top:1.2rem; max-width:1140px; }

/* ---------- yan panel ac/kapa ----------
   Streamlit'in "paneli ac" butonu header icinde; header gizlenince o da
   kayboluyor ve kapanan panel bir daha acilamiyordu. Butonu tek basina
   gorunur yap, sol uste sabitle ve "Panel" etiketiyle belirginlestir. */
header [data-testid="stExpandSidebarButton"] {
  visibility:visible; position:fixed; top:.7rem; left:.7rem; z-index:1000;
  width:auto; height:2.2rem; padding:0 .85rem 0 .55rem; border-radius:999px;
  background:#16404d; color:#eef6f8; border:1px solid rgba(255,255,255,.18);
  box-shadow:0 4px 14px rgba(11,26,32,.35); display:flex; align-items:center;
  gap:.25rem; }
header [data-testid="stExpandSidebarButton"]:hover { background:#22697c; }
header [data-testid="stExpandSidebarButton"] span { color:#eef6f8 !important; }
header [data-testid="stExpandSidebarButton"]::after {
  content:"Panel"; font-size:.78rem; font-weight:600; letter-spacing:.02em; }

/* ---------- hero ---------- */
.hero { background:linear-gradient(135deg,#0b1a20 0%,#16404d 48%,#22697c 100%);
  border-radius:22px; padding:2.6rem 2.4rem; margin-bottom:1.4rem; color:#eef6f8;
  box-shadow:0 14px 38px rgba(11,26,32,.3); position:relative; overflow:hidden; }
.hero:after { content:""; position:absolute; right:-70px; top:-70px; width:260px;
  height:260px; border-radius:50%; background:rgba(255,255,255,.045); }
.hero h1 { font-size:2.5rem; font-weight:800; margin:0 0 .55rem 0; letter-spacing:-.025em; }
.hero p { font-size:1rem; opacity:.87; margin:0; max-width:60ch; line-height:1.62; }
.hero .tag { display:inline-block; background:rgba(255,255,255,.13);
  border:1px solid rgba(255,255,255,.24); border-radius:999px; padding:.3rem .9rem;
  font-size:.71rem; font-weight:600; letter-spacing:.07em; text-transform:uppercase;
  margin-bottom:1.05rem; }
.statrow { display:flex; gap:.8rem; margin-top:1.7rem; flex-wrap:wrap; }
.stat { flex:1; min-width:126px; background:rgba(255,255,255,.08);
  border:1px solid rgba(255,255,255,.15); border-radius:14px; padding:.85rem 1rem; }
.stat .v { font-size:1.5rem; font-weight:700; letter-spacing:-.02em; }
.stat .l { font-size:.68rem; opacity:.72; text-transform:uppercase;
  letter-spacing:.07em; margin-top:.25rem; }

/* ---------- kuyruk kartı ---------- */
.card { display:flex; align-items:center; gap:1rem; background:#fff;
  border:1px solid #e6ebee; border-left-width:5px; border-radius:14px;
  padding:.95rem 1.2rem; margin-bottom:.5rem;
  box-shadow:0 1px 4px rgba(15,32,39,.055); }
.card.hi{border-left-color:#c0392b}.card.mid{border-left-color:#d68910}
.card.lo{border-left-color:#1e8449}
.rank { flex:0 0 34px; height:34px; border-radius:10px; display:flex;
  align-items:center; justify-content:center; font-weight:700; font-size:.92rem;
  background:#f1f5f7; color:#5b6b73; }
.card.hi .rank{background:#fdeceb;color:#c0392b}
.card.mid .rank{background:#fdf3e3;color:#a9700c}
.card.lo .rank{background:#eaf6ef;color:#1e8449}
.info { flex:1; min-width:0; }
.info .n { font-weight:600; font-size:.93rem; color:#182831;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.info .m { font-size:.75rem; color:#7b8b93; margin:.12rem 0 .42rem 0; }
.track { position:relative; height:6px; border-radius:99px; background:#eef2f4; }
.fill { position:absolute; left:0; top:0; height:6px; border-radius:99px; }
.thr { position:absolute; top:-3px; width:2px; height:12px; background:#33454e;
  border-radius:2px; }
.score { flex:0 0 74px; text-align:right; font-size:1.36rem; font-weight:800;
  letter-spacing:-.02em; }

.legend { display:flex; gap:1.1rem; font-size:.74rem; color:#7b8b93;
  margin:-.2rem 0 .8rem .2rem; flex-wrap:wrap; }
.legend b { font-weight:600; }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%;
  margin-right:.35rem; vertical-align:-1px; }

.rate { background:#f3f8fa; border:1px solid #dbe7ec; border-radius:11px;
  padding:.8rem 1.05rem; font-size:.87rem; color:#20404b; line-height:1.6; margin:.4rem 0 .9rem 0; }
.notice { background:#fdf4f3; border-left:4px solid #c0392b; border-radius:10px;
  padding:.8rem 1.05rem; font-size:.82rem; color:#6e2a22; line-height:1.55; margin:.9rem 0; }
.scope { background:#f2f7f9; border-left:4px solid #1d5c6b; border-radius:10px;
  padding:.8rem 1.05rem; font-size:.8rem; color:#23414c; line-height:1.55; }
.ai { background:#f7f5fc; border-left:4px solid #6c5ce7; border-radius:10px;
  padding:.9rem 1.15rem; font-size:.88rem; color:#2c2742; line-height:1.65; }
.aitag { font-size:.66rem; text-transform:uppercase; letter-spacing:.08em;
  color:#6c5ce7; font-weight:700; margin-bottom:.4rem; }
.sec { font-size:1.24rem; font-weight:700; color:#16404d; margin:2rem 0 .7rem 0;
  letter-spacing:-.01em; }
.sub { font-size:.82rem; color:#7b8b93; margin:-.5rem 0 .9rem 0; }
</style>""", unsafe_allow_html=True)


# ============================================================ yükleme
def register_font():
    try:
        r = fm.findfont(fm.FontProperties(family="DejaVu Sans"))
        b = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))
        pdfmetrics.registerFont(TTFont("Doc", r))
        pdfmetrics.registerFont(TTFont("Doc-Bold", b))
        pdfmetrics.registerFontFamily("Doc", normal="Doc", bold="Doc-Bold",
                                      italic="Doc", boldItalic="Doc-Bold")
        return "Doc", "Doc-Bold"
    except Exception:
        return "Helvetica", "Helvetica-Bold"


FONT, FONT_B = register_font()


def jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_resource
def load_all():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(RUN / "best.pt", map_location=dev, weights_only=False)
    m = timm.create_model(ck["config"]["model"], pretrained=False,
                          num_classes=1, in_chans=1).to(dev).eval()
    m.load_state_dict(ck["model"])
    cj = jload(RUN / "calibration.json")
    cal = METHODS[cj["method"]].from_params(cj["calibrator_params"])
    f = dict(calibration=cj, bands=jload(RUN / "band_stats.json"),
             localization=jload(RUN / "localization.json"),
             triage=jload(RUN / "triage_results.json"),
             external=jload(RUN / "external_results.json"),
             ablation=jload(HERE / "runs" / "ablation_results.json"))
    return m, cal, float(cj["threshold_95"]), dev, f


# ============================================================ görüntü
def to_gray(pil):
    m = pil.mode
    if m in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        return np.asarray(pil).astype(np.float32)
    if m in ("RGB", "RGBA", "P", "LA", "PA"):
        return np.asarray(pil.convert("RGB")).astype(np.float32).mean(2)
    return np.asarray(pil.convert("L")).astype(np.float32)


def preprocess(pil):
    a = to_gray(pil)
    if a.ndim == 3:
        a = a.mean(2)
    lo, hi = np.percentile(a, [P_LO, P_HI])
    if hi <= lo:
        hi = lo + 1.0
    a = np.clip((a - lo) / (hi - lo), 0, 1) * 255.0
    H0, W0 = a.shape
    s = min(TW / W0, TH / H0)
    nw, nh = max(1, round(W0 * s)), max(1, round(H0 * s))
    sm = Image.fromarray(a.astype(np.uint8), "L").resize((nw, nh), Image.LANCZOS)
    c = np.zeros((TH, TW), np.uint8)
    px, py = (TW - nw) // 2, (TH - nh) // 2
    c[py:py + nh, px:px + nw] = np.asarray(sm)
    return c


def score_cam(model, dev, canvas):
    x = torch.from_numpy(canvas.astype(np.float32) / 255.0)[None, None]
    x = ((x - MEAN) / STD).to(dev)
    f = model.forward_features(x)
    f.retain_grad()
    lg = model.forward_head(f).squeeze()
    model.zero_grad(set_to_none=True)
    lg.backward()
    w = f.grad.mean(dim=(2, 3), keepdim=True)
    cam = (w * f).sum(1, keepdim=True).relu()
    cam = F.interpolate(cam, (TH, TW), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min()) if cam.max() > cam.min() \
        else np.zeros_like(cam)
    return float(torch.sigmoid(lg.detach()).cpu()), cam


def cam_boxes(cam, rel=.55, k=3, minf=.004):
    lab, n = ndimage.label(cam >= rel)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) < minf * cam.size:
            continue
        out.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()),
                    float(cam[lab == i].max())))
    out.sort(key=lambda b: -b[4])
    return out[:k]


def draw_boxes(canvas, boxes):
    im = Image.fromarray(np.stack([canvas] * 3, -1))
    d = ImageDraw.Draw(im)
    for j, (x0, y0, x1, y1, _) in enumerate(boxes):
        col = (220, 40, 40) if j == 0 else (240, 165, 45)
        for k in range(3):
            d.rectangle([x0 - k, y0 - k, x1 + k, y1 + k], outline=col)
    return np.asarray(im)


def overlay(canvas, cam, a=.45):
    base = np.stack([canvas] * 3, -1).astype(np.float32) / 255.0
    heat = cm.jet(cam)[..., :3]
    m = (cam ** 1.5)[..., None]
    return (np.clip(base * (1 - a * m) + heat * (a * m), 0, 1) * 255).astype(np.uint8)


def peak_pos(cam):
    y, x = np.unravel_index(cam.argmax(), cam.shape)
    v = ["üst", "orta", "alt"][min(2, int(3 * y / TH))]
    h = ["solda", "ortada", "sağda"][min(2, int(3 * x / TW))]
    return f"görüntünün {v} üçte birinde, {h}"


def band(p, thr):
    if p >= max(thr, .5):
        return "YÜKSEK", "hi", C_HI, "🔴"
    if p >= thr:
        return "ORTA", "mid", C_MID, "🟠"
    return "DÜŞÜK", "lo", C_LO, "🟢"


def focus(p, thr):
    if p >= STRONG:
        return "strong", "Güçlü odak"
    if p >= thr:
        return "weak", "Zayıf odak"
    return "none", "Belirgin odak yok"


def band_row(p, F_):
    for b in F_.get("bands", {}).get("bands", []):
        if b["lo"] <= p < b["hi"]:
            return b
    return None


def rate_sentence(p, F_):
    b = band_row(p, F_)
    if not b:
        return None
    n, k = b["n"], b["n_fx"]
    return (f"Doğrulama setinde bu banda ({b['label']}) düşen <b>{n}</b> görüntünün "
            f"<b>{k}</b>'inde radyolog kırık bildirmiş, <b>{n-k}</b>'inde "
            f"bildirmemiştir — <b>%{100*b['rate']:.1f}</b> "
            f"(%95 güven aralığı %{100*b['ci'][0]:.1f}–%{100*b['ci'][1]:.1f}).")


# ============================================================ PDF
DISC = ("<b>Bu bir teşhis değildir.</b> Sistem kırık tanısı koymaz; acil serviste "
        "bekleyen röntgen kuyruğunu inceleme sırası önerisi üretmek için sıralar. "
        "Nihai değerlendirme ve karar her zaman hekime aittir. Düşük öncelik skoru "
        "kırık olmadığı anlamına gelmez.")


def _page(cv, doc):
    cv.saveState()
    cv.setFont(FONT, 7.2)
    cv.setFillColor(colors.HexColor("#95a5a6"))
    cv.drawString(18 * mm, 10 * mm,
                  "Röntgen Triyaj Asistanı · karar destek aracı, teşhis değildir")
    cv.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Sayfa {doc.page}")
    cv.setStrokeColor(colors.HexColor("#dfe6e9"))
    cv.setLineWidth(.4)
    cv.line(18 * mm, 13.5 * mm, A4[0] - 18 * mm, 13.5 * mm)
    cv.restoreState()


def bar(p, thr, col, w=64 * mm, h=5.5 * mm):
    d = Drawing(w, h + 3)
    d.add(Rect(0, 2, w, h, fillColor=colors.HexColor("#edf1f2"), strokeColor=None))
    d.add(Rect(0, 2, max(w * p, .8), h, fillColor=colors.HexColor(col), strokeColor=None))
    d.add(Rect(w * thr, 0, .8, h + 4, fillColor=colors.HexColor("#2d3436"), strokeColor=None))
    return d


def build_pdf(cases, thr, F_, label=""):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="Röntgen Triyaj Raporu",
                            author="Röntgen Triyaj Asistanı",
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=17 * mm, bottomMargin=18 * mm)
    ss = getSampleStyleSheet()

    def P(n, **k):
        k.setdefault("fontName", FONT)
        return ParagraphStyle(n, parent=ss["Normal"], **k)

    body = P("b", fontSize=9, leading=13)
    small = P("s", fontSize=8.2, leading=11)
    tiny = P("t", fontSize=7.4, leading=10, textColor=colors.HexColor("#7f8c8d"))
    h1 = P("h1", fontName=FONT_B, fontSize=21, leading=25, textColor=colors.HexColor(C_DARK))
    h2 = P("h2", fontName=FONT_B, fontSize=13, leading=17,
           textColor=colors.HexColor(C_DARK), spaceBefore=4, spaceAfter=6)
    warn = P("w", fontSize=8.2, leading=11.5, textColor=colors.HexColor("#7b241c"),
             backColor=colors.HexColor("#fdf2f0"), borderPadding=7, spaceAfter=6)

    T = F_.get("triage", {}).get("test", {})
    L = F_.get("localization", {})
    E = (F_.get("external", {}).get("cohorts") or [{}])[0]
    hi = sum(1 for c in cases if c["p"] >= thr)
    S = []

    S.append(Spacer(1, 14 * mm))
    S.append(Paragraph("RÖNTGEN TRİYAJ RAPORU", h1))
    S.append(Paragraph("Öncelik sıralaması — karar destek çıktısı", body))
    S.append(Spacer(1, 6 * mm))
    meta_rows = [["Oluşturma", f"{datetime.now():%d.%m.%Y %H:%M}"]]
    if label:
        meta_rows.append(["Etiket", label])
    meta_rows += [["Tetkik sayısı", str(len(cases))],
                  ["Eşik üstü", f"{hi} ({100*hi/max(len(cases),1):.0f}%)"],
                  ["Karar eşiği", f"{thr:.4f}"],
                  ["Model", "ConvNeXt-Tiny · GRAZPEDWRI-DX"]]
    meta = Table(meta_rows, colWidths=[38 * mm, 62 * mm])
    meta.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), FONT_B), ("FONTNAME", (1, 0), (1, -1), FONT),
        ("FONTSIZE", (0, 0), (-1, -1), 8.6),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor(C_GREY)),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -2), .3, colors.HexColor("#e8edee"))]))
    S.append(meta)
    S.append(Spacer(1, 8 * mm))
    S.append(Paragraph(DISC, warn))
    S.append(Spacer(1, 4 * mm))
    if T:
        S.append(Paragraph(
            f"<b>Doğrulanmış başarım:</b> mühürlü iç test setinde tetkik seviyesinde "
            f"AUROC {T['auroc']:.3f}; validasyonda kilitlenen eşikte duyarlılık "
            f"%{100*T['sens']:.1f}, özgüllük %{100*T['spec']:.1f}. "
            + (f"Isı haritasının tepe noktası, 0,90 üstü skorlarda "
               f"%{100*L['pointing_hit']:.0f} oranında gerçek kırık bölgesine düşer "
               f"(şans tabanı %{100*L['chance_baseline']:.1f}). " if L else "")
            + (f"Bağımsız dış veri setinde (FracAtlas, Bangladeş) AUROC "
               f"{E.get('auroc',0):.2f}." if E else ""), small))
    S.append(PageBreak())

    S.append(Paragraph("Öncelik kuyruğu", h2))
    rows = [["#", "Dosya", "Skor", "", "Bant", "Odak"]]
    for i, c in enumerate(cases, 1):
        lbl, _, col, _ = band(c["p"], thr)
        rows.append([str(i), c["name"][:34], f"{c['p']:.3f}",
                     bar(c["p"], thr, col, w=30 * mm, h=4 * mm), lbl,
                     focus(c["p"], thr)[1]])
    t = Table(rows, colWidths=[9 * mm, 62 * mm, 15 * mm, 32 * mm, 19 * mm, 27 * mm],
              repeatRows=1)
    stl = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f5")),
           ("FONTNAME", (0, 0), (-1, -1), FONT), ("FONTNAME", (0, 0), (-1, 0), FONT_B),
           ("FONTSIZE", (0, 0), (-1, -1), 8), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
           ("LINEBELOW", (0, 0), (-1, -1), .3, colors.HexColor("#e3e9eb"))]
    for i, c in enumerate(cases, 1):
        stl.append(("TEXTCOLOR", (4, i), (4, i), colors.HexColor(band(c["p"], thr)[2])))
        stl.append(("FONTNAME", (4, i), (4, i), FONT_B))
    t.setStyle(TableStyle(stl))
    S.append(t)
    S.append(Spacer(1, 4 * mm))
    S.append(Paragraph("Dikey siyah çizgi karar eşiğini gösterir. "
                       "Sıralama öncelik skoruna göre azalandır.", tiny))

    for i, c in enumerate(cases, 1):
        S.append(PageBreak())
        lbl, _, col, _ = band(c["p"], thr)
        fk, fl = focus(c["p"], thr)
        S.append(Paragraph(f"{i}. {c['name']}", h2))
        head = Table([[Paragraph(f'<font color="{col}" size="17"><b>{c["p"]:.3f}</b></font>'
                                 f'<br/><font color="{col}" size="9"><b>{lbl} ÖNCELİK</b></font>',
                                 body),
                       bar(c["p"], thr, col),
                       Paragraph(f"<b>{fl}</b><br/>"
                                 f'<font color="#7f8c8d" size="7.5">{c["pos"]}</font>', small)]],
                     colWidths=[30 * mm, 68 * mm, 66 * mm])
        head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        S.append(head)
        rs = rate_sentence(c["p"], F_)
        if rs:
            S.append(Paragraph(rs, P("r", fontSize=8.4, leading=12,
                                     backColor=colors.HexColor("#f4f8fa"),
                                     borderPadding=7, spaceAfter=8)))
        ib, hb = io.BytesIO(), io.BytesIO()
        Image.fromarray(c["boxed"]).save(ib, "PNG")
        Image.fromarray(c["over"]).save(hb, "PNG")
        ib.seek(0); hb.seek(0)
        cap = ("İlgi bölgesi — modelin en çok baktığı alan" if fk != "none"
               else "Belirgin odak yok — kutu gösterilmiyor")
        pair = Table([[RLImage(ib, width=70 * mm, height=117 * mm),
                       RLImage(hb, width=70 * mm, height=117 * mm)],
                      [Paragraph(cap, tiny), Paragraph("Isı haritası", tiny)]])
        pair.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                  ("TOPPADDING", (0, 1), (-1, 1), 4)]))
        S.append(pair)
        S.append(Spacer(1, 5))
        S.append(Paragraph(DISC, warn))

    S.append(PageBreak())
    S.append(Paragraph("Ek — Yöntem, doğrulama ve sınırlar", h2))
    S.append(Paragraph(
        "<b>Sistem ne yapar.</b> Yüklenen her röntgene 0–1 arası bir <i>öncelik skoru</i> "
        "atar ve kuyruğu bu skora göre sıralar. Amaç, acil serviste bekleyen tetkikler "
        "arasında hangisine önce bakılacağına dair öneri üretmektir. Sistem tanı koymaz, "
        "tedavi önermez ve hekimin yerine geçmez.", body))
    S.append(Spacer(1, 3 * mm))
    S.append(Paragraph(
        "<b>Skor nasıl okunur.</b> Skor kalibre edilmiş bir olasılıktır. Her vaka "
        "sayfasında, o skorun düştüğü bantta radyoloğun kaç görüntüde kırık bildirdiği "
        "gösterilir. Bu oran ölçülmüş bir frekanstır, modelin iddiası değildir.", body))
    S.append(Spacer(1, 3 * mm))
    bs = F_.get("bands", {}).get("bands", [])
    if bs:
        rows = [["Skor bandı", "Görüntü", "Kırıklı", "Oran", "%95 GA"]]
        for b in bs:
            rows.append([b["label"], str(b["n"]), str(b["n_fx"]),
                         f"%{100*b['rate']:.1f}",
                         f"%{100*b['ci'][0]:.1f}–{100*b['ci'][1]:.1f}"])
        tb = Table(rows, colWidths=[30 * mm, 24 * mm, 24 * mm, 22 * mm, 32 * mm])
        tb.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f5")),
            ("FONTNAME", (0, 0), (-1, -1), FONT), ("FONTNAME", (0, 0), (-1, 0), FONT_B),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#dfe6e9")),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        S.append(tb)
        S.append(Spacer(1, 4 * mm))

    S.append(Paragraph("<b>Doğrulama.</b>", body))
    for x in [
        (f"Mühürlü iç test ({T['n_studies']} tetkik): AUROC {T['auroc']:.4f} "
         f"[{T['auroc_ci'][0]:.3f}–{T['auroc_ci'][1]:.3f}]; duyarlılık %{100*T['sens']:.1f}, "
         f"özgüllük %{100*T['spec']:.1f}, PPV %{100*T['ppv']:.1f}, NPV %{100*T['npv']:.1f}. "
         f"Karar eşiği validasyonda kilitlenmiş, test üzerinde ayar yapılmamıştır.") if T else None,
        (f"Isı haritası isabeti ({L['n']} kırıklı görüntü): tepe nokta "
         f"%{100*L['pointing_hit']:.1f} oranında gerçek kırık kutusunun içine, "
         f"%{100*L['pointing_hit_loose']:.1f} oranında %25 genişletilmiş kutusuna düşer; "
         f"şans tabanı %{100*L['chance_baseline']:.1f}. Eşik altı skorlarda isabet şans "
         f"seviyesindedir, o bantta kutu gösterilmez.") if L else None,
        (f"Dış doğrulama (FracAtlas, Bangladeş; {E.get('n',0)} görüntü): AUROC "
         f"{E.get('auroc',0):.3f}. Model kendi merkezinin dışına genellenmemiştir. "
         f"Not: o veri setindeki görüntüler bilek yakın çekimi değil, geniş kadrajlı üst "
         f"ekstremite görüntüleridir.") if E else None]:
        if x:
            S.append(Paragraph("• " + x, small))
            S.append(Spacer(1, 2 * mm))

    S.append(Spacer(1, 2 * mm))
    S.append(Paragraph("<b>Bilinen sınırlar.</b>", body))
    for x in [
        "Kapsam: yalnızca 0–19 yaş çocuk el bileği. Yetişkin hastalarda, kalça, omuz veya "
        "bacak röntgenlerinde geçerli değildir.",
        "Alçılı ve implantlı takip çekimleri geçerlilik alanı dışındadır; ölçümler bu "
        "görüntülerde sistemin yüksek skor ürettiğini göstermiştir. Kuyruğa alınmadan önce "
        "ayıklanmalıdırlar.",
        "Tek merkez verisiyle eğitilmiştir (Graz/Avusturya, ağırlıklı Siemens cihazı).",
        "Isı haritası kaba çözünürlüklü bir Grad-CAM'dir; kırığın yerini işaretlemez.",
        "Düşük öncelik skoru kırık olmadığı anlamına gelmez.",
    ]:
        S.append(Paragraph("• " + x, small))
        S.append(Spacer(1, 1.6 * mm))
    S.append(Spacer(1, 4 * mm))
    S.append(Paragraph(
        "Veri: GRAZPEDWRI-DX (Nagy ve ark., Sci Data 2022) · FracAtlas (Abedeen ve ark., "
        "Sci Data 2023, CC-BY 4.0). Bu rapor otomatik üretilmiştir ve tıbbi tanı belgesi "
        "değildir.", tiny))

    doc.build(S, onFirstPage=_page, onLaterPages=_page)
    buf.seek(0)
    return buf


# ============================================================ Ollama
def ollama_models():
    try:
        return [m["name"] for m in
                requests.get(f"{OLLAMA}/api/tags", timeout=1.5).json().get("models", [])]
    except Exception:
        return []


SYS = """Sen bir röntgen TRİYAJ sisteminin açıklama asistanısın. Yazdığını hem hekim hem hasta okuyabilir.

YASAK — bunları asla yapma:
- "Kırık var", "kırık yok", "kırık şüphesi", "sorun görünüyor" gibi HİÇBİR tanı ifadesi kullanma. Röntgeni GÖRMÜYORSUN, sana sadece sayılar veriliyor.
- Kemik, eklem veya anatomi tarif etme. Hangi kemiğin etkilendiğini bilmiyorsun.
- Tedavi, ilaç, alçı, istirahat gibi tıbbi tavsiye verme.
- Verilmeyen bir sayıyı söyleme veya uydurma.

ZORUNLU — bunları mutlaka yap:
1. Sayıları GÜNLÜK DİLE çevir. "%40" deyip geçme; "bu skoru alan 111 görüntünün 45'inde radyolog kırık bildirmiş, 66'sında bildirmemiş — yaklaşık her beş vakadan ikisi" gibi yaz.
2. Genel oranla KIYASLA. Acil servis kuyruğunda kırık oranı yaklaşık %42'dir. Bu vakanın bandı bunun üstünde mi altında mı, söyle.
3. PRATİK SONUCU söyle: bu skor tetkiki kuyruğun neresine koyuyor, bu ne işe yarıyor.
4. Odak bilgisini aktar: model görüntünün neresine baktı, o bantta bu odak güvenilir mi.
5. Kararın hekime ait olduğunu hatırlat.

BİÇİM: 2-3 kısa paragraf, akıcı Türkçe. Madde işareti kullanma. Başlık koyma.

ÖRNEK ÜSLUP (sayılar örnektir, sen kendi verilerini kullan):
"Bu tetkik 0,45 öncelik skoru aldı ve kuyruğun orta sıralarına yerleşti. Doğrulama setinde bu skoru alan 111 görüntünün 45'inde radyolog kırık bildirmiş, 66'sında bildirmemiş — yani yaklaşık her beş vakadan ikisi. Bu oran, acil servis kuyruğunun genel ortalaması olan %42'ye çok yakın; başka bir deyişle bu skor tek başına ayırt edici bir işaret vermiyor.

Model görüntünün üst üçte birine, ortada bir bölgeye odaklanmış. Ancak bu skor bandında odağın gerçek kırık bölgesine denk gelme oranı düşük olduğu için, işaretlenen alana fazla anlam yüklenmemeli.

Sistem bu tetkiği 'atlanmasın' diye kuyruğa yerleştiriyor; kırık olup olmadığına dair bir karar vermiyor. Görüntüyü değerlendirecek ve tanıyı koyacak olan hekimdir."
"""


def ask_ollama(model, q, ctx):
    try:
        r = requests.post(f"{OLLAMA}/api/chat", timeout=180, json=dict(
            model=model, stream=False, options=dict(temperature=0.25),
            messages=[{"role": "system", "content": SYS},
                      {"role": "system", "content":
                       "VERİLER (JSON):\n" + json.dumps(ctx, ensure_ascii=False)[:12000]},
                      {"role": "user", "content": q}]))
        return r.json()["message"]["content"]
    except Exception as e:
        return f"Ollama'ya ulaşılamadı: {e}"


def case_context(c, lbl, fl, THR, F_):
    """LLM'e giden vaka baglami — hazir, sade olgular. Uydurmaya yer birakma."""
    b = band_row(c["p"], F_) or {}
    prev = F_.get("bands", {}).get("prevalence")
    ctx = dict(dosya=c["name"], oncelik_skoru=round(c["p"], 3), bant=lbl,
               karar_esigi=round(THR, 4), esik_ustunde=bool(c["p"] >= THR),
               odak_kalitesi=fl, odak_konumu=c["pos"])
    if b:
        n, k = b["n"], b["n_fx"]
        ctx["ampirik"] = dict(
            bant_etiketi=b["label"], toplam_goruntu=n, kirikli=k, kiriksiz=n - k,
            oran_yuzde=round(100 * b["rate"], 1),
            guven_araligi=[round(100 * b["ci"][0], 1), round(100 * b["ci"][1], 1)],
            duz_cumle=f"bu skoru alan {n} görüntünün {k}'inde radyolog kırık "
                      f"bildirmiş, {n-k}'inde bildirmemiş")
    if prev:
        ctx["kuyrukta_genel_kirik_orani_yuzde"] = round(100 * prev, 1)
    L = F_.get("localization", {})
    if L:
        ctx["odak_isabeti"] = dict(
            genel_yuzde=round(100 * L["pointing_hit"], 1),
            sans_tabani_yuzde=round(100 * L["chance_baseline"], 1),
            bantlara_gore=L.get("by_band"))
    ctx["sistem"] = ("Bu bir triyaj sistemidir; röntgen kuyruğunu inceleme sırasına "
                     "göre dizer, tanı koymaz.")
    return ctx


# ============================================================ UI
try:
    model, cal, THR, dev, F_ = load_all()
except Exception as e:
    st.error(f"Model yüklenemedi: {e}\n\n`runs/baseline_convnext_ed/best.pt` var mı?")
    st.stop()

T = F_.get("triage", {}).get("test", {})
L = F_.get("localization", {})
E = (F_.get("external", {}).get("cohorts") or [{}])[0]

st.markdown(f"""<div class="hero">
  <div class="tag">Karar destek · teşhis aracı değildir</div>
  <h1>Röntgen Triyaj Asistanı</h1>
  <p>Acil serviste bekleyen çocuk el bileği röntgenlerini kırık olasılığına göre
     sıralar; hangi tetkike önce bakılacağına dair bir <b>öncelik skoru</b> üretir.
     Teşhis koymaz, hekimin yerine geçmez.</p>
  <div class="statrow">
    <div class="stat"><div class="v">{T.get('auroc',0):.3f}</div><div class="l">İç test AUROC</div></div>
    <div class="stat"><div class="v">%{100*T.get('sens',0):.0f}</div><div class="l">Duyarlılık</div></div>
    <div class="stat"><div class="v">%{100*T.get('spec',0):.0f}</div><div class="l">Özgüllük</div></div>
    <div class="stat"><div class="v">%{100*L.get('pointing_hit',0):.0f}</div><div class="l">Odak isabeti</div></div>
    <div class="stat"><div class="v">{E.get('auroc',0):.2f}</div><div class="l">Dış doğrulama</div></div>
  </div></div>""", unsafe_allow_html=True)

models = ollama_models()
with st.sidebar:
    st.markdown("### ⚙️ Sistem")
    st.write(f"Cihaz `{dev}` · Eşik `{THR:.4f}`")
    st.markdown('<div class="scope"><b>Kapsam:</b> 0–19 yaş çocuk el bileği. '
                'Yetişkin, kalça, omuz, bacak için geçerli değildir. Alçılı/implantlı '
                'takip çekimleri geçerlilik alanı dışındadır.</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🤖 Yapay zekâ açıklaması")
    if models:
        mdl = st.selectbox("Yerel model (Ollama)", models)
        st.caption("Röntgeni görmez; yalnızca skorları ve doğrulama sayılarını okur. "
                   "PDF rapora dahil edilmez.")
        q = st.text_area("Soru", height=80,
                         placeholder="Örn: öncelik skoru tam olarak ne anlama geliyor?")
        if st.button("Sor", use_container_width=True) and q.strip():
            with st.spinner("Yanıtlanıyor..."):
                st.session_state["ai_g"] = ask_ollama(mdl, q.strip(), F_)
        if st.session_state.get("ai_g"):
            st.markdown(f'<div class="ai"><div class="aitag">Yapay zekâ · klinik '
                        f'değerlendirme değildir</div>{st.session_state["ai_g"]}</div>',
                        unsafe_allow_html=True)
    else:
        mdl = None
        st.caption("Ollama çalışmıyor. `ollama serve` + `ollama pull llama3.2`")

st.markdown('<div class="sec">Röntgen yükle</div>', unsafe_allow_html=True)
files = st.file_uploader("Tek dosya veya bir kuyruk",
                         type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                         accept_multiple_files=True, label_visibility="collapsed")

if files:
    cases = []
    pb = st.progress(0.0, "İşleniyor...")
    for i, f in enumerate(files):
        try:
            canvas = preprocess(Image.open(f))
            raw, cam = score_cam(model, dev, canvas)
            p = float(np.clip(cal.predict(np.array([raw]))[0], 0, 1))
            fk = focus(p, THR)[0]
            bx = cam_boxes(cam) if fk != "none" else []
            cases.append(dict(name=f.name, canvas=canvas, p=p, fk=fk,
                              pos=peak_pos(cam) if fk != "none" else "—",
                              boxed=draw_boxes(canvas, bx) if bx else np.stack([canvas]*3, -1),
                              over=overlay(canvas, cam)))
        except Exception as e:
            st.warning(f"{f.name}: okunamadı ({e})")
        pb.progress((i + 1) / len(files))
    pb.empty()

    if cases:
        cases.sort(key=lambda c: -c["p"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tetkik", len(cases))
        c2.metric("Eşik üstü", sum(1 for c in cases if c["p"] >= THR))
        c3.metric("Güçlü odak", sum(1 for c in cases if c["fk"] == "strong"))
        c4.metric("En yüksek skor", f"{cases[0]['p']:.3f}")

        # ---- rapor etiketi: dosya adina ve PDF kapagina yazilir ----
        # Tarih formati YYYY-AA-GG: klasorde alfabetik siralama = tarih sirasi.
        default_lbl = Path(cases[0]["name"]).stem[:40] if len(cases) == 1 else ""
        lc, bc = st.columns([2, 1])
        etiket = lc.text_input(
            "Rapor etiketi — hasta/vaka no, nöbet adı (dosya adına ve rapor kapağına yazılır)",
            value=default_lbl, placeholder="örn. gece-nobeti / vaka-1042")
        safe = "".join(ch for ch in etiket.strip()
                       if ch.isalnum() or ch in "-_ ").strip().replace(" ", "-")[:50]
        fname = (f"triyaj_{datetime.now():%Y-%m-%d_%H%M}"
                 + (f"_{safe}" if safe else "") + ".pdf")
        bc.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
        bc.download_button("📄 PDF raporu indir",
                           build_pdf(cases, THR, F_, etiket.strip()),
                           file_name=fname, mime="application/pdf",
                           type="primary", use_container_width=True)
        st.caption(f"Dosya adı: `{fname}`")

        st.markdown('<div class="sec">Öncelik kuyruğu</div>', unsafe_allow_html=True)
        st.markdown(f"""<div class="legend">
          <span><span class="dot" style="background:{C_HI}"></span><b>YÜKSEK</b> ≥ 0,50</span>
          <span><span class="dot" style="background:{C_MID}"></span><b>ORTA</b> {THR:.2f}–0,50</span>
          <span><span class="dot" style="background:{C_LO}"></span><b>DÜŞÜK</b> &lt; {THR:.2f}</span>
          <span>│ çubuktaki koyu çizgi karar eşiği</span></div>""", unsafe_allow_html=True)

        for i, c in enumerate(cases, 1):
            lbl, cls, col, _ = band(c["p"], THR)
            fk, fl = focus(c["p"], THR)
            st.markdown(f"""<div class="card {cls}">
              <div class="rank">{i}</div>
              <div class="info">
                <div class="n">{c['name']}</div>
                <div class="m">{lbl} öncelik · {fl}</div>
                <div class="track">
                  <div class="fill" style="width:{max(c['p']*100,1.2):.1f}%;background:{col}"></div>
                  <div class="thr" style="left:{THR*100:.1f}%"></div>
                </div>
              </div>
              <div class="score" style="color:{col}">{c['p']:.3f}</div>
            </div>""", unsafe_allow_html=True)

            with st.expander("Görüntüyü incele ve açıkla"):
                rs = rate_sentence(c["p"], F_)
                if rs:
                    st.markdown(f'<div class="rate">{rs}</div>', unsafe_allow_html=True)
                a, b = st.columns(2)
                if fk == "none":
                    a.image(c["canvas"], caption="Görüntü", use_container_width=True)
                    a.caption("Model belirgin bir odak bulamadı; kutu gösterilmiyor. "
                              "Bu bantta ısı haritası isabeti şans seviyesindedir.")
                else:
                    a.image(c["boxed"], caption="İlgi bölgesi — modelin baktığı alan",
                            use_container_width=True)
                    if fk == "strong" and L:
                        a.caption(f"Odak: {c['pos']}. Bu bantta tepe nokta "
                                  f"%{100*L['pointing_hit']:.0f} oranında gerçek kırık "
                                  f"bölgesine düşer (şans tabanı "
                                  f"%{100*L['chance_baseline']:.1f}).")
                    else:
                        a.caption(f"Odak: {c['pos']}. ⚠️ Zayıf odak — bu bantta "
                                  f"işaretlenen alan güvenilir değildir.")
                b.image(c["over"], caption="Isı haritası", use_container_width=True)

                if mdl:
                    if st.button("🤖 Bu vakayı sade dille açıkla", key=f"ai{i}"):
                        with st.spinner("Açıklanıyor..."):
                            st.session_state[f"aic{i}"] = ask_ollama(
                                mdl, "Bu vakanın öncelik skorunu ve ne anlama geldiğini açıkla.",
                                case_context(c, lbl, fl, THR, F_))
                    if st.session_state.get(f"aic{i}"):
                        st.markdown(f'<div class="ai"><div class="aitag">Yapay zekâ · '
                                    f'klinik değerlendirme değildir</div>'
                                    f'{st.session_state[f"aic{i}"]}</div>',
                                    unsafe_allow_html=True)
                st.markdown('<div class="notice">Bu bir teşhis değildir. Kutu kırığın '
                            'yerini işaretlemez, modelin baktığı bölgeyi gösterir. '
                            'Düşük skor kırık olmadığı anlamına gelmez.</div>',
                            unsafe_allow_html=True)
else:
    st.info("Başlamak için röntgen yükleyin. Test kuyruğu: `python 12_demo_queue.py`")

st.markdown('<div class="sec">Doğrulama ve sınırlar</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Aşağıdaki rakamların tamamı ölçülmüştür; hiçbiri '
            'tahmin değildir.</div>', unsafe_allow_html=True)
with st.expander("Ölçülmüş başarım — tüm rakamlar"):
    bs = F_.get("bands", {}).get("bands", [])
    if bs:
        st.markdown("**Skor bandına göre ampirik kırık oranı** (validasyon)")
        st.dataframe({"Bant": [b["label"] for b in bs],
                      "Görüntü": [b["n"] for b in bs],
                      "Kırıklı": [b["n_fx"] for b in bs],
                      "Kırıksız": [b["n"] - b["n_fx"] for b in bs],
                      "Oran": [f"%{100*b['rate']:.1f}" for b in bs],
                      "%95 GA": [f"%{100*b['ci'][0]:.1f}–{100*b['ci'][1]:.1f}" for b in bs]},
                     use_container_width=True, hide_index=True)
    a, b = st.columns(2)
    if T:
        a.markdown(f"""**İç test** (mühürlü · {T['n_studies']} tetkik)
- AUROC **{T['auroc']:.4f}** `[{T['auroc_ci'][0]:.3f}–{T['auroc_ci'][1]:.3f}]`
- Duyarlılık **%{100*T['sens']:.1f}** · Özgüllük **%{100*T['spec']:.1f}**
- PPV %{100*T['ppv']:.1f} · NPV %{100*T['npv']:.1f}
- Eşik validasyonda kilitlendi, testte ayar yapılmadı""")
    if L:
        b.markdown(f"""**Isı haritası isabeti** ({L['n']} görüntü)
- Tepe nokta gerçek kutuda **%{100*L['pointing_hit']:.1f}** (şansın {L['hit_over_chance']:.0f} katı)
- Genişletilmiş kutuda **%{100*L['pointing_hit_loose']:.1f}**
- Şans tabanı %{100*L['chance_baseline']:.1f}""")
    if E:
        st.markdown(f"""**Dış doğrulama** — FracAtlas, Bangladeş ({E.get('n',0)} görüntü)
- AUROC **{E.get('auroc',0):.3f}** — iç testte {T.get('auroc',0):.3f}
- Model kendi merkezinin dışına genellenmiyor; yeniden kalibrasyon da kurtarmıyor
- O veri setindeki görüntüler bilek yakın çekimi değil, geniş kadrajlı üst ekstremite""")
    A = F_.get("ablation", {}).get("cast_effect_on_negatives")
    if A:
        st.markdown(f"""**Alçı ablasyonu** — kırıksız görüntülerde alçının skora katkısı
- ED kohortu modeli **{A['ed']:+.3f}** · tüm veri modeli **{A['all']:+.3f}**
- Her iki model de alçılı-kırıksız görüntülere yüksek skor veriyor
  → takip çekimleri kuyruğa alınmadan **ayıklanmalıdır**""")

st.markdown('<div class="notice"><b>Bu bir teşhis değildir.</b> Sistem kırık tanısı '
            'koymaz ve hekimin yerine geçmez. Çıktı bir öncelik skorudur. Düşük '
            'öncelik skoru kırık olmadığı anlamına gelmez.</div>', unsafe_allow_html=True)