"""Build the presentation (presentation/output/noise2clean_crocus.pptx) from the figures of
make_figures.py. White background, headers in dark blue, click-by-click fade-in builds.

Run from the repo root:  python presentation/make_figures.py && python presentation/make_deck.py
"""
import json
from copy import deepcopy  # noqa: F401
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "output" / "figures"
OUT = HERE / "output" / "noise2clean_crocus.pptx"
STATS = json.loads((HERE / "output" / "stats.json").read_text())

BLUE = RGBColor(0x1F, 0x38, 0x64)      # headers
MID = RGBColor(0x2E, 0x5C, 0x9A)       # secondary blue
TINT = RGBColor(0xEE, 0xF3, 0xFA)      # card background
TEXT = RGBColor(0x26, 0x26, 0x26)
GREY = RGBColor(0x6B, 0x72, 0x80)
RED = RGBColor(0xC0, 0x39, 0x2B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
N_SLIDES = 16
_count = [0]


# ------------------------------------------------------------------ helpers
def slide(title, notes=""):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
    _count[0] += 1
    if title:
        text(s, title, 0.6, 0.35, 12.1, 0.85, size=30, bold=True, color=BLUE, font=HEAD, anchor="middle")
    text(s, f"{_count[0]}", 12.35, 7.0, 0.6, 0.3, size=11, color=GREY, align="right")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, t, x, y, w, h, size=16, bold=False, color=TEXT, font=BODY, align="left", anchor="top",
         italic=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    runs = t if isinstance(t, list) else [[(ln, {})] for ln in t.split("\n")]   # one paragraph per line
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        for seg, o in (para if isinstance(para, list) else [(para, {})]):
            r = p.add_run(); r.text = seg
            f = r.font; f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold); f.italic = o.get("italic", italic)
            f.name = o.get("font", font); f.color.rgb = o.get("color", color)
    return tb


def bullets(s, items, x, y, w, h, size=16, color=TEXT, space=6):
    """items: list of str or list of (text, opts) runs; real bullets (buChar), no literal dots."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.25)))); pPr.set("indent", str(-Emu(Inches(0.22))))
        bf = etree.SubElement(pPr, qn("a:buFont")); bf.set("typeface", "Arial")
        bc = etree.SubElement(pPr, qn("a:buChar")); bc.set("char", "•")
        p.space_after = Pt(space)
        for seg, o in (it if isinstance(it, list) else [(it, {})]):
            r = p.add_run(); r.text = seg
            f = r.font; f.size = Pt(o.get("size", size)); f.bold = o.get("bold", False)
            f.name = BODY; f.color.rgb = o.get("color", color)
    return tb


def card(s, x, y, w, h, fill=TINT):
    c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    c.adjustments[0] = 0.06
    c.fill.solid(); c.fill.fore_color.rgb = fill; c.line.fill.background(); c.shadow.inherit = False
    return c


def stat(s, big, label, x, y, w, big_size=36):
    c = card(s, x, y, w, 1.35)
    a = text(s, big, x + 0.1, y + 0.08, w - 0.2, 0.7, size=big_size, bold=True, color=BLUE, font=HEAD, align="center")
    b = text(s, label, x + 0.1, y + 0.78, w - 0.2, 0.55, size=13, color=TEXT, align="center")
    return [c, a, b]


def pic(s, name, x, y, w=None, h=None, center_w=None):
    """Picture fitted into w x h (aspect kept); centred horizontally in center_w if given."""
    p = FIG / name
    iw, ih = Image.open(p).size
    ar = iw / ih
    if w and h:
        if w / h > ar:
            w = h * ar
        else:
            h = w / ar
    elif w:
        h = w / ar
    else:
        w = h * ar
    if center_w:
        x = x + (center_w - w) / 2
    return s.shapes.add_picture(str(p), Inches(x), Inches(y), Inches(w), Inches(h))


def box(s, t, x, y, w, h, fill=BLUE, color=WHITE, size=15, bold=True):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = 0.12
    b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.fill.background(); b.shadow.inherit = False
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    lines = t.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln
        r.font.size = Pt(size if i == 0 else size - 3); r.font.bold = bold if i == 0 else False
        r.font.name = BODY; r.font.color.rgb = color
    return b


def arrow(s, x1, y1, x2, y2, color=MID):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(2.25)
    ln = c.line._get_or_add_ln()
    te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")
    return c


def animate(s, clicks):
    """clicks: list of lists of shapes; each inner list fades in together on one click."""
    ns = "http://schemas.openxmlformats.org/presentationml/2006/main"
    cid = [2]

    def nid():
        cid[0] += 1
        return cid[0]
    pars = []
    for group in clicks:
        effects = []
        for k, shp in enumerate(group):
            spid = shp.shape_id
            node = "clickEffect" if k == 0 else "withEffect"
            effects.append(f'''
<p:par><p:cTn id="{nid()}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" grpId="0" nodeType="{node}">
 <p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>
  <p:set><p:cBhvr><p:cTn id="{nid()}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>
   <p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>
   <p:to><p:strVal val="visible"/></p:to></p:set>
  <p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{nid()}" dur="500"/>
   <p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>
 </p:childTnLst></p:cTn></p:par>''')
        pars.append(f'''
<p:par><p:cTn id="{nid()}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:childTnLst>
 <p:par><p:cTn id="{nid()}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>
 {''.join(effects)}
 </p:childTnLst></p:cTn></p:par>
</p:childTnLst></p:cTn></p:par>''')
    bld = "".join(f'<p:bldP spid="{shp.shape_id}" grpId="0"/>' for g in clicks for shp in g
                  if shp.shape_type != 13)     # bldP only for non-pictures
    xml = f'''<p:timing xmlns:p="{ns}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>
<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>
{''.join(pars)}
</p:childTnLst></p:cTn>
<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>
<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst>
</p:seq></p:childTnLst></p:cTn></p:par></p:tnLst>{f"<p:bldLst>{bld}</p:bldLst>" if bld else ""}</p:timing>'''
    # renumber ids sequentially (they already are) and attach after clrMapOvr / before extLst
    el = etree.fromstring(xml)
    sld = s._element
    ext = sld.find(qn("p:extLst"))
    if ext is not None:
        ext.addprevious(el)
    else:
        sld.append(el)


def style_chart(ch, ytitle, xtitle, legend=True, fmt="0"):
    ch.font.size = Pt(12); ch.font.name = BODY; ch.font.color.rgb = TEXT
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xE3, 0xEA)
    va.format.line.fill.background()
    va.tick_labels.number_format = fmt; va.tick_labels.number_format_is_linked = False
    for ax, t in ((va, ytitle), (ca, xtitle)):
        ax.has_title = True
        ax.axis_title.text_frame.text = t
        r = ax.axis_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(12); r.font.bold = False; r.font.color.rgb = TEXT; r.font.name = BODY
    ca.format.line.color.rgb = RGBColor(0x9A, 0xA5, 0xB1)


def color_series(ch, colors, width=2.5, markers=True, dash=None):
    for i, (ser, c) in enumerate(zip(ch.plots[0].series, colors)):
        ser.format.line.color.rgb = c; ser.format.line.width = Pt(width)
        ser.smooth = False
        if dash and dash[i]:
            ser.format.line.dash_style = dash[i]
        if markers:
            ser.marker.style = XL_MARKER_STYLE.CIRCLE; ser.marker.size = 7
            ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = c
            ser.marker.format.line.color.rgb = c
        else:
            ser.marker.style = XL_MARKER_STYLE.NONE


# ================================================================== slides
# 1. title
s = slide(None, "Twenty-minute talk. Main message: a denoiser trained only on synthetic images, whose noise "
                "is measured from our own CROCUS data, works on real radiographs and saves beam time.")
text(s, "Synthetic noise-to-clean training for low-flux neutron imaging at CROCUS",
     0.6, 1.5, 5.6, 2.4, size=34, bold=True, color=BLUE, font=HEAD)
text(s, "Measure the noise → simulate training pairs → denoise real radiographs",
     0.6, 4.05, 5.4, 0.9, size=18, color=MID)
text(s, "Group meeting, 29 November 2026", 0.6, 5.3, 5.4, 0.4, size=14, color=GREY)
pic(s, "title_water.png", 6.3, 1.9, w=6.7)
text(s, "Water step wedge, far position: the same 10 minutes of beam, before and after the network",
     6.4, 4.6, 6.5, 0.6, size=12, color=GREY, italic=True)

# 2. problem
s = slide("At CROCUS, every neutron counts",
          "Far position: about 2.4 neutrons per pixel per minute at the beam centre. One minute is almost "
          "pure noise; 10 minutes (our standard acquisition) still has a per-pixel T noise of about 0.13. "
          "The 50-minute reference shows what is really there. Goal: get the 50-minute look from 10 minutes.")
pic(s, "exposure_series.png", 0.6, 1.35, w=12.1)
for i, (b, l) in enumerate((("2.4", "neutrons per pixel per minute\n(far position, beam centre)"),
                            ("≈ 14 500", "gamma spots on the chip\nin every 60 s frame"),
                            ("0.13", "noise in T per pixel after\n10 min (naive normalization)"))):
    stat(s, b, l, 0.9 + i * 4.0, 5.0, 3.5)

# 3. approach
s = slide("Approach: train on simulated pairs with measured noise",
          "Five steps. The key idea: we cannot get noise-free real images, but we can measure every noise "
          "source precisely and add it to known clean images. Then the network learns noisy → clean exactly.")
steps = [("1  Measure", "dark, gammas, open beam\n(our own CROCUS frames)"),
         ("2  Simulate", "object T → noisy and\nclean image, 10 × 60 s"),
         ("3  Validate", "simulated noise =\nreal noise?"),
         ("4  Train", "16 000 synthetic pairs,\nsmall CNN, 50 min GPU"),
         ("5  Apply", "denoise object and open\nbeam, then T = obj / OB")]
groups = []
bw, gap, y0 = 2.15, 0.33, 3.2
thumbs = ["source_gamma.png", "layer_8_gamma.png", "compare_synthetic.png", "training_pairs.png", "title_water.png"]
for i, (a, b) in enumerate(steps):
    x = 0.6 + i * (bw + gap)
    g = [pic(s, thumbs[i], x, 1.45, w=bw, h=1.6, center_w=bw), box(s, a, x, y0, bw, 0.75, size=18)]
    g.append(text(s, b, x, y0 + 0.9, bw, 1.0, size=14, align="center"))
    if i:
        g.insert(0, arrow(s, x - gap + 0.03, y0 + 0.375, x - 0.03, y0 + 0.375))
    groups.append(g)
c = card(s, 0.6, 5.35, 12.1, 1.45)
t = text(s, [[("Why synthetic? ", {"bold": True, "color": BLUE}),
              ("Real noise-free images do not exist at this flux. A simulator with measured noise gives "
               "unlimited pairs with a perfect target, any object, any position on the chip and any object "
               "distance, and the clean target keeps the real blur (no invented sharpness).", {})]],
         0.85, 5.48, 11.6, 1.25, size=16)
animate(s, groups[1:] + [[c, t]])

# 4. noise sources
s = slide("Three kinds of measurement give every noise source",
          "All images in units of the open-beam signal (black 0, white 1). Dark: reactor off, gives offset and "
          "read noise. Shutter closed with the reactor on: only gammas reach the chip; we keep each spot as a "
          "cut-out (~14 500 per frame). Open beam: one frame shows the neutron noise; summing 10 frames shows "
          "the beam profile and the pixel gain pattern.")
srcs = [("source_dark.png", "Dark (reactor off)", "offset per pixel + read noise\nσ ≈ 2.5 ADU"),
        ("source_gamma.png", "Shutter closed, reactor on", "gamma spots only: a library\nof real cut-outs"),
        ("source_ob1.png", "Open beam, 1 frame", "neutron noise: rate, splash\nshape and brightness"),
        ("source_ob10.png", "Open beam, 10 frames", "beam profile and pixel\ngain pattern (1.3 %)")]
groups = []
for i, (f, a, b) in enumerate(srcs):
    x = 0.45 + i * 3.13
    g = [pic(s, f, x, 1.45, w=3.0)]
    g.append(text(s, [[(a, {"bold": True, "color": BLUE})], [(b, {})]], x, 4.1, 3.0, 1.1, size=14, align="center"))
    groups.append(g)
c = card(s, 0.6, 5.55, 12.1, 1.15)
t = text(s, [[("Result: ", {"bold": True, "color": BLUE}),
              ("five components, each measured, each with its own sampler: neutron splashes, photo-electron "
               "noise, pixel gain, read noise, gamma spots.", {})]], 0.85, 5.68, 11.6, 0.9, size=16)
animate(s, groups[1:] + [[c, t]])

# 5. splash
s = slide("Neutrons arrive as splashes, not as independent pixel counts",
          "One neutron makes a flash in the scintillator that covers about 36 pixels. Neighbouring pixels are "
          "therefore correlated. A per-pixel Poisson model has the right variance but no correlation: "
          "the variance of binned sums proves it (8x8 sums: real 12.4, splash model 11.5, independent 1).")
pic(s, "splash_compare.png", 0.5, 1.35, w=8.2)
bv = STATS["binvar"]
cd = CategoryChartData(); cd.categories = [f"{b}×{b}" for b in bv["b"]]
cd.add_series("real frames", bv["real"]); cd.add_series("splash model", bv["splash"])
cd.add_series("independent pixels", bv["per_pixel"])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(4.2), Inches(8.2), Inches(2.85), cd)
ch = gf.chart; style_chart(ch, "variance / independent", "pixels summed")
for ser, c in zip(ch.plots[0].series, (RGBColor(0x22, 0x22, 0x22), MID, RGBColor(0xB8, 0xC4, 0xD6))):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = c
ch.plots[0].gap_width = 60
items = [[("1 neutron ≈ 21 ADU", {"bold": True}), (" ≈ 68 photo-electrons", {})],
         [("Splash ≈ 36 px", {"bold": True}), (" (light spread in the scintillator and optics)", {})],
         [("Brightness varies", {"bold": True}), (" from neutron to neutron (gamma distribution)", {})],
         [("31 %", {"bold": True}), (" of the neutron variance is white photo-electron noise", {})],
         [("Same constants", {"bold": True}), (" at both positions; only the rate changes", {})]]
card(s, 9.0, 1.35, 3.85, 5.7)
text(s, "Measured splash model", 9.2, 1.5, 3.5, 0.45, size=18, bold=True, color=BLUE, font=HEAD)
bullets(s, items, 9.2, 2.05, 3.5, 4.9, size=15, space=9)

# 6. layer build animation
s = slide("Building a synthetic image, one noise source at a time",
          "Click through. 1-3: the object, blurred as the detector sees it; that blurred, noise-free image is the "
          "training target. 4: counting neutrons alone (Poisson). 5: each neutron is really a splash, so the "
          "noise becomes blotchy. 6: photo-electron shot noise adds fine grain. 7: pixel gain (tiny). 8: camera "
          "read noise. 9: gamma spots, the white specks: this is the network input. Same 10 x 60 s as a real image.")
layers = sorted(FIG.glob("layer_*.png"))
pics = [pic(s, p.name, 0.4, 1.35, w=8.6) for p in layers]
labels = STATS["layers"]
lines = []
for i, lab in enumerate(labels):
    num, rest = lab.split("  ", 1)
    hl = i in (2, 8)
    lines.append(text(s, [[(num + "  ", {"bold": True, "color": MID}),
                           (rest, {"bold": hl, "color": BLUE if hl else TEXT})]],
                      9.25, 1.45 + i * 0.6, 3.75, 0.58, size=14))
animate(s, [[pics[i], lines[i]] for i in range(1, len(pics))])
text(s, "noise added in the order the physics happens; 10 frames of 60 s", 0.5, 5.4, 8.4, 0.35,
     size=12, color=GREY, italic=True)

# 7. synthetic vs real
s = slide("Synthetic and real images look the same",
          "The object here is the long-exposure measurement of the water step wedge, used as a clean T map. "
          "The middle image is our simulation of a 10 x 60 s acquisition; the right one is a real 10 x 60 s "
          "acquisition of the same wedge. Spots, splash texture, noise level and the gamma bias all match.")
heads = ["Clean (noise-free model)", "Synthetic noisy, 10 × 60 s", "Real, 10 × 60 s"]
groups = []
for i, f in enumerate(("compare_clean.png", "compare_synthetic.png", "compare_real.png")):
    x = 0.45 + i * 4.18
    groups.append([pic(s, f, x, 1.45, w=4.05)])
c = card(s, 0.6, 5.3, 12.1, 1.05)
t = text(s, [[("Same pipeline, same exposure. ", {"bold": True, "color": BLUE}),
              ("Only the middle image is simulated: the object is the long-exposure T map of the water wedge, "
               "the noise comes entirely from the measured model.", {})]], 0.85, 5.42, 11.6, 0.85, size=16)
animate(s, [groups[1], groups[2], [c, t]])

# 8. statistics match
hs = STATS["hist"]
s = slide("The noise statistics match at every transmission level",
          "Left: distribution of T values in two flat regions (open frame and the middle water step), real vs "
          "synthetic, 10 x 60 s. Right: noise of the 10-frame sums on the Cd sheet at three T levels, real vs "
          "simulated (Step 3 validation gate). Agreement within 1-2 %.")
cd = CategoryChartData()
bins = hs["bins"]
keep = [i for i, b in enumerate(bins) if 0.45 <= b <= 1.5]
cd.categories = [f"{bins[i]:.2f}" for i in keep]
for key, lab in (("open_real", "open, real"), ("open_synthetic", "open, synthetic"),
                 ("water_real", "water step, real"), ("water_synthetic", "water step, synthetic")):
    cd.add_series(lab, [hs[key][i] for i in keep])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.5), Inches(1.35), Inches(7.4), Inches(5.6), cd)
ch = gf.chart; style_chart(ch, "fraction of pixels", "T (per pixel, naive normalization)", fmt="0.00")
from pptx.enum.dml import MSO_LINE  # noqa: E402
color_series(ch, [RGBColor(0x22, 0x22, 0x22), MID, RGBColor(0x8A, 0x8A, 0x8A), RGBColor(0x7F, 0xA7, 0xD9)],
             width=2.25, markers=False, dash=[None, MSO_LINE.DASH, None, MSO_LINE.DASH])
ch.category_axis.tick_labels.font.size = Pt(10)
ca = ch.category_axis._element
anchor = ca.find(qn("c:noMultiLvlLbl"))                         # schema order: ... tickLblSkip, tickMarkSkip, noMultiLvlLbl
for tag, val in (("c:tickLblSkip", "8"), ("c:tickMarkSkip", "8")):
    e = etree.Element(qn(tag)); e.set("val", val)
    anchor.addprevious(e) if anchor is not None else ca.append(e)
# table: Cd sheet validation
rows = [("T level", "real", "simulated"), ("0.11 (Cd)", "18.7", "18.4"), ("0.70", "28.7", "28.4"),
        ("1.00 (open)", "33.4", "33.2")]
text(s, "Noise of 10-frame sums (ADU), Cd sheet", 8.3, 1.45, 4.6, 0.45, size=16, bold=True, color=BLUE, font=HEAD)
tbl = s.shapes.add_table(4, 3, Inches(8.3), Inches(2.0), Inches(4.5), Inches(1.9)).table
for r, row in enumerate(rows):
    for cc, v in enumerate(row):
        cell = tbl.cell(r, cc); cell.text = v
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER if cc else PP_ALIGN.LEFT
        f = p.runs[0].font; f.size = Pt(15); f.name = BODY; f.bold = (r == 0)
        f.color.rgb = WHITE if r == 0 else TEXT
        cell.fill.solid(); cell.fill.fore_color.rgb = BLUE if r == 0 else (TINT if r % 2 else WHITE)
card(s, 8.3, 4.3, 4.5, 2.65)
text(s, [[("Per-pixel noise in T", {"bold": True, "color": BLUE})],
         [(f"open:  real {hs['open_real_sd']:.3f},  synthetic {hs['open_synthetic_sd']:.3f}", {})],
         [(f"water: real {hs['water_real_sd']:.3f},  synthetic {hs['water_synthetic_sd']:.3f}", {})],
         [("Also matched: noise spectrum, gamma tails, and the gamma bias of the naive normalization "
           "(T 0.11 reads 0.20 in both).", {"size": 14})]], 8.5, 4.45, 4.15, 2.4, size=15)

# 9. training data
s = slide("Training data: 16 000 synthetic pairs",
          "Each pair: a noisy 10 x 60 s image and its clean, blurred target, both in raw counts. Random scenes: "
          "discs, plates, line pairs, Siemens stars, smooth gradients, scatter-like halos. Two-group "
          "transmission (thermal + fast, F_fast = 0.11 from the Cd sheet). Half of the objects at contact, the "
          "rest up to 8 cm from the scintillator, which changes the blur.")
pic(s, "training_pairs.png", 0.45, 1.3, h=5.75)
card(s, 9.55, 1.35, 3.35, 5.65)
text(s, "What the network sees", 9.75, 1.5, 3.0, 0.45, size=18, bold=True, color=BLUE, font=HEAD)
bullets(s, ["Discs, plates, line pairs, Siemens stars, gradients",
            "Cd, Gd, B4C, PE, steel, Al, water: two-group T down to ≈ 0.05",
            "Object distance 0–8 cm, half at contact",
            "15 % open beams; 30 % of windows anywhere on the chip, incl. the beam edge",
            "256 × 256 px windows, 10 × 60 s",
            "Built in 10 min on 24 cores"], 9.75, 2.05, 3.0, 4.9, size=14, space=7)

# 10. model
s = slide("The network: a small dilated CNN that predicts the noise",
          "R6 architecture from our Noise2Noise work: 9 convolution layers, 64 channels, dilations 1-2-4-8-16-8-4-2-1, "
          "so each output pixel sees 95 x 95 px (9.5 mm). It predicts the noise and subtracts it. Loss: squared "
          "error in transmission units, so dark regions count as much as bright ones. Object and open beam are "
          "denoised by the same network; T = object / open beam afterwards.")
dil = [1, 2, 4, 8, 16, 8, 4, 2, 1]
x0, yb = 2.05, 2.45
inp = box(s, "noisy\nimage", 0.5, yb - 0.55, 1.2, 1.1, fill=RGBColor(0x8A, 0x95, 0xA5), size=15)
lay = []
for i, d in enumerate(dil):
    hgt = 0.55 + 0.17 * {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}[d]
    lay.append(box(s, f"d{d}", x0 + i * 0.72, yb - hgt / 2, 0.58, hgt, fill=MID, size=13))
out = box(s, "noise\nestimate", x0 + 9 * 0.72 + 0.15, yb - 0.55, 1.25, 1.1, fill=MID, size=14)
minus = text(s, "−", x0 + 9 * 0.72 + 1.45, yb - 0.4, 0.45, 0.8, size=30, bold=True, color=BLUE, align="center")
res = box(s, "clean\nimage", x0 + 9 * 0.72 + 1.95, yb - 0.55, 1.2, 1.1, fill=BLUE, size=15)
arrow(s, 1.72, yb, x0 - 0.04, yb)
arrow(s, x0 + 8 * 0.72 + 0.6, yb, x0 + 9 * 0.72 + 0.12, yb)
text(s, "3 × 3 convolutions, 64 channels, dilation d: each pixel sees 95 × 95 px (9.5 mm)",
     x0 - 0.1, yb + 0.95, 6.8, 0.4, size=12, color=GREY, italic=True)
pic(s, "synthetic_net.png", 0.45, 3.85, w=8.3)
items = [[("333 k", {"bold": True}), (" parameters", {})],
         [("Loss: ", {"bold": True}), ("squared error in T units", {})],
         [("30 000 steps", {"bold": True}), (", batch 16, 50 min on one GPU", {})],
         [("Same net", {"bold": True}), (" for object and open beam", {})],
         [("Target keeps the blur:", {"bold": True}), (" no sharpening", {})]]
card(s, 9.05, 3.85, 3.85, 2.75)
bullets(s, items, 9.2, 4.0, 3.6, 2.5, size=14, space=5)

# 11. real images 1
s = slide("Real CROCUS images: water step wedge and Cd edge",
          "Input: 10 x 60 s, never seen in training. Reference: mean of the other 50 (water) or 20 (Cd) frames. "
          "The network removes the noise and the gamma spots; the four water steps and the screw holes are clear; "
          "the Cd edge keeps its real width (0.70 mm vs 0.71 mm in the reference).")
a = pic(s, "real_water.png", 0.45, 1.3, h=2.85, center_w=12.4)
b = pic(s, "real_cd_edge.png", 0.45, 4.3, h=2.85, center_w=12.4)
animate(s, [[b]])

# 12. real images 2
s = slide("Real CROCUS images: PSI test pattern and Furret",
          "Same 10 x 60 s input. Here the reference has only 5 frames and is itself noisy. PSI: coarse line pairs "
          "and the disc are clean; the finest groups lose contrast (see limits). Furret (a toy, textured): the "
          "shape is right but the inside looks smooth, 'watercolour'; the training scenes have no texture.")
pic(s, "real_psi.png", 0.45, 1.25, h=2.95, center_w=12.4)
b = pic(s, "real_furret.png", 0.45, 4.3, h=2.95, center_w=12.4)
animate(s, [[b]])

# 13. benchmark
s = slide("Benchmark on real images (10 × 60 s input)",
          "Noise: from two independent 10-frame acquisitions of the same object (no reference needed). Bias: "
          "against the long reference. Median of frames is the current pipeline. The network wins on noise by "
          "about 6x, has no bias, keeps the edge width, and also works at the close position it was never trained on.")
rows = [("", "Naive sum", "Median of frames", "Network"),
        ("Noise in T, open beam (per pixel)", "0.135", "0.085", "0.013"),
        ("Noise in T, under Cd (T ≈ 0.11)", "0.052", "0.032", "0.006"),
        ("Bias in T under Cd", "+0.087", "+0.003", "−0.004"),
        ("Pixels off by more than 0.1 (open)", "42 %", "30 %", "3 %"),
        ("Edge width 10–90 % (reference 0.71 mm)", "0.76 mm", "0.72 mm", "0.70 mm"),
        ("Noise, close position (never trained)", "0.041", "0.041", "0.007")]
tbl = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.45), Inches(8.3), Inches(4.6)).table
tbl.columns[0].width = Inches(3.8)
for cc in (1, 2, 3):
    tbl.columns[cc].width = Inches(1.5)
for r, row in enumerate(rows):
    for cc, v in enumerate(row):
        cell = tbl.cell(r, cc); cell.text = v
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if cc == 0 else PP_ALIGN.CENTER
        if not p.runs:
            continue
        f = p.runs[0].font; f.size = Pt(15); f.name = BODY
        f.bold = (r == 0) or (cc == 3)
        f.color.rgb = WHITE if r == 0 else (BLUE if cc == 3 else TEXT)
        cell.fill.solid(); cell.fill.fore_color.rgb = BLUE if r == 0 else (TINT if r % 2 else WHITE)
g1 = stat(s, "≈ 6×", "lower noise than the\nmedian pipeline, per pixel", 9.35, 1.45, 3.5, big_size=34)
g2 = stat(s, "< 0.01", "bias in T on all\nfar-position scenes", 9.35, 3.05, 3.5, big_size=34)
g3 = stat(s, "= ref.", "edge width kept:\nno blur added, no sharpening", 9.35, 4.65, 3.5, big_size=34)
text(s, "Far position: Cd edge, water and PE scenes; close position: Cd sheet, 3.5× more counts.",
     0.6, 6.3, 8.3, 0.4, size=12, color=GREY, italic=True)
animate(s, [g1, g2, g3])

# 14. beam time
s = slide("How much beam time does the network save?",
          "Factor = (noise of the median pipeline / noise of the network)^2 at the same 10-minute exposure, i.e. how "
          "much longer the median pipeline would need to measure to reach the network's noise. It depends on the "
          "feature size: about 40x at the pixel level, 15x for 0.4 mm details, 4x for 1.6 mm structures. "
          "At the smallest scales part of the gain is smoothing, so finest details are not free.")
cd = CategoryChartData(); cd.categories = ["0.1", "0.2", "0.4", "0.8", "1.6"]
cd.add_series("Cd edge", [45.1, 26.2, 16.2, 8.5, 4.0])
cd.add_series("water wedge", [42.4, 23.6, 14.2, 7.9, 3.6])
cd.add_series("PE steps", [38.9, 21.5, 13.2, 7.4, 3.1])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.5), Inches(1.35), Inches(7.6), Inches(5.0), cd)
ch = gf.chart; style_chart(ch, "beam-time factor vs median pipeline", "feature size (mm)")
color_series(ch, [BLUE, MID, RGBColor(0x8F, 0xAE, 0xD6)])
ch.value_axis.maximum_scale = 50; ch.value_axis.minimum_scale = 0
text(s, "Same 10 × 60 s input; noise from two independent acquisitions, binned to the feature size.",
     0.6, 6.45, 7.5, 0.4, size=12, color=GREY, italic=True)
g1 = stat(s, "≈ 40×", "pixel level (0.1 mm)", 8.6, 1.45, 4.25, big_size=40)
g2 = stat(s, "≈ 15×", "0.4 mm details", 8.6, 3.0, 4.25, big_size=40)
g3 = stat(s, "≈ 4×", "1.6 mm structures:\n40 min of median ≈ 10 min + network", 8.6, 4.55, 4.25, big_size=40)
animate(s, [g1, g2, g3])

# 15. limits
s = slide("Limits and next steps",
          "Honest limits. Fine strips below about 1 mm pitch lose contrast (finest PSI group keeps ~25 %). "
          "Textured objects look smooth because training scenes are flat patches. Scatter is only a random halo, "
          "not physics. Only the far position was simulated. Next: richer training scenes and retrain (1 h), "
          "head-to-head with R6 Noise2Noise, exposure map with the network, long PSI reference at the next beam time.")
pic(s, "psi_profile.png", 0.45, 1.3, w=7.6)
card(s, 8.35, 1.35, 4.55, 2.6)
text(s, "Limits", 8.55, 1.45, 4.2, 0.45, size=18, bold=True, color=BLUE, font=HEAD)
bullets(s, ["Strips finer than ≈ 1 mm pitch lose contrast",
            "Textured samples look smooth (\"watercolour\")",
            "Sample scatter not modelled physically",
            "Far position only in training"], 8.55, 1.95, 4.2, 2.0, size=14, space=4)
card(s, 0.6, 4.35, 12.3, 2.6)
text(s, "Next steps", 0.8, 4.45, 6.0, 0.45, size=18, bold=True, color=BLUE, font=HEAD)
bullets(s, ["Richer training scenes: textures, finer line pairs, real T maps as objects; retrain (≈ 1 h)",
            "Head-to-head with R6 Noise2Noise on the same scenes and metrics",
            "Give the network the 10 frames instead of their sum (better gamma rejection)"],
        0.8, 4.95, 5.9, 2.0, size=14, space=5)
bullets(s, ["Exposure map with the network: beam-time gain per feature and contrast",
            "Close position in training; physical scatter model after the water measurement",
            "Long PSI reference stack (≥ 60 frames) at the next beam time"],
        6.85, 4.95, 5.9, 2.0, size=14, space=5)

# 16. take-home
s = slide("Take-home",
          "Three messages: the measured noise model reproduces real CROCUS images; a network trained only on "
          "synthetic pairs works on real data without tuning; it saves 4x to 40x beam time depending on feature size.")
msgs = [("Measured noise", "Neutron splashes, photo-electrons, gain, read noise and real gamma spots: the simulator "
                           "reproduces real CROCUS images at every T level."),
        ("Synthetic to real", "Trained only on synthetic pairs, the network works on real radiographs: "
                             "≈ 6× lower noise, no bias, edges kept, even at the untrained close position."),
        ("Beam time", "≈ 4× less beam for 1.6 mm structures, ≈ 15× for 0.4 mm details. Next: fine structure "
                      "and textures.")]
groups = []
for i, (a, b) in enumerate(msgs):
    x = 0.6 + i * 4.15
    c = card(s, x, 1.6, 3.85, 2.75)
    t1 = text(s, a, x + 0.25, 1.85, 3.4, 0.6, size=22, bold=True, color=BLUE, font=HEAD)
    t2 = text(s, b, x + 0.25, 2.55, 3.4, 2.5, size=16)
    groups.append([c, t1, t2])
text(s, "Code, figures and the full report: report/report.md in the empirical-noise2clean repository",
     0.6, 4.75, 12.1, 0.5, size=14, color=GREY, italic=True)
animate(s, groups[1:])

assert _count[0] == N_SLIDES, _count[0]
prs.save(OUT)
print("->", OUT)
