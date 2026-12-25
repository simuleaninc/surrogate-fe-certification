"""Helpers to build article figures as editable PowerPoint slides (python-pptx) and export them to PNG."""
import os, subprocess, copy
from pptx import Presentation
from pptx.util import Mm, Pt, Emu
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn
from lxml import etree
FONT = "Times New Roman"
BLACK = RGBColor(0, 0, 0); WHITE = RGBColor(255, 255, 255); GRAY = RGBColor(0xE4, 0xE4, 0xE4)

def noshadow(shp):
    for e in shp._element.iter(qn("a:effectRef")): e.set("idx", "0")

def new(w_mm, h_mm):
    p = Presentation(); p.slide_width = Mm(w_mm); p.slide_height = Mm(h_mm)
    s = p.slides.add_slide(p.slide_layouts[6]); return p, s

def _text(tf, text, size=8, bold=False, italic=False, align=PP_ALIGN.CENTER, color=BLACK):
    tf.clear(); tf.word_wrap = True
    for i, line in enumerate(text.split("\n")):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        # simple markup: _{sub} ^{sup} and *italic*
        import re
        for tok in re.split(r"(_\{[^}]*\}|\^\{[^}]*\}|\*[^*]+\*)", line):
            if not tok: continue
            r = para.add_run()
            if tok.startswith("_{"): r.text = tok[2:-1]; r.font._rPr.set("baseline", "-25000")
            elif tok.startswith("^{"): r.text = tok[2:-1]; r.font._rPr.set("baseline", "30000")
            elif tok.startswith("*"): r.text = tok[1:-1]; r.font.italic = True
            else: r.text = tok; r.font.italic = italic
            r.font.name = FONT; r.font.size = Pt(size * 1.2 if tok.startswith(("_{", "^{")) else size); r.font.bold = bold; r.font.color.rgb = color
            rPr = r.font._rPr
            for tag in ("a:latin", "a:ea", "a:cs"):
                e = rPr.find(qn(tag))
                if e is None: e = etree.SubElement(rPr, qn(tag))
                e.set("typeface", FONT)

def box(s, kind, x, y, w, h, text="", fill=WHITE, size=8, dash=False, lw=0.6, bold=False, line=True):
    shp = s.shapes.add_shape(kind, Mm(x), Mm(y), Mm(w), Mm(h))
    shp.shadow.inherit = False
    for e in shp._element.iter(qn('a:effectRef')): e.set('idx', '0')
    if fill is None: shp.fill.background()
    else: shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line:
        shp.line.color.rgb = BLACK; shp.line.width = Pt(lw)
        if dash: shp.line.dash_style = 7  # dash
    else: shp.line.fill.background()
    tf = shp.text_frame; tf.margin_left = tf.margin_right = Mm(0.8); tf.margin_top = tf.margin_bottom = Mm(0.4)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    if text: _text(tf, text, size=size, bold=bold)
    return shp

def label(s, x, y, w, h, text, size=8, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = s.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h)); tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = anchor
    _text(tf, text, size=size, bold=bold, align=align, italic=italic); return tb

def arrow(s, x1, y1, x2, y2, lw=0.6, head=True, color=BLACK, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
    c.line.color.rgb = color; c.line.width = Pt(lw)
    for e in c._element.iter(qn('a:effectRef')): e.set('idx', '0')
    if dash: c.line.dash_style = 7
    if head:
        ln = c.line._get_or_add_ln(); te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")
    return c

def poly(s, pts, lw=0.6, head=True):
    """orthogonal polyline from straight segments; arrowhead on the last one"""
    for i in range(len(pts) - 1):
        arrow(s, *pts[i], *pts[i + 1], lw=lw, head=head and i == len(pts) - 2)

def picture(s, path, x, y, w=None, h=None, crop=None):
    pic = s.shapes.add_picture(path, Mm(x), Mm(y), Mm(w) if w else None, Mm(h) if h else None)
    if crop:
        l, t, r, b = crop; pic.crop_left, pic.crop_top, pic.crop_right, pic.crop_bottom = l, t, r, b
    return pic

def circle(s, cx, cy, d, lw=1.0):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Mm(cx - d / 2), Mm(cy - d / 2), Mm(d), Mm(d))
    c.fill.background(); c.line.color.rgb = BLACK; c.line.width = Pt(lw); c.shadow.inherit = False; noshadow(c); return c

def export(p, pptx_path, png_path, dpi=800):
    import datetime
    c = p.core_properties; c.author = "Burak Oner"; c.last_modified_by = "Burak Oner"; c.comments = ""; c.keywords = ""; c.subject = ""; c.category = ""
    c.title = os.path.splitext(os.path.basename(pptx_path))[0]; c.created = c.modified = datetime.datetime.now(); c.revision = 1
    p.save(pptx_path)
    d = os.path.dirname(pptx_path)
    subprocess.run(["soffice", "--headless", "--convert-to", 'pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}', "--outdir", d, pptx_path], check=True, capture_output=True)
    pdf = os.path.splitext(pptx_path)[0] + ".pdf"
    base = os.path.splitext(png_path)[0]
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", pdf, base], check=True)
    return png_path
