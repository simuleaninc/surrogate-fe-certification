"""FE-image figures as PowerPoint slides. Abaqus/CAE renders are only cropped; arrows, markers and letters are
separate PowerPoint objects placed at the projected positions of model nodes (parallel camera of the render)."""
import sys, os, json, numpy as np
sys.path.insert(0, "./")
from pptfig import *
from PIL import Image
R = ".//rb"; O = ".//ppt/"; C = O + "crops"; os.makedirs(C, exist_ok=True)
def bbox(name, pad=0):
    a = np.array(Image.open(os.path.join(R, name)).convert("L")) < 250
    ys, xs = np.where(a.any(1))[0], np.where(a.any(0))[0]
    return (max(xs[0] - pad, 0), max(ys[0] - pad, 0), min(xs[-1] + pad, a.shape[1]), min(ys[-1] + pad, a.shape[0]))
def crop(name, box, out):
    c = Image.open(os.path.join(R, name)).convert("RGB").crop(tuple(int(v) for v in box)); p = os.path.join(C, out); c.save(p); return p, c.size
def letter(s, x, y, t): label(s, x, y - 4.2, 8, 4, "(%s)" % t, bold=True)
class Cam:
    """pixel position of a model point in a 2400 x 1800 render"""
    def __init__(self, f, w=2400, h=1800):
        c = json.load(open(os.path.join(R, f))); v = np.array(c["vec"]); up = np.array(c["upv"], float); up -= up.dot(v) * v; up /= np.linalg.norm(up)
        self.up, self.right, self.T, self.k, self.ky, self.w, self.h = up, np.cross(up, v), np.array(c["tgt"]), w / c["width"], h / c["height"], w, h
    def __call__(self, q): d = np.asarray(q, float) - self.T; return np.array([self.w / 2 + d.dot(self.right) * self.k, self.h / 2 - d.dot(self.up) * self.ky])
def out(p, n, dpi=1000): export(p, O + n + ".pptx", O + n + ".png", dpi=dpi)

# ------------------------------------------------ example designs, one class per column ------------------------------------------------
D = [["102_79", "102_38", "10_30"], ["101_86", "107_147", "101_78"]]; K99 = {"102_79": 0.53, "101_86": 0.64, "102_38": 0.68, "107_147": 0.68, "10_30": 0.95, "101_78": 0.97}
bb = np.array([bbox("geom_%s.png" % d) for row in D for d in row]); W = (bb[:, 2] - bb[:, 0]).max() + 12; H = (bb[:, 3] - bb[:, 1]).max() + 12
w = 53.5; h = w * H / W; p, s = new(170, 2 * (h + 9.5) + 0.5)
for r_, row in enumerate(D):
    for c_, d in enumerate(row):
        b = bbox("geom_%s.png" % d); cx = (b[0] + b[2]) / 2; bx = (cx - W / 2, b[3] + 6 - H, cx + W / 2, b[3] + 6)
        path, sz = crop("geom_%s.png" % d, bx, "geom_%s.png" % d); x, y = 0.8 + c_ * 57.4, 4.5 + r_ * (h + 9.5)
        picture(s, path, x, y, w, h); letter(s, x, y + 0.3, "abcdef"[3 * r_ + c_])
        label(s, x, y + h + 0.3, w, 4, "*k*_{99} = %.2f mm^{\u22121}" % K99[d], align=PP_ALIGN.CENTER)
out(p, "Fig_designs")

def colorbar(s, name, vals, x, y, wbar, hbar):
    """Abaqus color bar cropped from the legend; the numbers are set as text."""
    path, sz = crop(name, (131, 123, 259, 126 + 86 * (len(vals) - 1)), "bar_" + name); picture(s, path, x, y, wbar, hbar)
    for i, v in enumerate(vals): label(s, x + wbar + 1.2, y + hbar * i / (len(vals) - 1) - 2, 12, 4, "{:,}".format(v), anchor=MSO_ANCHOR.MIDDLE)

# ------------------------------------------------ coupling singularity ------------------------------------------------
cam = Cam("camera_geom_10_30.json"); low = Cam("camera_below.json"); zm = Cam("camera_zoom_L0.json")
RP = np.array([-19.8824, -73.05, 46.72419]); PEAK = np.array([0.501404523849487, -1.97508001327515, 0.300000])
BOLTS = [[1.262417, -147.539, 5.1335], [40.36466, -146.702, 5.1335], [1.296092, 3.04238, 5.1335], [53.87648, 4.491021, 5.1335]]
PW, PH = 74.0, 55.5; XL, XR, YT, YB = 0.8, 77.5, 4.8, 66.0
p, s = new(170, 122.5)
# (a) loads and supports on the same render as Fig. 2
b = bbox("geom_10_30.png"); s_a = 0.0318; L = 50.0
path, sz = crop("geom_10_30.png", (b[0] - 6, b[1] - 6, b[2] + 6, b[3] + 6), "model.png"); wa, ha = sz[0] * s_a, sz[1] * s_a
xa, ya = XL + (PW - wa) / 2 + 3, YT + PH - ha; picture(s, path, xa, ya, wa, ha)
mm = lambda q: (xa + (cam(q)[0] - b[0] + 6) * s_a, ya + (cam(q)[1] - b[1] + 6) * s_a)
c0 = mm(RP)
for vec, lab in [((0, 0, 1), "V"), ((-1, 0, 0), "H"), ((-0.669, 0, 0.743), "D")]:
    c1 = mm(RP + L * np.array(vec)); arrow(s, c0[0], c0[1], c1[0], c1[1], lw=1.0); d = np.array(c1) - np.array(c0); d /= np.linalg.norm(d)
    label(s, c1[0] + 2.6 * d[0] - 2, c1[1] + 2.6 * d[1] - 2, 4, 4, lab, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Mm(c0[0] - 0.7), Mm(c0[1] - 0.7), Mm(1.4), Mm(1.4)); dot.fill.solid(); dot.fill.fore_color.rgb = BLACK; dot.line.fill.background(); noshadow(dot)
# torsion: moment about the vertical (+z) axis through the load point, drawn as a circle of 11 mm radius around that axis
th = np.radians(np.linspace(-150, 150, 61) + 218); pts = [mm(RP + [11 * np.cos(q), 11 * np.sin(q), 0.62 * L]) for q in th]
fb = s.shapes.build_freeform(Mm(pts[0][0]), Mm(pts[0][1]), scale=1.0); fb.add_line_segments([(Mm(q[0]), Mm(q[1])) for q in pts[1:]], close=False)
arc = fb.convert_to_shape(); arc.fill.background(); arc.line.color.rgb = BLACK; arc.line.width = Pt(0.9); noshadow(arc)
ln = arc.line._get_or_add_ln(); te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")
xr = max(q[0] for q in pts); yr = np.mean([q[1] for q in pts]); label(s, xr + 1.0, yr - 2, 4, 4, "T", anchor=MSO_ANCHOR.MIDDLE)
for jb, q in enumerate(BOLTS):
    q = np.array(mm(q)) + ([2.5, -2.0] if jb == 2 else [0, 0]); tri = s.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Mm(q[0] - 1.3), Mm(q[1] + 0.2), Mm(2.6), Mm(2.3))
    tri.fill.solid(); tri.fill.fore_color.rgb = BLACK; tri.line.color.rgb = WHITE; tri.line.width = Pt(0.4); noshadow(tri)
letter(s, XL, YT, "a")
# (b) dataset mesh seen from below, square = field of (c, d)
b = bbox("below1600_L0_noedge.png"); hb = b[3] - b[1] + 12; sb = PH / hb
path, sz = crop("below1600_L0_noedge.png", (b[0] - 6, b[1] - 6, b[2] + 6, b[3] + 6), "below.png"); wb = sz[0] * sb
xb, yb = XR + (PW - wb) / 2, YT; picture(s, path, xb, yb, wb, sz[1] * sb)
FW = 34.0 * 0.62; zc = low(PEAK); half = FW / 2 * low.k; q0 = (xb + (zc[0] - half + 0.11 * half - b[0] + 6) * sb, yb + (zc[1] - half * PH / PW - b[1] + 6) * sb)
box(s, MSO_SHAPE.RECTANGLE, q0[0], q0[1], 2 * half * sb, 2 * half * sb * PH / PW, fill=None, lw=1.0); label(s, q0[0] - 9.8, q0[1] + 2 * half * sb * PH / PW - 0.6, 9, 4, "(c, d)", align=PP_ALIGN.RIGHT)
letter(s, XR, YT, "b")
# (c, d) detail, identical camera and field
P1 = np.array(json.load(open(".//rb/contour_L1_info.json"))["peak_xyz"]); hw = FW / 2 * zm.k; dq = zm(P1) - zm(PEAK); D1 = dq / (2 * hw) * PW; print("h/2 peak offset mm", D1); SH = 0.055; zbox = (1200 - hw + 2 * SH * hw, 900 - hw * PH / PW, 1200 + hw + 2 * SH * hw, 900 + hw * PH / PW)
PK = {"c": "1,567 MPa", "d": "1,966 MPa"}
for t, x, lt, ox, oy in [("L0", XL, "c", 0, 0), ("L1", XR, "d", *D1)]:
    path, sz = crop("zoom1600_%s_semi.png" % t, zbox, "zoom_%s.png" % t); picture(s, path, x, YB, PW, PH)
    box(s, MSO_SHAPE.RECTANGLE, x, YB, PW, PH, fill=None, lw=0.5); circle(s, x + PW / 2 + ox - SH * PW, YB + PH / 2 + oy, 7.0, lw=1.0); letter(s, x, YB, lt); label(s, x + PW * 0.52 + ox, YB + PH / 2 + oy - 2.4, 15, 4, PK[lt], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
colorbar(s, "legend1600_L1.png", [1966] + list(range(1600, -1, -160)), 154.3, YB + 6.5, 4.5, 41.0); label(s, 154.3, YB - 0.2, 14, 4, "MPa")
out(p, "Fig_coupling")

# ------------------------------------------------ concave crease ------------------------------------------------
w, h = 49.2, 38.0; p, s = new(170, 43.3); FWc = 11.2; cc = Cam("camera_creaseD_L0.json"); hw = FWc / 2 * cc.k; bx = (1200 - hw, 900 - hw * h / w, 1200 + hw, 900 + hw * h / w)
for k, t in enumerate(["L0", "L1", "L2"]):
    path, sz = crop("creaseD_%s_flat.png" % t, bx, "crease_%s.png" % t); x = 0.8 + k * 51.4; picture(s, path, x, 4.8, w, h)
    box(s, MSO_SHAPE.RECTANGLE, x, 4.8, w, h, fill=None, lw=0.5); circle(s, x + w / 2, 4.8 + h / 2, 5.0, lw=1.0); letter(s, x, 4.8, "abc"[k]); box(s, MSO_SHAPE.RECTANGLE, x + w / 2 - 7, 4.8 + h / 2 - 8.6, 14, 4.2, ["306 MPa", "354 MPa", "411 MPa"][k], lw=0.4)
colorbar(s, "legend450_L2.png", list(range(450, -1, -45)), 156.0, 11.0, 4.0, 30.5); label(s, 156.0, 4.6, 13, 4, "MPa")
out(p, "Fig_crease")
print("ok")
