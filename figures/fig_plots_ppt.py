import sys; sys.path.insert(0, "./")
from pptfig import *
from PIL import Image
P = ".//panels"; O = ".//ppt/"
def put(s, name, x, y, wmm):
    im = Image.open("%s/%s.png" % (P, name)); h = wmm * im.size[1] / im.size[0]
    picture(s, "%s/%s.png" % (P, name), x, y, wmm, h); return h
def letter(s, x, y, t): label(s, x, y - 4.0, 8, 4, "(%s)" % t, bold=True)
def out(p, n): export(p, O + n + ".pptx", O + n + ".png", dpi=1000)
p, s = new(140, 68); put(s, "parity_raw", 0.5, 4.5, 69); put(s, "parity_far6", 70.5, 4.5, 69); letter(s, 0.5, 4.5, "a"); letter(s, 70.5, 4.5, "b"); out(p, "Fig_parity")
p, s = new(170, 142); put(s, "auto_legend", 1, 0, 168)
for k, n in enumerate(["auto_pointnet", "auto_gboost", "fpass_pointnet", "fpass_gboost"]):
    x, y = 0.5 + (k % 2) * 85, 16 + (k // 2) * 65; put(s, n, x, y, 84); letter(s, x, y, "abcd"[k])
out(p, "Fig_auto")
p, s = new(170, 67); put(s, "shift_cov", 0.5, 4.5, 84); put(s, "shift_auto", 85.5, 4.5, 84); letter(s, 0.5, 4.5, "a"); letter(s, 85.5, 4.5, "b"); out(p, "Fig_shift")
import os
if os.path.exists(P + "/crease_growth.png"):
    p, s = new(170, 71); put(s, "refinement", 0.5, 4.5, 88); put(s, "crease_growth", 89.5, 4.5, 80); letter(s, 0.5, 4.5, "a"); letter(s, 89.5, 4.5, "b"); out(p, "Fig_refinement")
print("ok")
