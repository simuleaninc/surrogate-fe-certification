# ---------------- label refinement (two panels, 88 and 80 mm) ----------------
t = pd.read_csv(os.path.join(A5, "random_sample", "v6_table.csv")); LCS = ["VER", "HOR", "DIA", "TOR"]
SA = [("x", "black", 0.8, 3.4, "Raw label, $h$/2"), ("v", "white", 0.6, 3.6, "Far-field label, $h$/2"), ("v", "0.55", 0.6, 3.6, "Far-field label, local $h$/4")]
fig = plt.figure(figsize=(88 * MM, 66 * MM)); ax = fig.add_axes([0.13, 0.14, 0.85, 0.83]); rng = np.random.default_rng(0)
for i, L in enumerate(LCS):
    d = t[(t.lc == L) & (t["sample"] == 1)]
    for q, (dx, y) in enumerate([(-0.25, d.raw_L1 / d.raw_L0), (0, d.far_L1 / d.far_L0), (0.25, d.far_L2 / d.far_L0)]):
        mk, fc, ew, ms, _ = SA[q]; ax.plot(i + dx + rng.uniform(-0.075, 0.075, len(d)), y, mk, mfc=fc, mec="black", mew=ew, ms=ms, ls="none")
for mk, fc, ew, ms, lab in SA: ax.plot([], [], mk, mfc=fc, mec="black", mew=ew, ms=ms, ls="none", label=lab)
ax.axhline(1, color="black", lw=0.5, ls="--")
ax.yaxis.set_major_locator(mt.MultipleLocator(0.2)); ax.yaxis.set_minor_locator(mt.MultipleLocator(0.1)); ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%.1f"))
ax.set_xticks(range(4)); ax.set_xticklabels([LCN[l.lower()[:3]] for l in LCS]); ax.xaxis.set_minor_locator(mt.NullLocator())
ax.set_xlabel("Load case"); ax.set_ylabel("Ratio to the peak on the dataset mesh")
ax.set_xlim(-0.55, 3.55); ax.set_ylim(0.95, 2.25); leg(ax, loc="upper right", borderaxespad=0.5, handletextpad=0.3, labelspacing=0.3)
save(fig, "refinement")
k = pd.DataFrame(json.load(open(os.path.join(A5, "random_sample", "kink_v6.json")))); m = t[t["sample"] == 1].merge(k, on=["design", "lc"])
gf = os.path.join(A5, "random_sample", "growth_v6.csv")
if os.path.exists(gf): m = m.merge(pd.read_csv(gf), on=["design", "lc"]); m["g"] = 100 * (m.at_L2 / m.at_L1 - 1)
else: m["g"] = 100 * (m.far_L2 / m.far_L1 - 1); print("WARNING growth peak to peak")
MK = {"ver": ("o", "black"), "hor": ("s", "white"), "dia": ("^", "0.55"), "tor": ("D", "white")}
fig = plt.figure(figsize=(80 * MM, 66 * MM)); ax = fig.add_axes([0.15, 0.14, 0.82, 0.83])
from scipy.optimize import brentq
def growth(turn):
    w = np.radians(180 + turn); return 100 * (2 ** (1 - brentq(lambda l: np.sin(l * w) + l * np.sin(w), 0.4, 0.99999)) - 1)
xx = np.linspace(1, 125, 125); ax.axvline(10, color="0.45", lw=0.6, ls=(0, (1, 1.5)))
for L in ["TOR", "DIA", "HOR", "VER"]:
    d = m[m.lc == L]; mk, fc = MK[L.lower()]; ax.plot(d["kink0.4"], d.g, mk, mfc=fc, mec="black", mew=0.4, ms=2.6, ls="none", zorder=3)
for L in LCS: mk, fc = MK[L.lower()]; ax.plot([], [], mk, mfc=fc, mec="black", mew=0.5, ms=2.9, ls="none", label=LCN[L.lower()])
ax.plot(np.r_[0, xx], np.r_[0, [growth(x) for x in xx]], "--", color="black", lw=0.8, dashes=(6, 2), label="Re-entrant corner, theory")
ax.set_xlabel("Concave angle at the $h$/4 peak (°)"); ax.set_ylabel(r"Stress increase from $h$/2 to $h$/4 (%)")
ax.set_xlim(-3, 125); ax.xaxis.set_major_locator(mt.MultipleLocator(20)); ax.xaxis.set_minor_locator(mt.MultipleLocator(10))
hi = 10 * np.ceil(m.g.max() / 10) + 5; ax.set_ylim(-3, max(45, hi)); ax.yaxis.set_major_locator(mt.MultipleLocator(10)); ax.yaxis.set_minor_locator(mt.MultipleLocator(5))
leg(ax, loc="lower right", bbox_to_anchor=(1, 0.07), borderaxespad=0.5, handletextpad=0.4, labelspacing=0.3); save(fig, "crease_growth")

