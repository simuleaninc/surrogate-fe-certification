import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import figstyle as fs
fig, ax = plt.subplots(figsize=(fs.W2, 72*fs.MM))
ax.set_xlim(0, 190); ax.set_ylim(0, 72); ax.axis('off')
def box(x, y, w, h, t, fill='white', ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fill, ec='black', lw=0.7, ls=ls))
    ax.text(x+w/2, y+h/2, t, ha='center', va='center', fontsize=7, linespacing=1.25)
def arr(x0, y0, x1, y1, t=None, off=(0, 1.6)):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color='black', mutation_scale=7))
    if t: ax.text((x0+x1)/2+off[0], (y0+y1)/2+off[1], t, ha='center', va='bottom', fontsize=6.2)
# top row: offline calibration
box(2, 50, 30, 16, 'Design $x$\n(geometry,\nload case $\\ell$)')
box(42, 50, 32, 16, 'Surrogate\n$\\hat y(x,\\ell)$\n(peak stress)')
box(84, 50, 44, 16, 'Calibration set\n$s_i=\\log y_i-\\log\\hat y_i$\nper class $c$ ($\\ell\\times K_t$ class)')
box(138, 50, 50, 16, 'Safety factor\n$\\gamma_{AI,c}=\\exp(q_{c,1-\\alpha})$\n$\\underline{\\gamma}_{c}=\\exp(q_{c,\\alpha})$')
arr(32, 58, 42, 58); arr(74, 58, 84, 58); arr(128, 58, 138, 58)
box(84, 30, 44, 12, 'FE labels $y_i$\n(credibility: validation,\nmesh study)', fill='0.92', ls='--')
arr(106, 42, 106, 50)
# bottom row: decision
box(42, 4, 40, 18, 'Certified pass\n$\\gamma_{AI,c}\\,\\hat y\\leq S_{\\mathrm{allow}}$')
box(92, 4, 40, 18, 'Defer to FEA\n(otherwise)', fill='0.92')
box(142, 4, 46, 18, 'Certified fail\n$\\underline{\\gamma}_{c}\\,\\hat y> S_{\\mathrm{allow}}$')
ax.plot([163, 163], [50, 27], color='black', lw=0.7)
ax.plot([62, 165], [27, 27], color='black', lw=0.7)
for xx in (62, 112, 165): arr(xx, 27, xx, 22)
ax.text(2, 36, 'Guarantee (exchangeable data):\n$P(y>\\gamma_{AI,c}\\,\\hat y\\mid c)\\leq\\alpha$\n$\\Rightarrow P(\\mathrm{pass}\\wedge y>S_{\\mathrm{allow}}\\mid c)\\leq\\alpha$', fontsize=6.4, va='center')
fs.save(fig, 'figs/Figure_1_workflow')
