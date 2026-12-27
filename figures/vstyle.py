"""Shared plotting style: colours, violins, brackets."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
plt.rcParams.update({'font.family': 'Liberation Sans', 'axes.edgecolor': '#1a1a1a', 'axes.linewidth': 1.0,
                     'xtick.color': '#1a1a1a', 'ytick.color': '#1a1a1a', 'figure.facecolor': 'white',
                     'axes.facecolor': 'white', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans'})
INK = EDGE = '#1a1a1a'
FILL = {'HC': '#4a7fb5', 'PD': '#c2912f', 'DLB': '#b05c78'}
GRPS = ['HC', 'PD', 'DLB']; GLAB = {'HC': 'Controls', 'PD': 'PD', 'DLB': 'DLB'}

def violin(ax, x, v, g, width=.80, bw=.28, lw=1.3, ms=(11, 14)):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 3: return
    ys = np.linspace(v.min(), v.max(), 400); d = gaussian_kde(v, bw_method=bw)(ys); d = d / d.max() * (width / 2)
    ax.fill_betweenx(ys, x - d, x + d, facecolor=FILL[g], edgecolor=EDGE, lw=lw, zorder=3, joinstyle='round')
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    for y in (q1, q3):
        w = np.interp(y, ys, d); ax.plot([x - w, x + w], [y, y], color=EDGE, lw=lw, zorder=5, solid_capstyle='butt')
    ax.plot(x, v.mean(), marker='D', ms=ms[0], mfc='#f3c740', mec=EDGE, mew=1.1, zorder=7, ls='none')
    ax.plot(x, med, marker=(6, 2, 0), ms=ms[1], color=EDGE, mew=1.9, zorder=8, ls='none')

def pstr(p):
    return 'p < .001' if p < .001 else f'p = {p:.3f}'.replace('0.', '.', 1)

def bracket(ax, i, j, y, tick, txt, fs=11):
    ax.plot([i, i, j, j], [y - tick, y, y, y - tick], color=EDGE, lw=1.0, clip_on=False)
    ax.text((i + j) / 2, y + tick * .3, txt, ha='center', va='bottom', fontsize=fs, color=INK, clip_on=False)
