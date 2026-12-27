"""Figure 3e (whole thalamus vs frontal and central fast spindle density, by diagnosis) and Figure 4b (mean cortical thickness
vs slow spindle density and coupling strength), with annotations taken from
the same models as Supplementary Tables S33, S34 and S37."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis'))
import io, contextlib, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import common as E, tables_mri as A    # annotations come from the S33, S34 and S37 models
plt.rcParams.update({'font.family': 'Liberation Sans', 'axes.edgecolor': '#2b2b2b', 'axes.linewidth': 1.1,
                     'xtick.color': '#111111', 'ytick.color': '#111111'})
COL = {'PD': '#c2912f', 'DLB': '#b05c78'}; INK = '#111111'
NR, P, num = E.NR, A.PAT, E.num
res = A.T
pf = lambda s: s.replace('0.', '.', 1) if not s.startswith('<') else '< ' + s[1:].replace('0.', '.', 1)

# ------------------------------------------------------------------ Fig 3e: whole thalamus vs fast spindle density, frontal (top) and central (bottom)
fig, axes = plt.subplots(2, 1, figsize=(1185 / 300, 2046 / 300), dpi=300)
X = num(P.fs8_total_whole) / 1000
for ax, (rg, tab, lab, top) in zip(axes, [('frontal', 'S33', 'Fast spindle density\nfrontal (per minute)', None),
                                           ('central', 'S33', 'Fast spindle density\ncentral (per minute)', None)]):
    band = 'fast'
    y = A.reg(NR[f'{band}_DENS'], rg)
    d = pd.DataFrame({'x': X, 'y': y, 'G': P.Group}).dropna()
    for g in ('PD', 'DLB'):
        s = d[d.G == g]
        ax.scatter(s.x, s.y, s=30, fc=COL[g], ec='#1a1a1a', lw=.6, zorder=3, label=g)
        k = np.polyfit(s.x, s.y, 1); xs = np.array([s.x.min(), s.x.max()])
        ax.plot(xs, np.polyval(k, xs), color=COL[g], lw=2.2, zorder=2)
    row = res[tab][('Fast spindle density, frontal (F3+F4)' if rg == 'frontal' else 'Fast spindle density, central (C3+C4)', 'Whole thalamus, total')]
    def bp(cell):
        b, p = cell.split(' ('); p = p.rstrip(')')
        return b, ('p < ' + p[1:].replace('0.', '.', 1)) if p.startswith('<') else 'p = ' + p.replace('0.', '.', 1)
    (bpd, ppd), (bdl, pdl) = bp(row[3]), bp(row[4])
    ax.text(.04, .97, f'PD  β = {bpd}, {ppd}\nDLB β = {bdl}, {pdl}', transform=ax.transAxes, va='top', ha='left',
            fontsize=10.5, color=INK, linespacing=1.45)
    ax.set_ylabel(lab, fontsize=11, color=INK, linespacing=1.25)
    ax.set_xlabel('Whole thalamic volume (cm³)', fontsize=11, color=INK, labelpad=3)
    ax.set_ylim(0, max(d.y.max() * 1.4, 1) if top is None else max(top, d.y.max() * 1.4))
    ax.set_xticks(np.arange(12, 17.1, 1)); ax.set_xlim(11.9, 17.3); ax.tick_params(labelsize=8.5, length=4, width=1)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0].legend(loc='upper right', frameon=False, fontsize=11, handletextpad=.4, borderaxespad=.1)
fig.suptitle('Whole thalamus', fontsize=15, fontweight='bold', color=INK, y=.985)
fig.tight_layout(rect=[0, 0, 1, .955], h_pad=3.2)
fig.savefig(E.RESULTS + 'fig3e_whole_thalamus.png', dpi=300, facecolor='white'); plt.close(fig)

# ------------------------------------------------------------------ Fig 4b
keep = A.CTX
S = P[P.index.isin(keep)]; TH = num(S.thick_mean)
ROWS = [('Slow spindle density\n(per minute)', 'slow_DENS', 'Slow spindle density'),
        ('Slow spindle coupling\nstrength (MRL z)', 'slow_COUPL_MAG_Z', 'Slow spindle coupling strength'),
        ('Fast spindle coupling\nstrength (MRL z)', 'fast_COUPL_MAG_Z', 'Fast spindle coupling strength')]
fig, axes = plt.subplots(3, 2, figsize=(1710 / 300, 2280 / 300), dpi=300, sharex=True)
for ri, (ylab, src, key) in enumerate(ROWS):
    for ci, rg in enumerate(('frontal', 'central')):
        ax = axes[ri, ci]
        y = NR[src].reindex(S.index)[E.REGION[rg]].mean(axis=1)
        d = pd.DataFrame({'x': TH, 'y': y, 'G': S.Group}).dropna()
        for g in ('PD', 'DLB'):
            s = d[d.G == g]; ax.scatter(s.x, s.y, s=26, fc=COL[g], ec='#1a1a1a', lw=.6, zorder=3)
        k = np.polyfit(d.x, d.y, 1); xs = np.array([d.x.min(), d.x.max()])
        ax.plot(xs, np.polyval(k, xs), color='#1a1a1a', lw=1.9, zorder=4)
        r = res['S37'][(f'{key}, {rg} ({"+".join(E.REGION[rg])})', 'Mean cortical thickness')]
        b, q = r[0].split(' (')[0], r[2]; sig = float(q.replace('<', '')) < .05
        qs = ('pFDR < ' + q[1:].replace('0.', '.', 1)) if q.startswith('<') else 'pFDR = ' + q.replace('0.', '.', 1)
        ax.text(.04, .96, f'β = {float(b.replace('−', '-')):+.2f}, {qs}', transform=ax.transAxes, va='top', ha='left', fontsize=10.5,
                color=INK if sig else '#8a8a8a', fontweight='bold' if sig else 'normal')
        lo, hi = d.y.min(), d.y.max(); ax.set_ylim(min(0, lo) - (hi - lo) * .05 if lo < 0 else lo - (hi - lo) * .05, hi + (hi - lo) * .28)
        ax.tick_params(labelsize=8.5, length=4, width=1)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
        if ri == 0: ax.set_title(rg.capitalize(), fontsize=15, fontweight='bold', color=INK, pad=12)
        if ci == 0: ax.set_ylabel(ylab, fontsize=11, color=INK, linespacing=1.2)
fig.supxlabel('Mean cortical thickness (mm)', fontsize=11, color=INK, y=.055)
h = [Line2D([], [], marker='o', ms=7, mfc=COL[g], mec='#1a1a1a', ls='none', label=g) for g in ('PD', 'DLB')]
fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(.55, .0), columnspacing=2.5)
fig.tight_layout(rect=[0, .07, 1, 1], h_pad=2.2, w_pad=1.6)
fig.savefig(E.RESULTS + 'fig4b_thickness_scatter.png', dpi=300, facecolor='white'); plt.close(fig)
