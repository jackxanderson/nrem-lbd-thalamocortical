"""Figure 1b (group median spindle density maps) and 1c (standardised group differences)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vstyle import *
from topo import topo
from matplotlib.colors import Normalize, TwoSlopeNorm
import common as E
OUT = E.RESULTS
ids, NR = E.ids, E.ST['NREM']
BAND = [('Slow spindles', NR['slow_DENS']), ('Fast spindles', NR['fast_DENS'])]
GR = [('Controls', 'HC'), ('PD', 'PD'), ('DLB', 'DLB')]
CONT = [('PD', 'HC', 'PD –\ncontrols'), ('DLB', 'HC', 'DLB –\ncontrols'), ('DLB', 'PD', 'DLB – PD')]
DENS = {(l, g): {c: s.reindex(ids.index[ids.Group == g])[c].median() for c in E.CH9} for l, s in BAND for _, g in GR}
dv = [v for k in DENS for v in DENS[k].values() if not np.isnan(v)]
DN = Normalize(vmin=min(dv), vmax=max(dv)); dlev = np.arange(.25, max(dv) + .25, .25)
B = {}
for l, s in BAND:
    rec, ps, keys = {}, [], []
    for tgt, ref, _ in CONT:
        for ch in E.CH9:
            b, lo, hi, p = E.contrast(E.col(s, ch), ref, tgt); rec[(tgt, ref, ch)] = dict(b=b); ps.append(p); keys.append((tgt, ref, ch))
    for k, q in zip(keys, multipletests(ps, method='fdr_bh')[1]): rec[k]['q'] = q
    B[l] = rec
mx = max(abs(v['b']) for r in B.values() for v in r.values())
LIM = 1.5 if mx <= 1.5 else float(np.ceil(mx * 10) / 10)
BN = TwoSlopeNorm(vmin=-LIM, vcenter=0, vmax=LIM); blev = np.arange(-LIM, LIM + .25, .25)
def make(kind):
    fig = plt.figure(figsize=(3.7, 4.55), dpi=300)
    gs = fig.add_gridspec(3, 2, left=.25, right=.97, top=.93, bottom=.19, wspace=.05, hspace=.02)
    for r in range(3):
        for c, (l, s) in enumerate(BAND):
            ax = fig.add_subplot(gs[r, c])
            if kind == 'b':
                im = topo(ax, DENS[(l, GR[r][1])], DN, dlev, dot=5, lw=.9); lab = GR[r][0]
            else:
                tgt, ref, lab = CONT[r]
                vals = {ch: B[l][(tgt, ref, ch)]['b'] for ch in E.CH9}
                sig = {ch for ch in vals if B[l][(tgt, ref, ch)]['q'] < .05}
                im = topo(ax, vals, BN, blev, sig, dot=4, ring=52, lw=.9)
            if r == 0: ax.set_title(l, fontsize=10.5, fontweight='bold', color=INK, pad=4)
            if c == 0: ax.text(-.2, .5, lab, transform=ax.transAxes, rotation=90, va='center', ha='center', fontsize=10, fontweight='bold', color=INK, linespacing=1.1)
    cax = fig.add_axes([.25, .115, .70, .025])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label('Spindle density (per minute)' if kind == 'b' else 'Standardised group difference (β)', fontsize=8.5, color='#52514e', labelpad=4)
    cb.outline.set_edgecolor('#bbbbbb'); cb.ax.tick_params(labelsize=7.5, length=2.5, color='#9a9893', labelcolor='#52514e')
    if kind == 'c':
        t = np.arange(-1.5, 1.51, .5); cb.set_ticks(t); cb.set_ticklabels([f'{x:.1f}'.replace('-', '−') for x in t])
    fig.savefig(OUT + f'fig1_{kind}.png', dpi=300, facecolor='white'); plt.close(fig)
make('b'); make('c')
print('density range', round(min(dv), 2), round(max(dv), 2), 'beta max', round(mx, 2))
for l in B:
    for tgt, ref, _ in CONT:
        print(l, tgt, ref, [ch for ch in E.CH9 if B[l][(tgt, ref, ch)]['q'] < .05])
