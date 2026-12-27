"""Figure 1 d,e: C3 density violins (brackets: pairwise contrasts surviving FDR across the 27 contrasts, as in Supplementary Table S2) and sensitivity forest."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vstyle import *
import common as E, forest_data as FD
from matplotlib.lines import Line2D
OUT = E.RESULTS
ids, NR = E.ids, E.ST['NREM']

def qtab(v):
    ps = [(ch, r, t, E.contrast(E.col(NR[v], ch), r, t)[3]) for ch in E.CH9 for r, t in E.CONTR]
    q = multipletests([x[3] for x in ps], method='fdr_bh')[1]
    om = multipletests([E.omni(E.col(NR[v], ch)) for ch in E.CH9], method='fdr_bh')[1]
    oq = dict(zip(E.CH9, om))
    return {(r, t): qq for (ch, r, t, _), qq in zip(ps, q) if ch == 'C3'}, oq['C3']

fig = plt.figure(figsize=(12.2, 4.25), dpi=300)
axs = [fig.add_axes([.058, .155, .152, .66]), fig.add_axes([.263, .155, .152, .66])]
for ax, (v, title) in zip(axs, [('slow_DENS', 'Slow spindles\nC3'), ('fast_DENS', 'Fast spindles\nC3')]):
    data = {g: NR[v]['C3'].reindex(ids.index[ids.Group == g]).dropna() for g in GRPS}
    for i, g in enumerate(GRPS): violin(ax, i, data[g], g, width=.8, lw=1.1, ms=(8, 10))
    hi = max(x.max() for x in data.values()); lo = 0; span = hi - lo
    qs, oq = qtab(v)
    step, tick = span * .085, span * .016
    sig = [(r, t) for (r, t) in [('HC', 'PD'), ('PD', 'DLB'), ('HC', 'DLB')] if qs[(r, t)] < .05 and oq < .05]
    # adjacent pairs on one row, the long bracket above
    pos = {'HC': 0, 'PD': 1, 'DLB': 2}; top = hi
    short = [p for p in sig if p != ('HC', 'DLB')]
    y1 = hi + step * .9
    for (r, t) in short:
        a, b = pos[r], pos[t]; a, b = (a + .05, b - .05) if len(short) == 2 else (a, b)
        bracket(ax, a, b, y1, tick, pstr(qs[(r, t)]), fs=8.5); top = y1
    if ('HC', 'DLB') in sig:
        y2 = (y1 + step * 1.25) if short else y1
        bracket(ax, 0, 2, y2, tick, pstr(qs[('HC', 'DLB')]), fs=8.5); top = y2
    ax.set_ylim(0, top + span * .1)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels([GLAB[g] for g in GRPS], fontsize=9)
    ax.tick_params(axis='x', length=4); ax.tick_params(axis='y', labelsize=8.5, length=3)
    ax.spines[['top', 'right']].set_visible(False); ax.set_xlim(-.6, 2.6)
    ax.set_title(title, fontsize=10.5, fontweight='bold', color=INK, pad=6)
axs[0].set_ylabel('Spindle density (per minute)', fontsize=9.5)

# ---------------- forest
D = FD.compute_sig(FD.compute())
CC = {('HC', 'PD'): ('#c2912f', 'o', True), ('HC', 'DLB'): ('#b05c78', 'o', True), ('PD', 'DLB'): ('#b05c78', 'o', False)}
OFF = {('HC', 'PD'): -.25, ('HC', 'DLB'): 0, ('PD', 'DLB'): .25}
fax = [fig.add_axes([.605, .155, .17, .66]), fig.add_axes([.81, .155, .17, .66])]
for ax, (cls, title) in zip(fax, [('slow', 'Slow spindles\nfrontal (F3 + F4)'), ('fast', 'Fast spindles\ncentral (C3 + C4)')]):
    d = D[D.cls == cls]
    ax.axhspan(-.5, .5, color='#f2f2f2', zorder=0)
    for i, r in enumerate(FD.ROWS):
        for k, (col_, mk, filled) in CC.items():
            x = d[(d.row == r) & (d.ref == k[0]) & (d.tgt == k[1])].iloc[0]
            c = col_ if x.sig_tab else '#b8b8b8'; y = i + OFF[k]
            ax.plot([x.lo, x.hi], [y, y], color=c, lw=1.2, zorder=2)
            ax.plot(x.b, y, marker=mk, ms=5, mfc=c if filled else 'white', mec=c, mew=1.1, zorder=3, ls='none')
    ax.axvline(0, color=INK, lw=.9, zorder=1)
    ax.set_ylim(len(FD.ROWS) - .5, -.5); ax.set_xlim(-2.6, 1.0); ax.set_xticks([-2, -1, 0])
    ax.set_xticklabels(['−2', '−1', '0'], fontsize=8.5)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.set_yticks([])
    ax.set_title(title, fontsize=10.5, fontweight='bold', color=INK, pad=6)
fax[0].set_yticks(range(len(FD.ROWS))); fax[0].set_yticklabels(FD.ROWS, fontsize=9); fax[0].tick_params(axis='y', length=0, pad=6)
fig.text(.795, .03, 'Standardised difference (β, 95% CI)', ha='center', fontsize=9.5)
fig.text(.98, .905, 'Grey: not significant after FDR correction', ha='right', fontsize=8.5, color='#8a8a8a')
h = [Line2D([], [], color='#c2912f', marker='o', ms=5, label='PD vs controls'),
     Line2D([], [], color='#b05c78', marker='o', ms=5, label='DLB vs controls'),
     Line2D([], [], color='#b05c78', marker='o', ms=5, mfc='white', label='DLB vs PD')]
fig.legend(handles=h, loc='upper center', bbox_to_anchor=(.795, 1.0), ncol=3, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.2)
fig.savefig(OUT + 'fig1_de.png', dpi=300, facecolor='white')
D.to_csv(OUT + 'fig1e_forest_values.csv', index=False)
print('saved')
