"""Supplementary Fig S1: detector centre frequency (controls only)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vstyle import *
import common as E
OUT = E.RESULTS
ids, NR = E.ids, E.ST['NREM']; HC = ids.index[ids.Group == 'HC']
REG = [('Frontal', ['F3', 'FZ', 'F4'], '#383838'), ('Central', ['C3', 'CZ', 'C4'], '#8c8c8c'), ('Occipital', ['O1', 'O2'], '#d4d4d4')]
FCS = [11.0, 12.0, 13.5, 15.0, 16.0]
fc = E.load('fc1216_NREM_spindles.tsv')
def piv(f, v):
    if f in (12.0, 16.0):
        t = fc[fc.F == f].pivot_table(index='ID', columns='CH', values='DENS' if v == 'DENS' else 'COUPL_ANGLE')
        return E.qcmask(t)
    return NR[{11.0: 'slow', 13.5: 'mid', 15.0: 'fast'}[f] + '_' + ('DENS' if v == 'DENS' else 'COUPL_ANGLE')]
ev = pd.read_csv(E.LUNA + 'cplN_events_slim.tsv', sep='\t', low_memory=False, usecols=['ID', 'CH', 'F', 'FRQ']); ev['ID'] = ev.ID.astype(str)
ev = ev[ev.ID.isin(HC) & ev.CH.isin(['F3', 'FZ', 'F4', 'C3', 'CZ', 'C4'])]
if True:
    k = pd.MultiIndex.from_arrays([ev.ID, ev.CH]); ev = ev[~k.isin(list(E.EXCLUDE))]
fig = plt.figure(figsize=(9.0, 3.45), dpi=300)
ax = fig.add_axes([.075, .2, .245, .66])
bins = np.arange(8, 18.01, .25)
for f, lab, c in [(11.0, 'Slow (11 Hz)', '#5aa39a'), (15.0, 'Fast (15 Hz)', '#e3a35e')]:
    v = ev[ev.F == f].FRQ
    ax.hist(v, bins=bins, weights=np.full(len(v), 1e-3), color=c, alpha=.85, edgecolor=c, lw=.5, label=lab)
ax.set_xlim(8, 18); ax.set_xlabel('Observed spindle frequency (Hz)', fontsize=9); ax.set_ylabel('Spindles detected (thousands)', fontsize=9)
ax.legend(frameon=False, fontsize=8.5, loc='upper right'); ax.tick_params(labelsize=8); ax.spines[['top', 'right']].set_visible(False)
ax = fig.add_axes([.405, .2, .245, .66]); w = .27; x = np.arange(len(FCS)); RES = {}
for i, (rn, chs, c) in enumerate(REG):
    vals = [piv(f, 'DENS').reindex(HC)[chs].mean(axis=1) for f in FCS]
    m = [v.mean() for v in vals]; se = [v.sem() for v in vals]; RES[rn] = m
    ax.bar(x + (i - 1) * w, m, width=w, yerr=se, capsize=2, color=c, edgecolor='#2b2b2b', lw=.6, error_kw=dict(lw=.8), label=rn, zorder=1)
    rng = np.random.default_rng(i)            # individual participants as points
    for k, v in enumerate(vals):
        v = v.dropna(); ax.scatter(x[k] + (i - 1) * w + rng.uniform(-w * .3, w * .3, len(v)), v, s=2, color='#111111', alpha=.35, lw=0, zorder=3)
YMAX = max(float(piv(f, 'DENS').reindex(HC)[chs].mean(axis=1).max()) for f in FCS for _, chs, _ in REG)
ax.set_xticks(x); ax.set_xticklabels(['11', '12', '13.5', '15', '16']); ax.set_ylim(0, np.ceil(YMAX * 1.25 * 2) / 2)
ax.set_xlabel('Detector centre frequency (Hz)', fontsize=9); ax.set_ylabel('Spindle density (per min)', fontsize=9)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc='upper left', handlelength=1, columnspacing=.8); ax.tick_params(labelsize=8)
ax.spines[['top', 'right']].set_visible(False)
ax = fig.add_axes([.73, .2, .25, .66])
cm = lambda a: np.nan if not len(a.dropna()) else np.rad2deg(np.arctan2(np.sin(np.deg2rad(a.dropna())).mean(), np.cos(np.deg2rad(a.dropna())).mean())) % 360
COL = {11.0: '#2a9d8f', 12.0: '#2a9d8f', 13.5: '#8e7cc3', 15.0: '#d4842f', 16.0: '#d4842f'}
XP = {11.0: 0, 12.0: 1, 13.5: 2.5, 15.0: 4, 16.0: 5}; mus = []
rng = np.random.default_rng(1)
for f in FCS:
    a = piv(f, 'ANG').reindex(HC)[['F3', 'FZ', 'F4', 'C3', 'CZ', 'C4']].apply(cm, axis=1).dropna()
    ax.scatter(XP[f] + rng.uniform(-.12, .12, len(a)), a, s=5, color='#a8a8a8', alpha=.8, zorder=2, lw=0)
    mus.append(cm(a))
ax.plot([XP[f] for f in FCS], mus, color='#333333', lw=1.2, zorder=3)
for f, m_ in zip(FCS, mus): ax.scatter(XP[f], m_, s=60, color=COL[f], edgecolor='#222222', lw=.9, zorder=4)
for y, t in [(270, 'peak'), (90, 'trough')]:
    ax.axhline(y, color='#e3e3e3', lw=.8, zorder=0); ax.text(5.4, y + 4, t, ha='right', va='bottom', fontsize=7.5, color='#9a9a9a')
ax.set_ylim(0, 360); ax.set_yticks([0, 90, 180, 270, 360]); ax.set_xticks([XP[f] for f in FCS]); ax.set_xticklabels(['11', '12', '13.5', '15', '16'])
ax.set_xlim(-.5, 5.5); ax.set_xlabel('Detector centre frequency (Hz)', fontsize=9); ax.set_ylabel('SO phase at spindle peak (°)', fontsize=9)
ax.tick_params(labelsize=8); ax.spines[['top', 'right']].set_visible(False)
for x0, l, t in [(.01, 'a', 'Number of spindles per centre frequency'), (.345, 'b', 'Density by region'), (.67, 'c', 'Coupling phase')]:
    fig.text(x0, .95, l, fontsize=10.5, fontweight='bold'); fig.text(x0 + .03, .95, t, fontsize=9, fontweight='bold')
fig.savefig(OUT + 'figS1_centre_frequency.png', dpi=300, facecolor='white')
print({k: [round(x, 2) for x in v] for k, v in RES.items()}, [round(m, 0) for m in mus])
