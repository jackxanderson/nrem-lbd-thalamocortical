"""Figure 3b: thalamic nuclei families in DLB relative to PD, left and right hemisphere.

One circle split down the midline, left hemisphere on the left half and right
on the right, with the six anatomical families as wedges. Each wedge subtends
an angle proportional to the number of nuclei in that family, following the
cross-disorder thalamic figure this is laid out after, so the spacing is the
atlas's own parcellation rather than a volume scale. The nucleus level ring is
not drawn, because the nuclei are not the unit this analysis tests.

Colour is the signed -log10 of the uncorrected p value from the log-volume model
(age, sex and log intracranial volume), positive where volume is larger in
dementia with Lewy bodies; only families reaching p < 0.05 are filled, and a
heavy outline with an asterisk marks families surviving FDR correction across
the fifteen structures of Supplementary Table S31.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pandas as pd
from config import RESULTS
# Supplementary Table S31 (run analysis/tables_mri.py first): % difference in DLB relative to PD,
# the uncorrected p and the FDR-corrected p, for each family and hemisphere.
_t = pd.read_csv(RESULTS + 'Table_S31.csv', dtype=str).set_index('row')
_f = lambda s: float(s.replace('−', '-').replace('<', ''))
S25 = {f'{r[0]}|{r[2]}': (_f(_t.loc[r, 'Difference, % (95% CI)'].split(' (')[0]), _f(_t.loc[r, 'p']), _f(_t.loc[r, 'pFDR']))
       for r in _t.index if r[:2] in ('L ', 'R ')}

NAME = {'A': 'Anterior', 'L': 'Lateral', 'V': 'Ventral',
        'I': 'Intralaminar', 'M': 'Medial', 'P': 'Posterior'}
MEMB = {'A': 'AV', 'L': 'LD, LP', 'V': 'VA, VAmc, VLa, VLp, VPL, VM',
        'I': 'CeM, CL, Pc, CM, Pf', 'M': 'Pt, Re, MDm, MDl',
        'P': 'LGN, MGN, Sg, PuA, PuM, PuL, PuI'}
NNUC = {'A': 1, 'L': 2, 'V': 6, 'I': 5, 'M': 4, 'P': 7}
ORDER = ['A', 'L', 'V', 'I', 'M', 'P']
TOTN = sum(NNUC.values())
FS = 11.5                      # one label size for every family
MINSPAN = 10.0                # degrees; the anterior family holds one nucleus
                              # and at its true share the letter will not fit,
                              # so it is widened and the rest give up the
                              # difference in proportion


def spans():
    raw = {k: 180.0 * NNUC[k] / TOTN for k in ORDER}
    short = {k: v for k, v in raw.items() if v < MINSPAN}
    if not short:
        return raw
    extra = sum(MINSPAN - v for v in short.values())
    rest = {k: v for k, v in raw.items() if k not in short}
    tot = sum(rest.values())
    out = {k: MINSPAN for k in short}
    out.update({k: v - extra * v / tot for k, v in rest.items()})
    return out


SPAN = spans()
ALPHA = .05
INK, MUTED = '#141414', '#555555'
# diverging ramp, kept light enough that black labels stay legible
CMAP = LinearSegmentedColormap.from_list('div', ['#3f75c4', '#8fb8e8', '#ffffff', '#f3b8ab', '#d9604f'])
plt.rcParams.update({'font.family': 'Liberation Sans'})


def stat(key):
    """Signed -log10(p); the sign is the direction of the difference."""
    d, p, q = S25[key]
    return float(np.sign(d) * -np.log10(max(p, 1e-12)))


LIM = 3.0        # fixed limit, as in the published panel
NORM = TwoSlopeNorm(vmin=-LIM, vcenter=0, vmax=LIM)
THR = -np.log10(ALPHA)

R0, R1 = .62, 1.0
fig = plt.figure(figsize=(4.06, 3.3), dpi=300)
ax = fig.add_axes([.21, .33, .58, .66], projection='polar')
for side, sign in (('R', +1), ('L', -1)):
    a0 = 90.0
    for fam in ORDER:
        span = SPAN[fam]; d, p, q = S25[f'{side}|{fam}']; sig, fdr = p < ALPHA, q < ALPHA
        lo = a0 - span if sign > 0 else a0
        ax.bar(np.deg2rad(lo), R1 - R0, width=np.deg2rad(span), bottom=R0, align='edge',
               color=CMAP(NORM(stat(f'{side}|{fam}'))) if sig else '#ffffff',
               edgecolor='#333333' if fdr else '#8e8e8e', linewidth=1.6 if fdr else .6, zorder=4 if fdr else 3)
        ax.text(np.deg2rad(a0 - sign * span / 2), (R0 + R1) / 2, fam + ('*' if fdr else ''), ha='center', va='center',
                fontsize=FS, fontweight='bold', color=INK, zorder=5)
        a0 -= sign * span
for t in (90, 270): ax.plot([np.deg2rad(t)] * 2, [0, R1], color='#333333', lw=.8, zorder=6)
for t, lab in ((180, 'LH'), (0, 'RH')): ax.text(np.deg2rad(t), R0 * .48, lab, ha='center', va='center', fontsize=17, color=INK, zorder=6)
ax.set_rlim(0, R1 + .02); ax.set_xticks([]); ax.set_yticks([]); ax.spines['polar'].set_visible(False); ax.grid(False)
cax = fig.add_axes([.1, .155, .8, .036])
cb = plt.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation='horizontal', ticks=range(-3, 4))
cb.ax.set_xticklabels([str(t).replace('-', '−') for t in range(-3, 4)])
cb.set_label('signed –log$_{10}$(p)', fontsize=12, labelpad=2, color='#444444'); cb.ax.tick_params(labelsize=12, length=2.5, colors='#444444')
cb.outline.set_edgecolor('#cccccc')
for x in (-THR, THR): cb.ax.plot([x, x], [0, 1], color='#333333', lw=.8, ls=(0, (3, 2)), transform=cb.ax.get_xaxis_transform(), clip_on=False)
fig.text(.1, .205, '↓ smaller in DLB', fontsize=12, color='#2f5fa8', ha='left', va='bottom', fontweight='bold')
fig.text(.9, .205, '↑ larger in DLB', fontsize=12, color='#b2182b', ha='right', va='bottom', fontweight='bold')
for e in ('png', 'pdf'): fig.savefig(RESULTS + f'fig3b_thalamic_volume.{e}', dpi=300, facecolor='white')

print(f'colour limit ±{LIM:.1f}, significance at ±{THR:.2f}')
for side in ('L', 'R'):
    print(side + ': ' + '  '.join(
        f'{k} {stat(f"{side}|{k}"):+.2f}'
        + ('*' if S25[f'{side}|{k}'][2] < ALPHA
           else ('+' if S25[f'{side}|{k}'][1] < ALPHA else ' '))
        for k in ORDER))
