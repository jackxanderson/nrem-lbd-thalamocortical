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
FS = 19                       # one label size for every family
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
# pastel diverging ramp, kept light enough that black labels stay legible,
# as in the cross-disorder figure this follows
CMAP = LinearSegmentedColormap.from_list(
    'pastel', ['#6fc6d4', '#a7dde6', '#d9f0f4', '#ffffff',
               '#fbdfe8', '#f6b9cf', '#ef93b6'])
plt.rcParams.update({'font.family': 'DejaVu Sans'})


def stat(key):
    """Signed -log10(p); the sign is the direction of the difference."""
    d, p, q = S25[key]
    return float(np.sign(d) * -np.log10(max(p, 1e-12)))


LIM = float(np.ceil(max(abs(stat(k)) for k in S25) * 2) / 2)
NORM = TwoSlopeNorm(vmin=-LIM, vcenter=0, vmax=LIM)
THR = -np.log10(ALPHA)

R0, R1 = .62, 1.0
fig = plt.figure(figsize=(10.0, 10.8), dpi=300)
ax = fig.add_axes([.12, .185, .76, .605], projection='polar')
ax.set_theta_zero_location('E'); ax.set_theta_direction(1)

for side, sign in (('R', +1), ('L', -1)):
    a0 = 90.0
    for fam in ORDER:
        span = SPAN[fam]
        d, p, q = S25[f'{side}|{fam}']
        sig = p < ALPHA                     # coloured on the uncorrected test
        fdr = q < ALPHA                     # asterisk on survival of FDR
        lo = a0 - span if sign > 0 else a0
        ax.bar(np.deg2rad(lo), R1 - R0, width=np.deg2rad(span), bottom=R0,
               align='edge',
               color=CMAP(NORM(stat(f'{side}|{fam}'))) if sig else '#ffffff',
               edgecolor='#333333' if fdr else '#8e8e8e',
               linewidth=2.8 if fdr else .9, zorder=3)
        mid = np.deg2rad(a0 - sign * span / 2)
        fs = FS
        ax.text(mid, (R0 + R1) / 2 + (.050 if fdr else 0), fam, ha='center',
                va='center', fontsize=fs, fontweight='bold', color=INK,
                zorder=5)
        if fdr:
            ax.text(mid, (R0 + R1) / 2 - .090, '*', ha='center', va='center',
                    fontsize=fs * 1.9, fontweight='bold', color=INK, zorder=5)
        a0 -= sign * span

ax.plot([np.deg2rad(90)] * 2, [0, R1], color='#333333', lw=1.4, zorder=6)
ax.plot([np.deg2rad(270)] * 2, [0, R1], color='#333333', lw=1.4, zorder=6)
ax.text(np.deg2rad(180), R0 * .48, 'LH', ha='center', va='center',
        fontsize=34, color=INK, zorder=6)
ax.text(np.deg2rad(0), R0 * .48, 'RH', ha='center', va='center',
        fontsize=34, color=INK, zorder=6)
ax.set_rlim(0, R1 + .02); ax.set_xticks([]); ax.set_yticks([])
ax.spines['polar'].set_visible(False)
ax.grid(False)

cax = fig.add_axes([.315, .120, .37, .024])
cb = plt.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax,
                  orientation='horizontal')
cb.set_label('signed –log$_{10}$(p)', fontsize=12.5, labelpad=4)
cb.ax.tick_params(labelsize=11); cb.outline.set_edgecolor('#cccccc')
for xpos in (-THR, THR):                      # where significance begins
    cb.ax.plot([xpos, xpos], [0, 1], color='#333333', lw=1.1, ls=(0, (3, 2)),
               transform=cb.ax.get_xaxis_transform(), clip_on=False)
fig.text(.315, .162, '↓ in DLB', fontsize=12.5, color='#2166ac',
         ha='left', va='bottom', fontweight='bold')
fig.text(.685, .162, '↑ in DLB', fontsize=12.5, color='#b2182b',
         ha='right', va='bottom', fontweight='bold')

fig.suptitle('Thalamic nuclei families in dementia with Lewy bodies '
             'relative to Parkinson’s disease', fontsize=15, color=INK, y=.975)
fig.text(.5, .932,
         'Each wedge subtends an angle proportional to the number of nuclei in that family, except that the anterior family,\n'
         'which holds one nucleus, is widened to a legible minimum and the others give up the difference in proportion. Colour is the signed –log₁₀ of the\n'
         'uncorrected p value from log-volume models adjusted for age, sex and log intracranial volume (33 participants), and\n'
         'only families reaching p < 0.05 are filled. A large asterisk and a heavy outline mark the one family that also survives\n'
         'FDR correction across the fifteen structures of Supplementary Table S31, from which these statistics are taken.\n'
         'Controls are excluded because their acquisition protocol differs.',
         fontsize=10, color=MUTED, ha='center', va='top', linespacing=1.6)
fig.text(.5, .072,
         '   '.join(f'{k}  {NAME[k]} ({MEMB[k]})' for k in ('A', 'L'))
         + '\n' + '   '.join(f'{k}  {NAME[k]} ({MEMB[k]})' for k in ('V', 'I'))
         + '\n' + '   '.join(f'{k}  {NAME[k]} ({MEMB[k]})' for k in ('M', 'P')),
         fontsize=9.5, color=MUTED, ha='center', va='top', linespacing=1.8)

for e in ('png', 'pdf'):
    fig.savefig(RESULTS + f'fig3b_thalamic_volume.{e}', dpi=300,
                facecolor='white', bbox_inches='tight')

print(f'colour limit ±{LIM:.1f}, significance at ±{THR:.2f}')
for side in ('L', 'R'):
    print(side + ': ' + '  '.join(
        f'{k} {stat(f"{side}|{k}"):+.2f}'
        + ('*' if S25[f'{side}|{k}'][2] < ALPHA
           else ('+' if S25[f'{side}|{k}'][1] < ALPHA else ' '))
        for k in ORDER))
