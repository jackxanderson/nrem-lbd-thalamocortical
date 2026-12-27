"""Figure 3c: Pearson correlations between the twelve thalamic family volumes (six per hemisphere) after
adjustment for estimated total intracranial volume (residuals), in the patients with a thalamic segmentation.
Also prints the share of variance on the first principal component and the effective number of independent
dimensions (participation ratio of the eigenvalues)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis'))
import numpy as np, pandas as pd, statsmodels.formula.api as smf, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as E

Mi = E.M.set_index('ID'); P = Mi[Mi.Group.isin(['PD', 'DLB']) & Mi.index.isin(E.ids.index)]; S = P[E.num(P.fs8_total_whole).notna()]
FAMS = [('A', 'Anterior'), ('L', 'Lateral'), ('V', 'Ventral'), ('I', 'Intralaminar'), ('M', 'Medial'), ('P', 'Posterior')]
X = pd.DataFrame(index=S.index)
for side in ('L', 'R'):
    for k, f in FAMS:
        d = pd.DataFrame({'v': E.num(S[f'fs8anat_{side}_{f}']), 'e': E.num(S.fs8_eTIV)})
        X[f'{side} {k}'] = smf.ols('v ~ e', d).fit().resid
R = X.corr().values
ev = np.sort(np.linalg.eigvalsh(R))[::-1]
print(f'n = {len(X)}; first principal component {100 * ev[0] / ev.sum():.1f}% of variance; '
      f'effective dimensions {ev.sum() ** 2 / (ev ** 2).sum():.1f}')

plt.rcParams.update({'font.family': 'Liberation Sans'})
fig, ax = plt.subplots(figsize=(4.1, 3.6), dpi=300)
im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
lab = [c.split()[1] for c in X.columns]
ax.set_xticks(range(12)); ax.set_xticklabels(lab, fontsize=8); ax.set_yticks(range(12)); ax.set_yticklabels(lab, fontsize=8)
for t in (5.5,): ax.axhline(t, color='white', lw=2); ax.axvline(t, color='white', lw=2)
ax.text(2.5, -1.2, 'Left', ha='center', fontsize=9, fontweight='bold'); ax.text(8.5, -1.2, 'Right', ha='center', fontsize=9, fontweight='bold')
ax.text(-2.2, 2.5, 'Left', va='center', rotation=90, fontsize=9, fontweight='bold'); ax.text(-2.2, 8.5, 'Right', va='center', rotation=90, fontsize=9, fontweight='bold')
cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.05, pad=.08, ticks=[-1, -.5, 0, .5, 1])
cb.set_label('Correlation (r), head-size adjusted', fontsize=8); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(E.RESULTS + 'fig3c_family_correlations.png', dpi=300, facecolor='white')
