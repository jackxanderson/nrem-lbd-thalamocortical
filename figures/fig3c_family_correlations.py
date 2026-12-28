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
fig = plt.figure(figsize=(4.06, 3.3), dpi=300)
ax = fig.add_axes([.24, .25, .56, .68])
im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
lab = [c.split()[1] for c in X.columns]
for set_t, set_l in ((ax.set_xticks, ax.set_xticklabels), (ax.set_yticks, ax.set_yticklabels)): set_t(range(12)); set_l(lab, fontsize=11.5)
ax.tick_params(length=0, pad=3); ax.spines[:].set_visible(False)
ax.axhline(5.5, color='white', lw=2.5); ax.axvline(5.5, color='white', lw=2.5)
B = dict(ha='center', va='center', fontsize=12, fontweight='bold')
for x, t in ((2.5, 'Left'), (8.5, 'Right')): ax.text(x, -1.15, t, **B); ax.text(-2.2, x, t, rotation=90, **B)
cax = fig.add_axes([.275, .125, .49, .034])
cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1, -.5, 0, .5, 1])
cb.ax.set_xticklabels(['−1.0', '−0.5', '0.0', '0.5', '1.0']); cb.outline.set_edgecolor('#cccccc')
cb.set_label('Correlation (r), head-size adjusted', fontsize=11.5, labelpad=2, color='#444444'); cb.ax.tick_params(labelsize=11, length=2.5, colors='#444444')
fig.savefig(E.RESULTS + 'fig3c_family_correlations.png', dpi=300, facecolor='white')
