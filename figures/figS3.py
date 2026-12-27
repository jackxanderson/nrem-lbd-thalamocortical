"""Supplementary Fig S3: net PSI topographies by band and group, with pairwise contrast strips (S28, S29)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vstyle import *
from topo import topo
from matplotlib.colors import TwoSlopeNorm
from statsmodels.stats.anova import anova_lm
import common as E
OUT = E.RESULTS
ids = E.ids; FD = E.ST['NREM']['fast_DENS']
BANDS = [('Delta', '1–4 Hz', 'delta'), ('Theta', '4–8 Hz', 'theta'), ('Alpha', '8–12 Hz', 'alpha'), ('Sigma', '12–16 Hz', 'sigma'), ('Beta', '16–30 Hz', 'beta')]
def frame(src, ch):
    return pd.DataFrame({'Y': E.col(src, ch), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group, 'fd': FD.reindex(ids.index)[ch] if ch in FD else np.nan})
def omq(srcs, adj=False):
    """omnibus p for each (band, ch); S28 FDR across 9 per band; S29 FDR across all 54 rows (6 sections)."""
    out = {}
    for b, src in srcs:
        for ch in E.CH9:
            d = frame(src, ch).dropna(subset=['Y', 'age', 'sex'])
            f = 'Y ~ C(G) + age + sex'
            if adj: d = d.dropna(subset=['fd']); f += ' + fd'
            out[(b, ch)] = anova_lm(smf.ols(f.replace('C(G) + ', ''), d).fit(), smf.ols(f, d).fit())['Pr(>F)'].iloc[1]
    return out
def pairs(src, adj=False):
    rec = []
    for ch in E.CH9:
        d = frame(src, ch).dropna(subset=['Y', 'age', 'sex'] + (['fd'] if adj else []))
        for r, t in E.CONTR:
            s = d[d.G.isin([r, t])].copy(); s['X'] = (s.G == t).astype(int); s['Y'] = (s.Y - s.Y.mean()) / s.Y.std()
            m = smf.ols('Y ~ X + age + sex' + (' + fd' if adj else ''), s).fit(); rec.append((ch, r, t, m.params['X'], m.pvalues['X']))
    q = multipletests([x[4] for x in rec], method='fdr_bh')[1]
    return {(ch, r, t): (b, qq) for (ch, r, t, b, _), qq in zip(rec, q)}
Q28 = {}
for nm, _, k in BANDS:
    o = omq([(k, E.PSIB[k])]); qq = multipletests(list(o.values()), method='fdr_bh')[1]; Q28.update(dict(zip(o, qq)))
o29 = omq([('broad', E.PSI)] + [(k, E.PSIB[k]) for _, _, k in BANDS], adj=True)
Q29 = dict(zip(o29, multipletests(list(o29.values()), method='fdr_bh')[1]))
# adjusted sigma: group means after removing the fast-spindle-density slope (full model, all participants with fd)
ADJ = {}
for ch in E.CH9:
    d = frame(E.PSIB['sigma'], ch).dropna()
    m = smf.ols('Y ~ C(G) + age + sex + fd', d).fit(); d['Ya'] = d.Y - m.params['fd'] * (d.fd - d.fd.mean()) - m.params['age'] * (d.age - d.age.mean()) - m.params['sex'] * (d.sex - d.sex.mean())
    for g in GRPS: ADJ[(g, ch)] = d.Ya[d.G == g].mean()
COLS = BANDS + [('Sigma', 'adjusted for spindles', 'adj')]
fig = plt.figure(figsize=(8.05, 5.1), dpi=300)
NORM = TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6); LEV = [-4.5, -3, -1.5, 0, 1.5, 3, 4.5]
X0 = [.125, .243, .361, .479, .597, .737]; Wt = .112
for ci, (nm, sub, k) in enumerate(COLS):
    fig.text(X0[ci] + Wt / 2, .965, nm, ha='center', fontsize=10, fontweight='bold'); fig.text(X0[ci] + Wt / 2, .925, sub, ha='center', fontsize=7.5, color='#555555')
    for ri, g in enumerate(GRPS):
        ax = fig.add_axes([X0[ci], .685 - ri * .215, Wt, .21])
        if k == 'adj':
            vals = {ch: ADJ[(g, ch)] for ch in E.CH9}; sig = {ch for ch in E.CH9 if Q29[('sigma', ch)] < .05}
        else:
            src = E.PSIB[k]; vals = {ch: E.col(src, ch)[ids.Group == g].mean() for ch in E.CH9}; sig = {ch for ch in E.CH9 if Q28[(k, ch)] < .05}
        im = topo(ax, vals, NORM, LEV, sig, dot=3, ring=26, lw=.8, negdash=True)
        for c_ in ax.collections:
            if hasattr(c_, 'get_linestyle') and False: pass
        if ci == 0: fig.text(.11, .79 - ri * .215, GLAB[g], ha='right', va='center', fontsize=10, fontweight='bold')
fig.add_artist(plt.Line2D([.722, .722], [.04, .95], color='#bbbbbb', lw=.8, ls='--'))
cax = fig.add_axes([.89, .33, .014, .47]); cb = fig.colorbar(im, cax=cax); cb.set_ticks([-6, -3, 0, 3, 6]); cb.set_ticklabels(['−6', '−3', '0', '3', '6'])
cb.ax.tick_params(labelsize=7.5); cb.set_label('Net PSI', fontsize=8.5); cb.outline.set_edgecolor('#bbbbbb')
fig.text(.897, .815, 'leads', ha='center', fontsize=7, color='#555555'); fig.text(.897, .305, 'lags', ha='center', va='top', fontsize=7, color='#555555')
# contrast strips
SN = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3); CM = plt.get_cmap('RdBu_r')
fig.text(.02, .2, 'Pairwise contrasts', fontsize=10, fontweight='bold')
CL = [('PD', 'HC', 'PD vs Controls'), ('DLB', 'HC', 'DLB vs Controls'), ('DLB', 'PD', 'DLB vs PD')]
for ci, (nm, sub, k) in enumerate(COLS):
    P = pairs(E.PSIB['sigma' if k == 'adj' else k], adj=(k == 'adj')); gate = Q29 if k == 'adj' else Q28; kk = 'sigma' if k == 'adj' else k
    ax = fig.add_axes([X0[ci] + .003, .055, Wt - .006, .115])
    M = np.zeros((3, 9)); A = np.zeros((3, 9))
    for ri, (t, r, _) in enumerate(CL):
        for j, ch in enumerate(E.CH9):
            b, q = P[(ch, 'HC' if r == 'HC' else 'PD', t)]
            if q < .05 and gate[(kk, ch)] < .05: M[ri, j] = np.sign(b) * min(-np.log10(q), 3); A[ri, j] = 1
    ax.imshow(np.where(A == 1, M, np.nan), cmap=CM, norm=SN, aspect='auto')
    for ri in range(3):
        for j in range(9):
            if not A[ri, j]: ax.add_patch(plt.Rectangle((j - .5, ri - .5), 1, 1, color='#efefef', lw=0))
    ax.set_xticks(np.arange(9) - .5, minor=True); ax.set_yticks(np.arange(3) - .5, minor=True)
    ax.grid(which='minor', color='white', lw=1.0); ax.tick_params(which='both', length=0)
    ax.set_xticks(range(9)); ax.set_xticklabels(E.CH9, rotation=90, fontsize=5.5, color='#777777')
    ax.set_yticks(range(3)); ax.set_yticklabels([c[2] for c in CL] if ci == 0 else [], fontsize=7.5, fontweight='bold')
    for s in ax.spines.values(): s.set_visible(False)
cax = fig.add_axes([.89, .055, .014, .115]); sm = plt.cm.ScalarMappable(cmap=CM, norm=SN)
cb = fig.colorbar(sm, cax=cax); cb.set_ticks([-3, 0, 3]); cb.set_ticklabels(['3', '0', '3']); cb.ax.tick_params(labelsize=7); cb.outline.set_edgecolor('#bbbbbb')
fig.text(.897, .18, 'higher', ha='center', fontsize=7, color='#555555'); fig.text(.897, .045, 'lower', ha='center', va='top', fontsize=7, color='#555555')
fig.text(.935, .11, '−log10\npFDR', fontsize=7, color='#555555', va='center')
ax = fig.add_axes([.33, .185, .3, .03]); ax.axis('off')
ax.scatter([0], [0], s=22, facecolors='white', edgecolors='black', linewidths=1.6); ax.text(.06, 0, 'Group effect (omnibus), pFDR < .05', va='center', fontsize=7.5, color='#444444'); ax.set_xlim(-.05, 1); ax.set_ylim(-1, 1)
fig.savefig(OUT + 'figS3_psi.png', dpi=300, facecolor='white')
print('S28 sig', sorted(k for k, v in Q28.items() if v < .05)); print('S29 sigma sig', [c for c in E.CH9 if Q29[('sigma', c)] < .05])
