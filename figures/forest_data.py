"""Fig 1e: sensitivity of the regional density contrasts (slow frontal F3+F4, fast central C3+C4)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import common as E
ids, NR = E.ids, E.ST['NREM']
reg = lambda fr, chs: fr.reindex(ids.index)[chs].mean(axis=1)
z = lambda v: (v - v.mean()) / v.std()
MATCH = E.matched_sample()
ROWS = ['Primary analysis', '+ medication', 'Benzodiazepine users excluded', '+ apnoea–hypopnoea index',
        'AHI ≥ 15 excluded', '+ recording platform', 'Age- and sex-matched subsample', 'Stage N2 only',
        'Alternative detector (12 / 16 Hz)']
if not E.HAS_PLATFORM: ROWS.remove('+ recording platform')
CLS = [('slow', ['F3', 'F4'], 'slow_DENS', 'f12_DENS'), ('fast', ['C3', 'C4'], 'fast_DENS', 'f16_DENS')]
def fit(y, ref, tgt, cov='', keep=None):
    d = pd.DataFrame({'Y': y, 'age': ids.age, 'sex': ids.sex, 'G': ids.Group, 'ahi': ids.ahi, 'ad': ids.Antidepressant_YN,
                      'bz': ids.Benzodiazepines_YN, 'ch': ids.Cholinesterase_YN, 'plat': ids.srate})
    need = ['Y', 'age', 'sex'] + [c for c in ('ad', 'bz', 'ch', 'ahi', 'plat') if c in cov]
    d = d.dropna(subset=need)
    if keep is not None: d = d[d.index.isin(keep)]
    d = d[d.G.isin([ref, tgt])].copy(); d['X'] = (d.G == tgt).astype(int); d['Y'] = z(d.Y)
    m = smf.ols('Y ~ X + age + sex' + cov, d).fit(); lo, hi = m.conf_int().loc['X']
    return m.params['X'], lo, hi, m.pvalues['X']
def compute():
    noBZ = ids.index[ids.Benzodiazepines_YN != 1]; lowAHI = ids.index[~(ids.ahi >= 15)]
    rec = []
    for cls, chs, v, alt in CLS:
        for r in ROWS:
            src, cov, keep = NR[v], '', None
            if r == '+ medication': cov = ' + ad + bz + ch'
            if r == 'Benzodiazepine users excluded': keep = noBZ
            if r == '+ apnoea–hypopnoea index': cov = ' + ahi'
            if r == 'AHI ≥ 15 excluded': keep = lowAHI
            if r == '+ recording platform': cov = ' + C(plat)'
            if r == 'Age- and sex-matched subsample': keep = MATCH
            if r == 'Stage N2 only': src = E.ST['N2'][v]
            if r == 'Alternative detector (12 / 16 Hz)': src = NR[alt]
            for ref, tgt in E.CONTR:
                b, lo, hi, p = fit(reg(src, chs), ref, tgt, cov, keep)
                rec.append(dict(cls=cls, row=r, ref=ref, tgt=tgt, b=b, lo=lo, hi=hi, p=p))
    D = pd.DataFrame(rec)
    D['q_all'] = multipletests(D.p, method='fdr_bh')[1]
    D['q_row'] = D.groupby(['row'])['p'].transform(lambda s: multipletests(s, method='fdr_bh')[1])
    D['q_rowcls'] = D.groupby(['row', 'cls'])['p'].transform(lambda s: multipletests(s, method='fdr_bh')[1])
    return D
if __name__ == '__main__':
    D = compute(); pd.set_option('display.width', 200)
    print(D.round(3).to_string())

from statsmodels.stats.anova import anova_lm
def marks(src, cov='', keep=None):
    """electrode marks as in the supplementary tables: omnibus FDR over 9, pairwise FDR over 27, gated"""
    om, pw = [], []
    for ch in E.CH9:
        d = pd.DataFrame({'Y': E.col(src, ch), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group, 'ahi': ids.ahi,
                          'ad': ids.Antidepressant_YN, 'bz': ids.Benzodiazepines_YN, 'ch': ids.Cholinesterase_YN, 'plat': ids.srate})
        d = d.dropna(subset=['Y', 'age', 'sex'] + [c for c in ('ad', 'bz', 'ch', 'ahi', 'plat') if c in cov])
        if keep is not None: d = d[d.index.isin(keep)]
        om.append(anova_lm(smf.ols('Y ~ age + sex' + cov, d).fit(), smf.ols('Y ~ C(G) + age + sex' + cov, d).fit())['Pr(>F)'].iloc[1])
        for ref, tgt in E.CONTR:
            s = d[d.G.isin([ref, tgt])].copy(); s['X'] = (s.G == tgt).astype(int); s['Y'] = z(s.Y)
            pw.append((ch, ref, tgt, smf.ols('Y ~ X + age + sex' + cov, s).fit().pvalues['X']))
    qo = dict(zip(E.CH9, multipletests(om, method='fdr_bh')[1]))
    qp = multipletests([x[3] for x in pw], method='fdr_bh')[1]
    return {(ch, r, t): (qq < .05 and qo[ch] < .05) for (ch, r, t, _), qq in zip(pw, qp)}
def compute_sig(D):
    noBZ = ids.index[ids.Benzodiazepines_YN != 1]; lowAHI = ids.index[~(ids.ahi >= 15)]
    sig = []
    cache = {}
    for _, x in D.iterrows():
        cls, chs, v, alt = [c for c in CLS if c[0] == x.cls][0]
        r = x.row; src, cov, keep = NR[v], '', None
        if r == '+ medication': cov = ' + ad + bz + ch'
        if r == 'Benzodiazepine users excluded': keep = noBZ
        if r == '+ apnoea–hypopnoea index': cov = ' + ahi'
        if r == 'AHI ≥ 15 excluded': keep = lowAHI
        if r == '+ recording platform': cov = ' + C(plat)'
        if r == 'Age- and sex-matched subsample': keep = MATCH
        if r == 'Stage N2 only': src = E.ST['N2'][v]
        if r == 'Alternative detector (12 / 16 Hz)': src = NR[alt]
        k = (x.cls, r)
        if k not in cache: cache[k] = marks(src, cov, keep)
        sig.append(all(cache[k][(c, x.ref, x.tgt)] for c in chs))
    D['sig_tab'] = sig
    return D
