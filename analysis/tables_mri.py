"""Structural MRI tables: Supplementary Tables S30-S39 (patients only; controls were scanned on a different protocol).

Thalamic volumes are FreeSurfer 8 nuclei summed into six anatomical families per hemisphere; cortical thickness is
CAT12 (Desikan-Killiany). Association models regress the standardised sleep measure on the standardised,
head-size-adjusted structural measure with age and sex; within-group fits use the same pooled standardisation.
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, fisher_exact
from statsmodels.stats.multitest import multipletests
from common import *

Mi = M.set_index('ID')
PAT = Mi[Mi.Group.isin(['PD', 'DLB']) & Mi.index.isin(ids.index)].copy()      # patients with EEG
PAT['age'] = num(PAT.Age_at_study_date); PAT['sex'] = num(PAT.Sex)
pf = lambda p: '—' if pd.isna(p) else fmt_p(p)
mn = lambda s: s.replace('-', '−')
reg = lambda fr, r: fr.reindex(PAT.index)[REGION[r]].mean(axis=1)
FAMS = ['Anterior', 'Lateral', 'Ventral', 'Intralaminar', 'Medial', 'Posterior']
WHOLE = [(f'Whole thalamus, {w}', f'fs8_{k}_whole') for w, k in (('left', 'L'), ('right', 'R'), ('total', 'total'))]
FAMP = [(f'{s} {f}', f'fs8anat_{s}_{f}') for f in FAMS for s in ('L', 'R')]
OUTC = {'Slow spindle density': NR['slow_DENS'], 'Fast spindle density': NR['fast_DENS'], 'Slow oscillation density': NR['SO_RATE'],
        'Slow spindles coupled, %': pct_coupled('slow'), 'Fast spindles coupled, %': pct_coupled('fast'),
        'Slow spindle coupling strength': NR['slow_COUPL_MAG_Z'], 'Fast spindle coupling strength': NR['fast_COUPL_MAG_Z']}
OUTC['Slow spindle coupling strength (MRL z)'] = OUTC['Slow spindle coupling strength']
OUTC['Fast spindle coupling strength (MRL z)'] = OUTC['Fast spindle coupling strength']
T, N = {}, {}


def fit(y, v, e=None, keep=None):
    """Pooled beta (95% CI), p, group-by-predictor interaction p, and within-PD / within-DLB betas."""
    d = pd.DataFrame({'Yr': y, 'Vr': v, 'age': PAT.age, 'sex': PAT.sex, 'G': PAT.Group, 'e': e if e is not None else 1.0}).dropna()
    if keep is not None: d = d[d.index.isin(keep)]
    d['X'] = z(smf.ols('Vr ~ e', d).fit().resid) if e is not None else z(d.Vr); d['Y'] = z(d.Yr)
    m = smf.ols('Y ~ X + age + sex', d).fit(); it = smf.ols('Y ~ X*G + age + sex', d).fit()
    g = {k: smf.ols('Y ~ X + age + sex', d[d.G == k]).fit() if (d.G == k).sum() >= 10 else None for k in ('PD', 'DLB')}
    cell = lambda r: '—' if r is None else mn(f'{r.params.X:+.2f} ({pf(r.pvalues.X)})')
    lo, hi = m.conf_int().loc['X']
    return dict(b=m.params.X, lo=lo, hi=hi, p=m.pvalues.X, ip=it.pvalues[[i for i in it.pvalues.index if ':' in i][0]],
                PD=cell(g['PD']), DLB=cell(g['DLB']), n=(len(d), int((d.G == 'PD').sum()), int((d.G == 'DLB').sum())))


row = lambda r, q, ci=True: [mn(f'{r["b"]:+.3f} ({r["lo"]:+.2f}, {r["hi"]:+.2f})') if ci else mn(f'{r["b"]:+.3f}'), pf(r['p']), q, r['PD'], r['DLB'], pf(r['ip'])]

# ---- S30: characteristics of the imaged sample
S = PAT[num(PAT.fs8_total_whole).notna()]; G = S.Group
T['S30'] = {(None, 'n'): [str((G == 'PD').sum()), str((G == 'DLB').sum()), '—']}
sx = num(S.Sex); f = [(int((sx[G == g] == 0).sum()), int((sx[G == g] == 1).sum())) for g in ('PD', 'DLB')]
T['S30'][(None, 'Female, n (%)')] = [f'{x[0]} ({100 * x[0] / sum(x):.1f}%)' for x in f] + [fmt_p(fisher_exact(f)[1])]
for lab, c in [('Age at study, years', 'Age_at_study_date'), ('MMSE', 'MMSE_result_macro'), ('MDS-UPDRS III', 'MDUPDRS_Section_III_Total_macro'), ('Epworth Sleepiness Scale', 'ESS_macro')]:
    v = num(S[c]); a, b = v[G == 'PD'].dropna(), v[G == 'DLB'].dropna()
    T['S30'][(None, lab)] = [f'{a.mean():.1f}±{a.std():.1f}', f'{b.mean():.1f}±{b.std():.1f}', fmt_p(mannwhitneyu(a, b).pvalue)]

# ---- S31: thalamic volume, DLB relative to PD (log-volume models with age, sex and log eTIV; FDR across the 15 rows)
rec = []
for lab, c in WHOLE + FAMP:
    d = pd.DataFrame({'V': num(S[c]), 'e': num(S.fs8_eTIV), 'age': S.age, 'sex': S.sex, 'G': G}).dropna()
    d['lv'] = np.log(d.V); d['le'] = np.log(d.e); d['X'] = (d.G == 'DLB').astype(int)
    m = smf.ols('lv ~ X + age + sex + le', d).fit(); lo, hi = m.conf_int().loc['X']
    pc = lambda x: (lambda v: '0.0' if abs(v) < .05 else ('+' if v > 0 else '−') + f'{abs(v):.1f}')(100 * (np.exp(x) - 1))
    a, b = d.V[d.G == 'PD'] / 1000, d.V[d.G == 'DLB'] / 1000
    rec.append([lab, f'{a.mean():.2f}±{a.std():.2f}', f'{b.mean():.2f}±{b.std():.2f}', f'{pc(m.params.X)} ({pc(lo)}, {pc(hi)})', m.pvalues.X])
q = multipletests([r[4] for r in rec], method='fdr_bh')[1]
T['S31'] = {(None, r[0]): r[1:4] + [fmt_p(r[4]), fmt_p(qq)] for r, qq in zip(rec, q)}

# ---- cortical sample: patients with both a thalamic segmentation and a cortical reconstruction
if 'has_thickness' in PAT:   # original master: cortical sample flagged explicitly
    CTX = set(PAT.index[(num(PAT.has_thalamus) == 1) & (num(PAT.has_thickness) == 1)])
else:                        # shared master: the Cortical_thickness sheet holds only the analysed patients
    CTX = set(PAT.index[num(PAT.thick_mean).notna()])
C = PAT[PAT.index.isin(CTX)]
PARC = [c for c in Mi.columns if c.startswith('thick_lh_') and c != 'thick_lh_mean']
PARC = PARC + [c.replace('_lh_', '_rh_') for c in PARC]

# ---- S32: cortical thickness, DLB minus PD (age and sex; FDR across the 71 rows)
rec = []
for lab, c in [('Mean cortical thickness', 'thick_mean'), ('Left hemisphere mean', 'thick_lh_mean'), ('Right hemisphere mean', 'thick_rh_mean')] + \
              [(('L ' if '_lh_' in c else 'R ') + c.split('_', 2)[2], c) for c in PARC]:
    d = pd.DataFrame({'V': num(C[c]), 'age': C.age, 'sex': C.sex, 'G': C.Group}).dropna(); d['X'] = (d.G == 'DLB').astype(int)
    m = smf.ols('V ~ X + age + sex', d).fit(); a, b = d.V[d.G == 'PD'], d.V[d.G == 'DLB']
    rec.append([lab, f'{a.mean():.3f}±{a.std():.3f}', f'{b.mean():.3f}±{b.std():.3f}', mn(f'{m.params.X:+.3f}'), m.pvalues.X])
q = multipletests([r[4] for r in rec], method='fdr_bh')[1]
T['S32'] = {(None, r[0]): r[1:4] + [fmt_p(r[4]), fmt_p(qq)] for r, qq in zip(rec, q)}


# ---- S33-S36: thalamic volume and sleep measures (FDR across the 12 family-level tests of each measure and region;
#      whole-thalamus rows at nominal p)
def thal_table(sects):
    out = {}
    for outlab, rname in sects:
        y = reg(OUTC[outlab], rname); sec = f'{outlab}{" (MRL z)" if "strength" in outlab else ""}, {rname} ({"+".join(REGION[rname])})'
        recs = [(lab, c, fit(y, num(PAT[c]), num(PAT.fs8_eTIV))) for lab, c in WHOLE + FAMP]
        qi = iter(multipletests([r['p'] for lab, c, r in recs if 'anat' in c], method='fdr_bh')[1])
        for lab, c, r in recs:
            out[(sec, lab)] = row(r, pf(next(qi)) if 'anat' in c else 'not corrected'); N[f'thalamus | {sec}'] = r['n']
    return out


T['S33'] = thal_table([('Fast spindle density', r) for r in ('frontal', 'central')])
T['S34'] = thal_table([('Slow spindle density', r) for r in ('frontal', 'central')])
T['S35'] = thal_table([('Slow oscillation density', r) for r in ('frontal', 'central', 'occipital')])
T['S36'] = thal_table([(o, r) for o in ('Slow spindles coupled, %', 'Fast spindles coupled, %', 'Slow spindle coupling strength', 'Fast spindle coupling strength')
                       for r in ('frontal', 'central')])

# ---- S37: mean cortical thickness and sleep measures (FDR across the 14 rows)
recs = [(f'{o}, {r} ({"+".join(REGION[r])})', fit(reg(OUTC[o], r), num(PAT.thick_mean), keep=CTX))
        for o in ['Slow spindle density', 'Fast spindle density', 'Slow oscillation density', 'Slow spindles coupled, %', 'Fast spindles coupled, %',
                  'Slow spindle coupling strength', 'Fast spindle coupling strength'] for r in ('frontal', 'central')]
q = multipletests([x['p'] for _, x in recs], method='fdr_bh')[1]
T['S37'] = {(s, 'Mean cortical thickness'): row(x, pf(qq)) for (s, x), qq in zip(recs, q)}
for s, x in recs: N[f'cortical thickness | {s}'] = x['n']

# ---- S38: regional cortical thickness and spindle density (FDR across the 68 parcels of each measure and region)
T['S38'] = {}
for o in ['Slow spindle density', 'Fast spindle density']:
    for r in ('frontal', 'central'):
        recs = [(('L ' if '_lh_' in c else 'R ') + c.split('_', 2)[2], fit(reg(OUTC[o], r), num(PAT[c]), keep=CTX)) for c in PARC]
        q = multipletests([x['p'] for _, x in recs], method='fdr_bh')[1]
        for (lab, x), qq in zip(recs, q): T['S38'][(f'{o}, {r} ({"+".join(REGION[r])})', lab)] = row(x, pf(qq), ci=False)

# ---- S39: sleep measures and clinical severity (FDR across the 15 sleep measures of each clinical scale)
T['S39'] = {}
MEAS39 = [('Slow spindle density', ('frontal', 'central')), ('Fast spindle density', ('frontal', 'central')), ('Slow oscillation density', ('frontal', 'central', 'occipital')),
          ('Slow spindles coupled, %', ('frontal', 'central')), ('Fast spindles coupled, %', ('frontal', 'central')),
          ('Slow spindle coupling strength (MRL z)', ('frontal', 'central')), ('Fast spindle coupling strength (MRL z)', ('frontal', 'central'))]
for cl, c in {'MDS-UPDRS III (motor)': 'MDUPDRS_Section_III_Total_macro', 'MMSE': 'MMSE_result_macro', 'Epworth Sleepiness Scale': 'ESS_macro'}.items():
    recs = [(f'{o}, {r} ({"+".join(REGION[r])})', fit(num(PAT[c]), reg(OUTC[o], r))) for o, regs in MEAS39 for r in regs]
    q = multipletests([x['p'] for _, x in recs], method='fdr_bh')[1]
    for (lab, x), qq in zip(recs, q): T['S39'][(cl, lab)] = row(x, pf(qq), ci=False)

ASSOC = ['β pooled (95% CI)', 'p', 'pFDR', 'PD β (p)', 'DLB β (p)', 'Group × predictor p']
HEADER = {'S30': ['PD', 'DLB', 'p'], 'S31': ['PD (cm³)', 'DLB (cm³)', 'Difference, % (95% CI)', 'p', 'pFDR'],
          'S32': ['PD (mm)', 'DLB (mm)', 'Difference (mm)', 'p', 'pFDR'], **{k: ASSOC for k in ('S33', 'S34', 'S35', 'S36', 'S37', 'S38', 'S39')}}

if __name__ == '__main__':
    for k in T: save(f'Table_{k}', T[k], HEADER[k]); print(k, len(T[k]), 'rows')
    pd.DataFrame([(k, *v) for k, v in N.items()], columns=['model', 'n', 'n PD', 'n DLB']).to_csv(RESULTS + 'Table_S33_S37_model_n.csv', index=False)
