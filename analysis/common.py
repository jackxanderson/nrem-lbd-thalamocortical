"""Shared data loading, quality control and model helpers for every table.

Sample: participants with EEG (55 controls, 32 PD, 21 DLB). All models adjust for age and sex.
Omnibus group effects are ANCOVA F tests; pairwise contrasts are two-group linear models on the
standardised outcome. FDR is Benjamini-Hochberg; the family for each table is stated where it is built.
"""
import os, sys, warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import MASTER, LUNA, RESULTS
warnings.filterwarnings('ignore')

CH9 = ['F3', 'FZ', 'F4', 'C3', 'CZ', 'C4', 'PZ', 'O1', 'O2']
GRP = ['HC', 'PD', 'DLB']
CONTR = [('HC', 'PD'), ('HC', 'DLB'), ('PD', 'DLB')]
MEDS = ['Antidepressant_YN', 'Benzodiazepines_YN', 'Cholinesterase_YN']
load = lambda f: pd.read_csv(LUNA + f, sep='\t', low_memory=False).assign(ID=lambda d: d.ID.astype(str))
num = lambda s: pd.to_numeric(s, errors='coerce')

# ---- participants
M = pd.read_excel(MASTER, sheet_name='MASTER'); M['ID'] = M.ID.astype(str)
info = pd.read_csv(LUNA + 'recording_info.csv'); info['ID'] = info.ID.astype(str)   # ID, srate (500 or 512 Hz)[, rec_year]
P = M[M.Group.isin(GRP)].copy()
ids = pd.DataFrame({'Group': P.Group.values, 'age': num(P.Age_at_study_date).values, 'sex': num(P.Sex).values,
                    'ahi': num(P['Total_AHI_(events/hr)']).values}, index=P.ID.values)
for m in MEDS: ids[m] = num(P[m]).values
ids['srate'] = info.set_index('ID').srate.reindex(ids.index)          # recording platform (500 or 512 Hz)
sp = load('passA_NREM_spindles.tsv')
ids = ids[ids.index.isin(set(sp[(sp.F == 15) & sp.CH.isin(CH9) & sp.DENS.notna()].ID))]   # participants with EEG

# ---- quality control: one rule for every EEG measure
# channel-recordings whose total 0.5-30 Hz power lies outside median +/- 3 scaled MAD, or that are flat
tb = load('spectral_bands.tsv'); tb = tb[(tb.B == 'TOTAL') & tb.CH.isin(CH9)].copy()
tb['dB'] = 10 * np.log10(tb.PSD.clip(lower=1e-9)); _m = tb.dB.median(); _mad = (tb.dB - _m).abs().median() * 1.4826
_out = (tb.dB < _m - 3 * _mad) | (tb.dB > _m + 3 * _mad)
EXCLUDE = set(zip(tb.ID[_out], tb.CH[_out]))
_f = pd.read_csv(LUNA + 'flat_channels.tsv', sep='\t'); _f['ID'] = _f.ID.astype(str)
EXCLUDE |= set(zip(_f.ID[_f.frac_epochs_sd_lt1uV > .5], _f.CH[_f.frac_epochs_sd_lt1uV > .5]))
# The median and MAD above were taken over every recording processed with the same pipeline, including recordings
# outside this study. The shared Luna sheets on Zenodo already omit the excluded channel-recordings, so
# zenodo_to_inputs.py writes an empty qc_excluded.tsv; when that file is present it replaces the list computed above.
if os.path.exists(LUNA + 'qc_excluded.tsv'):
    _q = pd.read_csv(LUNA + 'qc_excluded.tsv', sep='\t'); EXCLUDE = set(zip(_q.ID.astype(str), _q.CH))


def qcmask(d):
    d = d.copy()
    for ch in d.columns:
        hit = [i for i in d.index if (i, ch) in EXCLUDE]
        if hit: d.loc[hit, ch] = np.nan
    return d


# ---- EEG measures: participant x channel tables
def stagewide(stage):
    s_ = load(f'passA_{stage}_spindles.tsv'); so = load(f'passA_{stage}_so.tsv'); out = {}
    for fc, b in [(11.0, 'slow'), (13.5, 'mid'), (15.0, 'fast')]:
        s = s_[s_.F == fc]
        for v in ['DENS', 'AMP', 'DUR', 'N', 'COUPL_OVERLAP', 'COUPL_OVERLAP_Z', 'COUPL_MAG', 'COUPL_MAG_Z', 'COUPL_ANGLE']:
            if v in s: out[f'{b}_{v}'] = s.pivot_table(index='ID', columns='CH', values=v)
    for v in ['SO_RATE', 'SO_AMP_P2P', 'SO_DUR']:
        out[v] = so.pivot_table(index='ID', columns='CH', values=v)
    return out


ST = {s: stagewide(s) for s in ['NREM', 'N2', 'N3']}
NR = ST['NREM']
cp = load('cplN_spindles.tsv')            # coupling over NREM with 1,000 surrogates
for fc, b in [(11.0, 'slow'), (13.5, 'mid'), (15.0, 'fast')]:
    s = cp[cp.F == fc]
    for v in ['COUPL_OVERLAP', 'COUPL_OVERLAP_Z', 'COUPL_MAG', 'COUPL_MAG_Z', 'COUPL_ANGLE', 'N']:
        NR[f'{b}_{v}'] = s.pivot_table(index='ID', columns='CH', values=v)
fc = load('fc1216_NREM_spindles.tsv')     # 12 and 16 Hz detectors
for f_, b in [(12, 'f12'), (16, 'f16')]:
    NR[f'{b}_DENS'] = fc[fc.F == f_].pivot_table(index='ID', columns='CH', values='DENS')
sob = load('passB_NREM_so.tsv')           # fixed 75 uV SO criterion
PB = {v: sob.pivot_table(index='ID', columns='CH', values=v) for v in ['SO_RATE', 'SO_AMP_P2P', 'SO_DUR']}
SODUR = load('cplN_so.tsv').pivot_table(index='ID', columns='CH', values='SO_DUR')
spec = load('spectral_spectrum.tsv'); spec = spec[(spec.F >= .5) & (spec.F < 30)]
tot = spec.groupby(['ID', 'CH']).PSD.sum()
SPEC = {}
BANDS = [('slow', .5, 1), ('delta', 1, 4), ('theta', 4, 8), ('alpha', 8, 12), ('sigma', 12, 16), ('beta', 16, 30)]
for nm, lo, hi in BANDS:
    b = spec[(spec.F >= lo) & (spec.F < hi)].groupby(['ID', 'CH']).PSD.sum()
    SPEC[f'rel_{nm}'] = qcmask((b / tot).unstack()); SPEC[f'abs_{nm}'] = qcmask((b * .25).unstack())
PSI = qcmask(load('psi_band.tsv').pivot_table(index='ID', columns='CH', values='PSI'))
pb = load('psi_bands.tsv')
PSIB = {nm: qcmask(pb[pb.F == f].pivot_table(index='ID', columns='CH', values='PSI'))
        for f, nm in [(2.5, 'delta'), (6.0, 'theta'), (10.0, 'alpha'), (14.0, 'sigma'), (23.0, 'beta')]}
for _st in ST.values():
    for _k in list(_st): _st[_k] = qcmask(_st[_k])
for _k in list(PB): PB[_k] = qcmask(PB[_k])
SODUR = qcmask(SODUR)


def pct_coupled(b):
    """% of spindles overlapping an SO; channel-recordings with mean SO duration > 2.5 s are excluded."""
    return (100 * NR[f'{b}_COUPL_OVERLAP'] / NR[f'{b}_N'].replace(0, np.nan)).where(~(SODUR > 2.5))


REGION = {'frontal': ['F3', 'F4'], 'central': ['C3', 'C4'], 'occipital': ['O1', 'O2']}
region = lambda fr, chs, index=None: fr.reindex(ids.index if index is None else index)[chs].mean(axis=1)

# ---- formatting
z = lambda s: (s - s.mean()) / s.std()
fmt_p = lambda q: '<0.001' if q < .001 else f'{q:.3f}'
sgn = lambda x: ('+' if x >= 0 else '−') + f'{abs(x):.2f}'


def col(src, ch):
    return src[ch].reindex(ids.index) if ch in src.columns else pd.Series(index=ids.index, dtype=float)


def omnibus(d, extra=''):
    a = anova_lm(smf.ols('Y ~ age + sex' + extra, d).fit(), smf.ols('Y ~ C(G) + age + sex' + extra, d).fit())
    return a['F'].iloc[1], a['Pr(>F)'].iloc[1]


def pairwise_p(d, a, b):
    s = d[d.G.isin([a, b])].copy(); s['X'] = (s.G == b).astype(int); s['Y'] = z(s.Y)
    return smf.ols('Y ~ X + age + sex', s).fit().pvalues['X']


def contrast(y, ref, tgt):
    d = pd.DataFrame({'Y': y, 'age': ids.age, 'sex': ids.sex, 'G': ids.Group}).dropna()
    d = d[d.G.isin([ref, tgt])].copy(); d['X'] = (d.G == tgt).astype(int); d['Y'] = z(d.Y)
    m = smf.ols('Y ~ X + age + sex', d).fit(); lo, hi = m.conf_int().loc['X']
    return m.params['X'], lo, hi, m.pvalues['X']


def deriv_table(spec, dec=2, logtest=False, summ='meansd', keep=None):
    """One row per derivation: group summaries, omnibus pFDR across the 9 derivations, and markers for pairwise
    contrasts (a PD vs controls, b DLB vs controls, c DLB vs PD) surviving FDR across the 27 contrasts,
    shown only where the omnibus test survives."""
    out = {}
    for label, src in spec:
        rows, ps, pw = [], [], []
        for ch in CH9:
            d = pd.DataFrame({'Y': col(src, ch), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group}).dropna()
            if keep is not None: d = d[d.index.isin(keep)]
            g = {k: d.Y[d.G == k] for k in GRP}
            cell = (lambda x: f'{x.median():.{dec}f} ({x.quantile(.25):.{dec}f}–{x.quantile(.75):.{dec}f})') if summ == 'mediqr' \
                else (lambda x: f'{x.mean():.{dec}f}±{x.std():.{dec}f}')
            dd = d.copy()
            if logtest: dd = dd[dd.Y > 0]; dd['Y'] = np.log(dd.Y)
            ps.append(omnibus(dd)[1]); rows.append([ch] + [cell(g[k]) for k in GRP])
            for (ref, tgt), mk in zip(CONTR, 'ᵃᵇᶜ'):
                pw.append((ch, mk, pairwise_p(d, ref, tgt)))
        q = multipletests(ps, method='fdr_bh')[1]
        qp = multipletests([x[2] for x in pw], method='fdr_bh')[1]
        mk = {}
        for (ch, m, _), qq in zip(pw, qp):
            if qq < .05: mk[ch] = mk.get(ch, '') + m
        for r, qq in zip(rows, q):
            marks = ''.join(sorted(mk.get(r[0], ''))) if qq < .05 else ''
            out[(label, r[0])] = [v.replace('-', '−') if v[:1] == '-' else v for v in r[1:]] + [fmt_p(qq) + marks]
    return out


def sens_table(spec, extra):
    """F and omnibus pFDR for the primary model and for the model with extra covariates; FDR across all rows."""
    recs, p1, p2 = [], [], []
    for label, src in spec:
        for ch in CH9:
            d = pd.DataFrame({'Y': col(src, ch), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group, 'ahi': ids.ahi,
                              'ad': ids.Antidepressant_YN, 'bz': ids.Benzodiazepines_YN, 'ch': ids.Cholinesterase_YN}).dropna(subset=['Y', 'age', 'sex'])
            F1, a = omnibus(d)
            _, b = omnibus(d.dropna(subset=[c for c in ('ad', 'bz', 'ch', 'ahi') if c in extra]), extra)
            recs.append((label, ch, F1)); p1.append(a); p2.append(b)
    q1 = multipletests(p1, method='fdr_bh')[1]; q2 = multipletests(p2, method='fdr_bh')[1]
    return {(l, c): [f'{F:.2f}', fmt_p(x), fmt_p(y)] for (l, c, F), x, y in zip(recs, q1, q2)}


def contrast_block(units, gate=None):
    """Standardised contrasts with 95% CI; asterisk where the contrast survives FDR across the block
    (and, if gate is given, the unit's omnibus pFDR < 0.05)."""
    rec = [(n, contrast(y, r, t)) for n, y in units for r, t in CONTR]
    q = multipletests([x[1][3] for x in rec], method='fdr_bh')[1]
    out = {}
    for i, (n, _) in enumerate(units):
        cells = []
        for j in range(3):
            (b, lo, hi, p), qq = rec[3 * i + j][1], q[3 * i + j]
            star = qq < .05 and (gate is None or gate[i] < .05)
            cells.append(f'{sgn(b)} ({sgn(lo)}, {sgn(hi)})' + (' *' if star else ''))
        out[n] = cells
    return out


def regional_table(meas, regs, index_keep=None):
    """Regional (two-derivation mean) rows: mean ± SD by group, omnibus pFDR across all rows,
    pairwise markers surviving FDR across the contrasts of each measure (gated on the omnibus test)."""
    rows, om, pw = [], [], []
    for lab, fr in meas:
        for rn, chs in regs:
            d = pd.DataFrame({'Y': region(fr, chs), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group})
            if index_keep is not None: d = d.loc[index_keep]
            d = d.dropna()
            om.append(omnibus(d)[1])
            rows.append((lab, rn, [f'{d.Y[d.G == g].mean():.2f}±{d.Y[d.G == g].std():.2f}' for g in GRP]))
            for (a, b), mk in zip(CONTR, 'ᵃᵇᶜ'):
                pw.append((lab, rn, mk, pairwise_p(d, a, b)))
    q = multipletests(om, method='fdr_bh')[1]
    Pw = pd.DataFrame(pw, columns=['lab', 'rn', 'mk', 'p'])
    Pw['q'] = Pw.groupby('lab').p.transform(lambda x: multipletests(x, method='fdr_bh')[1])
    out = {}
    for (lab, rn, cells), qq in zip(rows, q):
        mk = ''.join(Pw[(Pw.lab == lab) & (Pw.rn == rn) & (Pw.q < .05)].mk) if qq < .05 else ''
        out[(lab, rn)] = cells + [fmt_p(qq) + mk]
    return out


def omni(y):
    return omnibus(pd.DataFrame({'Y': y, 'age': ids.age, 'sex': ids.sex, 'G': ids.Group}).dropna())[1]


def matched_sample():
    """Age- and sex-matched triplets: each DLB participant, youngest first, with the nearest-age control and PD
    participant of the same sex (without replacement); the largest set of best-matched triplets with no group
    difference in age (ANOVA and Kruskal-Wallis p > 0.10)."""
    from scipy.stats import f_oneway, kruskal
    used, trip = set(), []
    for i in ids[ids.Group == 'DLB'].sort_values('age').index:
        pick = []
        for g in ('HC', 'PD'):
            c = ids[(ids.Group == g) & (ids.sex == ids.sex[i]) & ~ids.index.isin(used)]
            if not len(c): break
            pick.append((c.age - ids.age[i]).abs().idxmin())
        if len(pick) < 2: continue
        used.update(pick); ages = [ids.age[i]] + [ids.age[j] for j in pick]
        trip.append((pick[0], pick[1], i, max(ages) - min(ages)))
    trip.sort(key=lambda x: x[3])
    for K in range(len(trip), 4, -1):
        ix = [x for t in trip[:K] for x in t[:3]]; s = ids.loc[ix]
        if f_oneway(*[s.age[s.Group == g] for g in GRP]).pvalue > .10 and kruskal(*[s.age[s.Group == g] for g in GRP]).pvalue > .10: break
    return ix


def save(name, table, header):
    """Write {(section, row): [cells]} as a CSV in RESULTS."""
    rows = [[s if s is not None else '', r] + list(v) for (s, r), v in table.items()]
    pd.DataFrame(rows, columns=['section', 'row'] + header[:max(len(r) for r in rows) - 2]).to_csv(RESULTS + name + '.csv', index=False)
