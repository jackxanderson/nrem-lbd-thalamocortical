"""Sleep EEG tables: Supplementary Tables S2-S29 (spindles, slow oscillations, coupling, spectral power, PSI)."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from common import *

N2, N3 = ST['N2'], ST['N3']
FR_CE = [('Frontal (F3, F4)', REGION['frontal']), ('Central (C3, C4)', REGION['central'])]
FCO = FR_CE + [('Occipital (O1, O2)', REGION['occipital'])]
DENS = [('Slow spindle density (/min)', NR['slow_DENS']), ('Fast spindle density (/min)', NR['fast_DENS'])]
BANDS_LAB = ['Slow (0.5–1 Hz)', 'Delta (1–4 Hz)', 'Theta (4–8 Hz)', 'Alpha (8–12 Hz)', 'Sigma (12–16 Hz)', 'Beta (16–30 Hz)']
db = lambda d: 10 * np.log10(d.clip(lower=1e-9))
COUPLING = [('Slow spindles coupled (%)', pct_coupled('slow')), ('Fast spindles coupled (%)', pct_coupled('fast')),
            ('Slow spindle co-occurrence (surrogate z)', NR['slow_COUPL_OVERLAP_Z']), ('Fast spindle co-occurrence (surrogate z)', NR['fast_COUPL_OVERLAP_Z']),
            ('Slow spindle coupling strength (MRL z)', NR['slow_COUPL_MAG_Z']), ('Fast spindle coupling strength (MRL z)', NR['fast_COUPL_MAG_Z'])]
T = {}

# ---- per-derivation group comparisons
DERIV = {
 'S2': [dict(spec=DENS),
        dict(spec=[('Slow spindle amplitude (µV)', NR['slow_AMP']), ('Fast spindle amplitude (µV)', NR['fast_AMP'])], summ='mediqr', logtest=True, dec=1),
        dict(spec=[('Slow spindle duration (s)', NR['slow_DUR']), ('Fast spindle duration (s)', NR['fast_DUR'])])],
 'S5': [dict(spec=[('Centre frequency 11 Hz (/min)', NR['slow_DENS']), ('Centre frequency 12 Hz (/min)', NR['f12_DENS']),
                   ('Centre frequency 15 Hz (/min)', NR['fast_DENS']), ('Centre frequency 16 Hz (/min)', NR['f16_DENS'])])],
 'S7': [dict(spec=DENS, keep=set(ids.index[ids.Benzodiazepines_YN != 1]))],          # benzodiazepine users excluded
 'S10': [dict(spec=DENS, keep=set(ids.index[ids.ahi < 15]))],                        # AHI >= 15 excluded
 'S14': [dict(spec=[('Slow spindle density (/min)', N2['slow_DENS']), ('Fast spindle density (/min)', N2['fast_DENS'])])],
 'S15': [dict(spec=[('Slow oscillation density (/min)', NR['SO_RATE']), ('Peak-to-peak amplitude (µV)', NR['SO_AMP_P2P']), ('Duration (s)', NR['SO_DUR'])])],
 'S17': [dict(spec=[('Slow oscillation density (/min)', N3['SO_RATE']), ('Peak-to-peak amplitude (µV)', N3['SO_AMP_P2P']), ('Duration (s)', N3['SO_DUR'])])],
 'S18': [dict(spec=[('Slow oscillation density (/min)', PB['SO_RATE']), ('Peak-to-peak amplitude (µV)', PB['SO_AMP_P2P']), ('Duration (s)', PB['SO_DUR'])])],
 'S25': [dict(spec=[(b, SPEC['rel_' + b.split()[0].lower()]) for b in BANDS_LAB], dec=3)],
 'S26': [dict(spec=[(b, db(SPEC['abs_' + b.split()[0].lower()])) for b in BANDS_LAB], dec=1)],
 'S27': [dict(spec=[('Phase slope index, 3–20 Hz', PSI)], dec=3)],
 'S28': [dict(spec=[(b, PSIB[b.split()[0].lower()]) for b in BANDS_LAB[1:]], dec=3)],
}
for k, specs in DERIV.items():
    T[k] = {}
    for s in specs: T[k].update(deriv_table(**s))

# ---- sensitivity to medication and AHI (omnibus F and pFDR, primary vs extended model)
MEDX = ' + ad + bz + ch'
T['S6'] = sens_table(DENS, MEDX)
T['S9'] = sens_table(DENS, ' + ahi')
T['S16'] = sens_table([('Slow oscillation density (/min)', NR['SO_RATE'])], MEDX)

# ---- standardised contrasts with 95% CI
logf = lambda d: np.log(d.where(d > 0))
BYCH = DENS + [('Slow spindle duration (s)', NR['slow_DUR']), ('Fast spindle duration (s)', NR['fast_DUR']),
               ('Slow spindle amplitude (log µV)', logf(NR['slow_AMP'])), ('Fast spindle amplitude (log µV)', logf(NR['fast_AMP'])),
               ('Slow oscillation density (/min)', NR['SO_RATE']), ('Slow oscillation peak-to-peak amplitude (µV)', NR['SO_AMP_P2P']),
               ('Slow oscillation duration (s)', NR['SO_DUR'])]
T['S3'] = {}                                   # FDR within each measure; asterisk gated on the omnibus test
for lab, fr in BYCH:
    units = [(ch, col(fr, ch)) for ch in CH9]
    gate = multipletests([omnibus(pd.DataFrame({'Y': y, 'age': ids.age, 'sex': ids.sex, 'G': ids.Group}).dropna())[1] for _, y in units], method='fdr_bh')[1]
    for k, v in contrast_block(units, gate).items(): T['S3'][(lab, k)] = v
RU = [[(rn, region(fr, chs)) for rn, chs in FR_CE] for _, fr in COUPLING]
gq = iter(multipletests([omnibus(pd.DataFrame({'Y': y, 'age': ids.age, 'sex': ids.sex, 'G': ids.Group}).dropna())[1] for u in RU for _, y in u], method='fdr_bh')[1])
for (lab, _), u in zip(COUPLING, RU):
    for k, v in contrast_block(u, [next(gq) for _ in u]).items(): T['S3'][(lab, k)] = v
T['S4'] = {}                                   # every derivation, ungated
for lab, fr in BYCH + COUPLING:
    for k, v in contrast_block([(ch, col(fr, ch)) for ch in CH9]).items(): T['S4'][(lab, k)] = v

# ---- S8: within DLB, cholinesterase inhibitor users vs non-users (FDR across the ten rows)
Mi = M.set_index('ID'); DLB = Mi.index[Mi.Group == 'DLB']
rg = lambda fr, chs: fr.reindex(DLB)[chs].mean(axis=1)
F_, C_ = REGION['frontal'], REGION['central']
rec = []
for lab, y in [('Slow spindle density, frontal', rg(NR['slow_DENS'], F_)), ('Fast spindle density, frontal', rg(NR['fast_DENS'], F_)),
               ('Slow spindle density, central', rg(NR['slow_DENS'], C_)), ('Fast spindle density, central', rg(NR['fast_DENS'], C_)),
               ('SO density, frontal', rg(NR['SO_RATE'], F_)), ('SO density, central', rg(NR['SO_RATE'], C_)),
               ('Slow spindle coupling strength MRL z, frontal', rg(NR['slow_COUPL_MAG_Z'], F_)), ('Slow spindle coupling strength MRL z, central', rg(NR['slow_COUPL_MAG_Z'], C_)),
               ('Fast spindle coupling strength MRL z, frontal', rg(NR['fast_COUPL_MAG_Z'], F_)), ('Fast spindle coupling strength MRL z, central', rg(NR['fast_COUPL_MAG_Z'], C_))]:
    d = pd.DataFrame({'Y': y, 'X': num(Mi.Cholinesterase_YN).reindex(DLB), 'age': num(Mi.Age_at_study_date).reindex(DLB), 'sex': num(Mi.Sex).reindex(DLB)}).dropna()
    d['Ys'] = z(d.Y); m = smf.ols('Ys ~ X + age + sex', d).fit(); lo, hi = m.conf_int().loc['X']
    a, b = d.Y[d.X == 1], d.Y[d.X == 0]
    rec.append([lab, f'{a.mean():.2f}±{a.std():.2f}', f'{b.mean():.2f}±{b.std():.2f}', f'{sgn(m.params.X)} ({sgn(lo)}, {sgn(hi)})', m.pvalues.X, len(a), len(b)])
q8 = multipletests([r[4] for r in rec], method='fdr_bh')[1]
T['S8'] = {(f'users n={rec[0][5]}, non-users n={rec[0][6]}', r[0]): r[1:4] + [fmt_p(q)] for r, q in zip(rec, q8)}

if HAS_PLATFORM:
    # ---- S11: recording platform as a covariate (FDR across all rows of the table)
    SPEC11 = [(lab, fr, FR_CE) for lab, fr in DENS + [('Slow oscillation density (/min)', NR['SO_RATE']), COUPLING[4], COUPLING[5]]] + \
             [(lab, SPEC['rel_' + b], FCO) for b, lab in [('slow', 'Relative slow power, 0.5–1 Hz'), ('delta', 'Relative delta power, 1–4 Hz'),
              ('theta', 'Relative theta power, 4–8 Hz'), ('alpha', 'Relative alpha power, 8–12 Hz'), ('sigma', 'Relative sigma power, 12–16 Hz'), ('beta', 'Relative beta power, 16–30 Hz')]]
    rec, p1, p2 = [], [], []
    for lab, fr, regs in SPEC11:
        for rn, chs in regs:
            d = pd.DataFrame({'Y': region(fr, chs), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group, 'plat': ids.srate}).dropna()
            F, a = omnibus(d); _, b = omnibus(d, ' + C(plat)')
            rec.append((lab, rn, F)); p1.append(a); p2.append(b)
    q1, q2 = multipletests(p1, method='fdr_bh')[1], multipletests(p2, method='fdr_bh')[1]
    T['S11'] = {(l, r): [f'{F:.2f}', fmt_p(x), fmt_p(y)] for (l, r, F), x, y in zip(rec, q1, q2)}

# ---- S12: feature-by-group interaction (mixed model) and group-by-age interactions
base = pd.DataFrame({'age': ids.age, 'sex': ids.sex, 'G': ids.Group})
T['S12'] = {}
sec1 = 'Feature-by-group interaction (mixed model, likelihood ratio test)'
for rn, chs in (('frontal', F_), ('central', C_)):
    feats = {'sd': region(NR['slow_DENS'], chs), 'fd': region(NR['fast_DENS'], chs), 'so': region(NR['SO_RATE'], chs), 'fc': region(NR['fast_COUPL_MAG_Z'], chs)}
    L = pd.concat([base.assign(Y=z(v), feat=k, ID=base.index) for k, v in feats.items()]).dropna()
    m1 = smf.mixedlm('Y ~ C(feat) * C(G) + age + sex', L, groups=L.ID).fit(reml=False)
    m0 = smf.mixedlm('Y ~ C(feat) + C(G) + age + sex', L, groups=L.ID).fit(reml=False)
    lr = 2 * (m1.llf - m0.llf)
    T['S12'][(sec1, f'Four features, {rn} ({"F3+F4" if rn == "frontal" else "C3+C4"})')] = [f'χ²(6)={lr:.1f}', f'{stats.chi2.sf(lr, 6):.3f}']
ga = []
for rn, chs in (('frontal', F_), ('central', C_)):
    for lab, fr in [('Slow spindle density', NR['slow_DENS']), ('Fast spindle density', NR['fast_DENS']), ('Slow oscillation density', NR['SO_RATE']),
                    ('Slow spindle coupling strength (MRL z)', NR['slow_COUPL_MAG_Z']), ('Fast spindle coupling strength (MRL z)', NR['fast_COUPL_MAG_Z'])]:
        d = base.assign(Y=region(fr, chs)).dropna()
        lr = 2 * (smf.ols('Y ~ C(G) * age + sex', d).fit().llf - smf.ols('Y ~ C(G) + age + sex', d).fit().llf)
        ga.append((f'{lab}, {rn}', lr, stats.chi2.sf(lr, 2)))
qg = multipletests([x[2] for x in ga], method='fdr_bh')[1]
for (l, lr, p), q in zip(ga, qg):
    T['S12'][('Group-by-age interaction (each measure separately, likelihood ratio test)', l)] = [f'χ²(2)={lr:.1f}', f'{p:.3f} ({q:.3f})']

# ---- S13: age- and sex-matched subsample (see common.matched_sample)
MATCH = matched_sample()
MEAS13 = DENS + [('Slow oscillation density (/min)', NR['SO_RATE']), COUPLING[4], COUPLING[5]]
T['S13'] = regional_table(MEAS13, FR_CE, index_keep=MATCH)

# ---- S19-S21: coupling counts and regional coupling (omnibus FDR across the 12 tests, pairwise across 6 per measure)
cpl = regional_table(COUPLING, FR_CE)
T['S20'] = {k: v for k, v in cpl.items() if 'coupled' in k[0]}
T['S21'] = {k: v for k, v in cpl.items() if 'coupled' not in k[0]}
T['S19'] = {}
for b, lab in (('slow', 'Slow spindles'), ('fast', 'Fast spindles')):
    Nn = NR[f'{b}_N'].reindex(ids.index)[CH9]; Cc = NR[f'{b}_COUPL_OVERLAP'].reindex(ids.index)[CH9]
    pc = pct_coupled(b).reindex(ids.index)[CH9].mean(axis=1); n10 = Nn.mean(axis=1) >= 10
    for g, gl in zip(GRP, ('Controls', 'PD', 'DLB')):
        m = ids.Group == g; Nm, Cm = Nn.mean(axis=1)[m].dropna(), Cc.mean(axis=1)[m].dropna()
        T['S19'][(lab, gl)] = [f'{Nm.median():.0f} ({Nm.min():.0f}–{Nm.max():.0f})', f'{Cm.median():.0f} ({Cm.min():.0f}–{Cm.max():.0f})',
                               f'{pc[m].mean():.1f}±{pc[m].std():.1f}', str(int(n10[m].sum()))]

# ---- S22: dependence of coupling measures on spindle count (Spearman)
T['S22'] = {}
for b, lab in (('slow', 'Slow spindles'), ('fast', 'Fast spindles')):
    for rn, chs in FR_CE:
        n = region(NR[f'{b}_N'], chs)
        for nm, fr in (('Mean resultant vector length, raw', NR[f'{b}_COUPL_MAG']), ('Coupling strength, MRL z', NR[f'{b}_COUPL_MAG_Z']), ('Proportion coupled (%)', pct_coupled(b))):
            d = pd.DataFrame({'n': n, 'y': region(fr, chs), 'G': ids.Group}).dropna(); r, p = spearmanr(d.n, d.y)
            T['S22'][(lab, f'{nm}, {rn.split(" ")[0].lower()}')] = [sgn(r), fmt_p(p)] + [sgn(spearmanr(d.n[d.G == g], d.y[d.G == g])[0]) for g in GRP]

# ---- S23: MRL with event count held constant (10 coupled spindles drawn 200 times, participants with >= 10)
rng = np.random.default_rng(2026)
ev = pd.read_csv(LUNA + 'cplN_events_slim.tsv', sep='\t', usecols=['ID', 'CH', 'F', 'SO_PHASE_ANCHOR']); ev['ID'] = ev.ID.astype(str)
ev = ev[ev.ID.isin(ids.index) & ev.SO_PHASE_ANCHOR.notna() & ev.CH.isin(F_ + C_) & ev.F.isin([11.0, 15.0])]
ev = ev.sort_values(['F', 'ID', 'CH'], kind='stable')
def mrl10(ph):
    if len(ph) < 10: return np.nan
    th = np.deg2rad(ph)
    return np.mean([np.abs(np.exp(1j * rng.choice(th, 10, replace=False)).mean()) for _ in range(200)])
R10 = ev.groupby(['F', 'ID', 'CH'], sort=True).SO_PHASE_ANCHOR.apply(lambda s: mrl10(s.values)).unstack()
rows23, om, pw = [], [], []
for f, b in [(11.0, 'Slow spindles'), (15.0, 'Fast spindles')]:
    for rn, chs in FR_CE:
        v = R10.loc[f].reindex(ids.index)[chs].mean(axis=1)
        d = pd.DataFrame({'Y': v, 'age': ids.age, 'sex': ids.sex, 'G': ids.Group}).dropna()
        om.append(omnibus(d)[1])
        rows23.append((b, rn, [f'{d.Y[d.G == g].mean():.3f}±{d.Y[d.G == g].std():.3f} (n={int((d.G == g).sum())})' for g in GRP]))
        for (a, c), mk in zip(CONTR, 'ᵃᵇᶜ'): pw.append((b, rn, mk, contrast(v, a, c)[3]))
q = multipletests(om, method='fdr_bh')[1]
Pw = pd.DataFrame(pw, columns=['b', 'rn', 'mk', 'p']); Pw['q'] = Pw.groupby('b').p.transform(lambda x: multipletests(x, method='fdr_bh')[1])
T['S23'] = {(b, rn): cells + [fmt_p(qq) + (''.join(Pw[(Pw.b == b) & (Pw.rn == rn) & (Pw.q < .05)].mk) if qq < .05 else '')]
            for (b, rn, cells), qq in zip(rows23, q)}

# ---- S24: preferred phase, between-participant agreement (Rayleigh test on participant mean phases)
def cmean(a):
    a = np.deg2rad(a.dropna()); return np.nan if not len(a) else np.rad2deg(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360
T['S24'] = {}
for b, bl in (('slow', 'Slow spindles'), ('fast', 'Fast spindles')):
    for rn, chs in FR_CE:
        ph = NR[f'{b}_COUPL_ANGLE'].reindex(ids.index)[chs].apply(cmean, axis=1)
        for g, gl in zip(GRP, ('Controls', 'PD', 'DLB')):
            a = np.deg2rad(ph[ids.Group == g].dropna()); n = len(a); R = np.hypot(np.sin(a).mean(), np.cos(a).mean())
            p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n))
            T['S24'][(f'{bl}, {rn.split(" ")[0].lower()} {rn[rn.index("("):]}', gl)] = [str(n), f'{np.rad2deg(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360:.0f}°', f'{R:.3f}', fmt_p(p)]

# ---- S29: PSI adjusted for fast spindle density at the same derivation (FDR across all rows)
T['S29'] = {}
recs, p1, p2 = [], [], []
for lab, src in [('Broadband, 3–20 Hz', PSI)] + [(n, PSIB[k]) for n, k in [('Delta (1–4 Hz)', 'delta'), ('Theta (4–8 Hz)', 'theta'), ('Alpha (8–12 Hz)', 'alpha'),
                                                                             ('Sigma (12–16 Hz)', 'sigma'), ('Beta (16–30 Hz)', 'beta')]]:
    for ch in CH9:
        d = pd.DataFrame({'Y': col(src, ch), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group, 'fd': NR['fast_DENS'].reindex(ids.index)[ch]}).dropna(subset=['Y', 'age', 'sex'])
        F, a = omnibus(d); _, b = omnibus(d.dropna(subset=['fd']), ' + fd')
        recs.append((lab, ch, F)); p1.append(a); p2.append(b)
q1, q2 = multipletests(p1, method='fdr_bh')[1], multipletests(p2, method='fdr_bh')[1]
T['S29'] = {(l, c): [f'{F:.2f}', fmt_p(x), fmt_p(y)] for (l, c, F), x, y in zip(recs, q1, q2)}

if HAS_PLATFORM:
    # ---- S11 footnote: group contrasts within each recording platform where both groups have >= 10 participants
    #      (two-group models with age and sex; FDR across the ten regional measures within each platform)
    WP = []
    for plat, (ref, tgt) in ((500, ('PD', 'DLB')), (512, ('HC', 'PD'))):
        keep = ids.srate == plat; rec = []
        for lab, fr in DENS + [('Slow oscillation density (/min)', NR['SO_RATE']), COUPLING[4], COUPLING[5]]:
            for rn, chs in FR_CE:
                d = pd.DataFrame({'Y': region(fr, chs), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group})[keep].dropna()
                d = d[d.G.isin([ref, tgt])].copy(); d['X'] = (d.G == tgt).astype(int); d['Y'] = z(d.Y)
                m = smf.ols('Y ~ X + age + sex', d).fit(); lo, hi = m.conf_int().loc['X']
                rec.append([f'{plat} Hz', f'{tgt} vs {ref}', lab, rn, m.params.X, lo, hi, m.pvalues.X, int((d.G == ref).sum()), int((d.G == tgt).sum())])
        q = multipletests([r[7] for r in rec], method='fdr_bh')[1]
        WP += [r + [qq] for r, qq in zip(rec, q)]
    WITHIN_PLATFORM = pd.DataFrame(WP, columns=['platform', 'contrast', 'measure', 'region', 'beta', 'ci_low', 'ci_high', 'p', 'n_ref', 'n_target', 'pFDR'])

HEAD = {'deriv': ['Controls', 'PD', 'DLB', 'pFDR'], 'sens': ['F', 'pFDR (age, sex)', 'pFDR (extended)'], 'contr': ['PD vs controls', 'DLB vs controls', 'DLB vs PD']}
HEADER = {**{k: HEAD['deriv'] for k in list(DERIV) + ['S13', 'S20', 'S21', 'S23']}, **{k: HEAD['sens'] for k in ('S6', 'S9', 'S16', 'S11', 'S29')},
          'S3': HEAD['contr'], 'S4': HEAD['contr'], 'S8': ['Users', 'Non-users', 'β (95% CI)', 'pFDR'], 'S12': ['Statistic', 'p (pFDR)'],
          'S19': ['Spindles, median (range)', 'Coupled spindles, median (range)', '% coupled', 'n with >= 10 spindles'],
          'S22': ['ρ', 'p', 'ρ controls', 'ρ PD', 'ρ DLB'], 'S24': ['n', 'Mean phase', 'R', 'Rayleigh p']}

if __name__ == '__main__':
    for k in sorted(T, key=lambda x: int(x[1:])):
        save(f'Table_{k}', T[k], HEADER[k]); print(k, len(T[k]), 'rows')
    if HAS_PLATFORM: WITHIN_PLATFORM.round(4).to_csv(RESULTS + 'Table_S11_within_platform.csv', index=False)
