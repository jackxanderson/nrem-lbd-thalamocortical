"""Table 1 (participants), Table 2 (sleep macroarchitecture) and Supplementary Table S1 (recording platform).
The cohort is the 107 participants with EEG (55 controls, 31 PD, 21 DLB)."""
import numpy as np, pandas as pd
from scipy.stats import kruskal, mannwhitneyu, chi2_contingency, fisher_exact
from common import *

Mi = M.set_index('ID'); d = Mi.loc[list(ids.index)]; G = d.Group
marks = 'abc'




def kw(v, table1=True):
    """Kruskal-Wallis across the three groups; pairwise Mann-Whitney marks (a PD vs controls, b DLB vs controls, c DLB vs PD) where p < 0.05."""
    p = kruskal(*[v[G == g].dropna() for g in GRP]).pvalue; mk = ''
    if p < .05:
        for (a, b), m in zip(CONTR, marks):
            if mannwhitneyu(v[G == a].dropna(), v[G == b].dropna()).pvalue < .05: mk += m
    return fmt_p(p) + (','.join(mk) if table1 else mk.translate(str.maketrans('abc', 'ᵃᵇᶜ')))


T1 = {}
# Disease duration is not in the master file in usable form (text, 16 patients), so its row is not computed here.
for lab, c, dec, scope in [('Age', 'Age_at_study_date', 2, 'all'),
                           ('Education', 'Years_of_education', 2, 'all'), ('MMSE', 'MMSE_result_macro', 2, 'all'),
                           ('Epworth Sleepiness Scale', 'ESS_macro', 2, 'all'), ('SCOPA Sleep Night', 'SCOPA_S_Nocturl_', 2, 'pt'),
                           ('SCOPA Sleep Day', 'SCOPA_S_Daytime', 2, 'pt'), ('RBD Screening Questionnaire', 'REMSBD_Total', 2, 'pt'),
                           ('Sniffin’ Sticks', 'Total_Sniffin_Sticks_macro', 2, 'pt'), ('MDS-UPDRS III', 'MDUPDRS_Section_III_Total_macro', 2, 'pt'),
                           ('LEDD total (mg/d)', 'DDE', 0, 'pt')]:
    v = num(d[c]); gs = GRP if scope == 'all' else ['PD', 'DLB']
    cells = [f'{v[G == g].mean():.{dec}f}±{v[G == g].std():.{dec}f}' if g in gs else '-' for g in GRP]
    T1[(None, lab)] = cells + [kw(v) if scope == 'all' else fmt_p(mannwhitneyu(v[G == 'PD'].dropna(), v[G == 'DLB'].dropna()).pvalue)]
    if lab == 'Age': T1[(None, 'Age Range')] = [f'{v[G == g].min():.0f}-{v[G == g].max():.0f}' for g in GRP] + ['-']
for lab, c, scope in [('Male (n,%)', 'Sex', 'all'), ('PSG Confirmed RBD', 'RBD_PSG', 'pt'), ('Benzodiazepines (% on)', 'Benzodiazepines_YN', 'all'),
                      ('Antidepressants (% on)', 'Antidepressant_YN', 'all'), ('Cholinesterase Inhibitors (% on)', 'Cholinesterase_YN', 'all')]:
    pos = num(d[c]) == 1; gs = GRP if scope == 'all' else ['PD', 'DLB']
    cells = [f'{int(pos[G == g].sum())} ({100 * pos[G == g].sum() / (G == g).sum():.1f}%)' if g in gs else '-' for g in GRP]
    tab = lambda grp: np.array([[int(pos[G == g].sum()), int((G == g).sum() - pos[G == g].sum())] for g in grp])
    if scope == 'all':          # chi-square across groups; pairwise Fisher marks where p < 0.05
        p = chi2_contingency(tab(GRP)).pvalue
        mk = ''.join(m for (a, b), m in zip(CONTR, marks) if p < .05 and fisher_exact(tab((a, b)))[1] < .05)
        pc = fmt_p(p) + ','.join(mk)
    else:
        pc = fmt_p(fisher_exact(tab(gs))[1])
    T1[(None, lab)] = cells + [pc]

# ---- Table 2: sleep macroarchitecture (Kruskal-Wallis; n shown where data are missing)
ret = sp[sp.F == 15].groupby('ID').MINS.median().reindex(d.index)       # retained N2 + N3 after artefact rejection
tot = num(d.macro_N2_min) + num(d.macro_N3_min); hyp = num(d.macro_TST_min).notna()
T2 = {}
for lab, v, dec in [('Total sleep time (min)', d.macro_TST_min, 1), ('WASO (min)', d.macro_WASO_min, 1), ('Sleep efficiency (%)', d.Sleep_efficiency, 1),
                    ('Sleep latency (min)', d['Sleep_latency_(min)'], 1), ('REM onset latency (min)', d['REM_latency_(min)'], 1),
                    ('N1 % TST', d.macro_N1_pct_TST, 1), ('N2 % TST', d.macro_N2_pct_TST, 1), ('N3 % TST', d.macro_N3_pct_TST, 1),
                    ('REM % TST', d.macro_R_pct_TST, 1), ('N1 % NREM', d.macro_N1_pct_NREM, 1),
                    ('N2 + N3 retained for analysis (min)', ret.where(hyp), 1), ('Proportion of N2 + N3 retained (%)', 100 * ret / tot, 1),
                    ('AHI (events/h)', d['Total_AHI_(events/hr)'], 1), ('RDI (events/h)', d['Total_RDI_(events/hr)_'], 1), ('RERA index', d.RERA_index_, 2),
                    ('Minimum SpO2 (%)', d['Minimum_SpO2_during_sleep_(%'], 1), ('Total arousal index (/h)', d['Total_arousal_index_(arousals/hr)'], 2),
                    ('PLM arousal index (/h)', d['PLM_arousal_index_(arousals/hr)_'], 2)]:
    v = num(v); cells = []
    for g in GRP:
        x = v[G == g].dropna(); cells.append(f'{x.mean():.{dec}f}±{x.std():.{dec}f}' + (f' (n={len(x)})' if len(x) < (G == g).sum() else ''))
    T2[(None, lab)] = cells + [kw(v, table1=False)]

# ---- S1: recording platform and acquisition period by group
S1 = {}
inf = info.set_index('ID').reindex(d.index)
for g, gl in zip(GRP, ('Controls', 'PD', 'DLB')):
    s = inf[G == g]; n5, n12 = int((s.srate == 500).sum()), int((s.srate == 512).sum())
    if not HAS_PLATFORM: S1[(None, gl)] = [str((G == g).sum())] + ['EEG_platform missing'] * 3 + ['not shared'] * 2; continue
    S1[(None, gl)] = [str((G == g).sum()), str(n5), str(n12), f'{100 * n5 / (G == g).sum():.1f}', f'{s.rec_year.median():.0f}' if 'rec_year' in s else 'not shared', f'{s.rec_year.min():.0f}–{s.rec_year.max():.0f}' if 'rec_year' in s else 'not shared']
fs8 = num(Mi.fs8_total_whole).notna() & Mi.index.isin(ids.index)
for g in ('PD', 'DLB'):
    m = (Mi.Group == g) & fs8
    S1[('Thalamic segmentation, n', g)] = [f'{int(m.sum())}']

if __name__ == '__main__':
    print('cohort', G.value_counts().to_dict())
    save('Table_1', T1, ['Controls', 'PD', 'DLB', 'p'])
    save('Table_2', T2, ['Controls', 'PD', 'DLB', 'p'])
    save('Table_S1', S1, ['n', '500 Hz', '512 Hz', '% 500 Hz', 'Recording year, median', 'Recording year, range'])
