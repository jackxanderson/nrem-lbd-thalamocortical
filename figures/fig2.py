"""Figure 2: frontal (F3 + F4) spindle-SO coupling. (a) coupled spindles per minute of NREM, (b) % of spindles coupled,
(c) coupling strength (MRL z), (d) SO phase at the spindle peak: histograms and roses."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vstyle import *
import common as E
from statsmodels.stats.anova import anova_lm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
OUT = E.RESULTS
ids, NR = E.ids, E.ST['NREM']
reg = lambda fr, chs=('F3', 'F4'): fr.reindex(ids.index)[list(chs)].mean(axis=1)
pct = lambda b: (100 * NR[f'{b}_COUPL_OVERLAP'] / NR[f'{b}_N'].replace(0, np.nan)).where(~(E.SODUR > 2.5))
z = lambda v: (v - v.mean()) / v.std()
# ---- regional stats exactly as S20/S21: omnibus FDR across 12, pairwise FDR across the 6 of each measure
MEAS = [('pct_slow', pct('slow')), ('pct_fast', pct('fast')), ('ovz_slow', NR['slow_COUPL_OVERLAP_Z']), ('ovz_fast', NR['fast_COUPL_OVERLAP_Z']),
        ('mrl_slow', NR['slow_COUPL_MAG_Z']), ('mrl_fast', NR['fast_COUPL_MAG_Z'])]
REGS = [('Frontal', ['F3', 'F4']), ('Central', ['C3', 'C4'])]
om, pw = {}, []
for lab, fr in MEAS:
    for rn, chs in REGS:
        d = pd.DataFrame({'Y': reg(fr, chs), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group}).dropna()
        om[(lab, rn)] = anova_lm(smf.ols('Y ~ age + sex', d).fit(), smf.ols('Y ~ C(G) + age + sex', d).fit())['Pr(>F)'].iloc[1]
        for a, b in E.CONTR:
            s_ = d[d.G.isin([a, b])].copy(); s_['X'] = (s_.G == b).astype(int); s_['Y'] = z(s_.Y)
            pw.append(dict(lab=lab, rn=rn, a=a, b=b, p=smf.ols('Y ~ X + age + sex', s_).fit().pvalues['X']))
oq = dict(zip(om, multipletests(list(om.values()), method='fdr_bh')[1]))
P = pd.DataFrame(pw); P['q'] = P.groupby('lab').p.transform(lambda x: multipletests(x, method='fdr_bh')[1])
# ---- panel a: coupled spindles per minute of NREM (count / (N / density)); its own family:
#      omnibus FDR across the 4 region x class tests, pairwise FDR across the 6 contrasts of each class
rate = lambda b: NR[f'{b}_COUPL_OVERLAP'] / (NR[f'{b}_N'] / NR[f'{b}_DENS']).replace(0, np.nan)
oma, pwa = {}, []
for b in ['slow', 'fast']:
    for rn, chs in REGS:
        d = pd.DataFrame({'Y': reg(rate(b), chs), 'age': ids.age, 'sex': ids.sex, 'G': ids.Group}).dropna()
        oma[(f'cnt_{b}', rn)] = anova_lm(smf.ols('Y ~ age + sex', d).fit(), smf.ols('Y ~ C(G) + age + sex', d).fit())['Pr(>F)'].iloc[1]
        for a, c in E.CONTR:
            s_ = d[d.G.isin([a, c])].copy(); s_['X'] = (s_.G == c).astype(int); s_['Y'] = z(s_.Y)
            pwa.append(dict(lab=f'cnt_{b}', rn=rn, a=a, b=c, p=smf.ols('Y ~ X + age + sex', s_).fit().pvalues['X']))
oq.update(dict(zip(oma, multipletests(list(oma.values()), method='fdr_bh')[1])))
Pa = pd.DataFrame(pwa); Pa['q'] = Pa.groupby('lab').p.transform(lambda x: multipletests(x, method='fdr_bh')[1])
P = pd.concat([P, Pa], ignore_index=True)
STATS = {'omnibus_q': {f'{k[0]}|{k[1]}': v for k, v in oq.items()}, 'pairs': P}

fig = plt.figure(figsize=(12.2, 3.75), dpi=300)
W, B0 = .232, .17
axs = [fig.add_axes([.05 + i * .288, B0, W, .77]) for i in range(3)]
PAN = [('cnt', {'slow': reg(rate('slow')), 'fast': reg(rate('fast'))}, 'Coupled spindles per minute of NREM'),
       ('pct', {'slow': reg(pct('slow')), 'fast': reg(pct('fast'))}, 'Spindles coupled to an SO (%)'),
       ('mrl', {'slow': reg(NR['slow_COUPL_MAG_Z']), 'fast': reg(NR['fast_COUPL_MAG_Z'])}, 'Coupling strength (MRL z)')]
for ax, (key, dat, ylab) in zip(axs, PAN):
    allv = pd.concat(list(dat.values())).dropna(); hi, lo = allv.max(), min(0, allv.min()); span = hi - lo
    step, tick = span * .085, span * .016; top = hi
    for bi, b in enumerate(['slow', 'fast']):
        for gi, g in enumerate(GRPS):
            violin(ax, bi * 4 + gi, dat[b].reindex(ids.index[ids.Group == g]).dropna(), g, width=.85, lw=1.0, ms=(7.5, 9))
        lab = f'{key}_{b}'
        if oq[(lab, 'Frontal')] >= .05: continue
        pp = P[(P.lab == lab) & (P.rn == 'Frontal') & (P.q < .05)]
        bmax = max(dat[b].reindex(ids.index[ids.Group == g]).max() for g in GRPS)
        pos = {'HC': 0, 'PD': 1, 'DLB': 2}; k = 0
        order = [('HC', 'PD'), ('PD', 'DLB'), ('HC', 'DLB')]
        for a, c in order:
            r = pp[(pp.a == a) & (pp.b == c)]
            if not len(r): continue
            y = bmax + step * (.6 + 1.1 * k)
            bracket(ax, bi * 4 + pos[a], bi * 4 + pos[c], y, tick, pstr(r.q.iloc[0]), fs=8); k += 1; top = max(top, y)
    if key == 'mrl': ax.axhline(0, color='#e3e3e3', lw=.9, zorder=0)
    ax.set_ylim(lo - span * .03 if lo < 0 else 0, top + span * .12)
    ax.set_xticks([1, 5]); ax.set_xticklabels(['Slow\nspindles', 'Fast\nspindles'], fontsize=9.5)
    ax.set_ylabel(ylab, fontsize=9.5); ax.tick_params(axis='y', labelsize=8.5); ax.set_xlim(-.8, 6.8)
    ax.spines[['top', 'right']].set_visible(False)
h = [Patch(fc=FILL[g], ec=EDGE, label=GLAB[g]) for g in GRPS] + [
    Line2D([], [], marker='D', ms=7, mfc='#f3c740', mec=EDGE, ls='none', label='Mean'),
    Line2D([], [], marker=(6, 2, 0), ms=8, color=EDGE, ls='none', label='Median'),
    Line2D([], [], color=EDGE, lw=1.0, label='1st / 3rd quartile')]
fig.legend(handles=h, loc='upper left', bbox_to_anchor=(.875, .95), frameon=False, fontsize=9.5, handlelength=1.4, labelspacing=.55)
fig.savefig(OUT + 'fig2_abc.png', dpi=300, facecolor='white'); plt.close(fig)

# ---------------- d: phase histograms + roses
ev = pd.read_csv(E.LUNA + 'cplN_events_slim.tsv', sep='\t', low_memory=False); ev['ID'] = ev.ID.astype(str)
ev = ev[ev.CH.isin(['F3', 'F4']) & ev.ID.isin(ids.index) & ev.SO_PHASE_ANCHOR.notna()]
if True:
    k = pd.MultiIndex.from_arrays([ev.ID, ev.CH]); ev = ev[~k.isin(list(E.EXCLUDE))]
NB = 18; edges = np.linspace(0, 360, NB + 1); ctr = (edges[:-1] + edges[1:]) / 2
def cmean(a):
    a = np.deg2rad(a.dropna()); return np.nan if not len(a) else np.rad2deg(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360
fig = plt.figure(figsize=(12.2, 6.55), dpi=300)
COLX = [(.095, .225), (.355, .13), (.58, .225), (.84, .13)]
ROWY = [.70, .385, .07]; RH = .225
ROSE = {}; HMAX = {}; YTOP = 40
for ci, (b, fc) in enumerate([('slow', 11.0), ('fast', 15.0)]):
    ph = NR[f'{b}_COUPL_ANGLE'].reindex(ids.index)[['F3', 'F4']].apply(cmean, axis=1)
    for ri, g in enumerate(GRPS):
        gi = ids.index[ids.Group == g]
        e = ev[(ev.F == fc) & ev.ID.isin(gi)]
        H = []
        for pid, x in e.groupby('ID').SO_PHASE_ANCHOR:
            if len(x) >= 10: H.append(100 * np.histogram(x % 360, edges)[0] / len(x))
        H = np.array(H); m, se = H.mean(0), H.std(0, ddof=1) / np.sqrt(len(H))
        x0, w = COLX[2 * ci]; ax = fig.add_axes([x0, ROWY[ri], w, RH])
        rng = np.random.default_rng(1)          # individual participants as points (journal policy for bar graphs)
        for j in range(NB):
            ax.scatter(ctr[j] + rng.uniform(-6, 6, len(H)), H[:, j], s=2.2, color='#555555', alpha=.35, lw=0, zorder=2, clip_on=True)
        ax.bar(ctr, m, width=20, color=FILL[g], alpha=.55, edgecolor='#333333', lw=.8, zorder=1)
        ax.errorbar(ctr, m, yerr=se, fmt='none', ecolor='#111111', elinewidth=.8, capsize=2, zorder=3)
        HMAX[(b, g)] = float(H.max())
        for xv in (90, 270): ax.axvline(xv, color='#e3e3e3', lw=.8, zorder=0)
        ax.set_xlim(0, 360); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_ylim(0, YTOP)
        ax.set_yticks(np.arange(0, YTOP + .1, 10)); ax.tick_params(labelsize=8.5)
        ax.spines[['top', 'right']].set_visible(False); ax.set_ylabel('Coupled\nspindles (%)', fontsize=9.5, linespacing=1.0)
        if ri == 0:
            ax.text(90, YTOP * .98, 'trough', ha='center', va='top', fontsize=8, color='#8a8a8a'); ax.text(270, YTOP * .98, 'peak', ha='center', va='top', fontsize=8, color='#8a8a8a')
        if ri < 2: ax.set_xticklabels([])
        else: ax.set_xlabel('SO phase at spindle peak (°)', fontsize=9.5)
        if ci == 0: fig.text(.018, ROWY[ri] + RH / 2, GLAB[g], rotation=90, va='center', ha='center', fontsize=11, fontweight='bold', color=FILL[g])
        # rose
        a = np.deg2rad(ph.reindex(gi).dropna()); n = len(a); C, S = np.cos(a).mean(), np.sin(a).mean(); R = np.hypot(C, S)
        mu = np.rad2deg(np.arctan2(S, C)) % 360; p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * R) ** 2)) - (1 + 2 * n))
        ROSE[(b, g)] = dict(n=n, mean=mu, R=R, p=p, nhist=len(H))
        x0, w = COLX[2 * ci + 1]; rax = fig.add_axes([x0 + w * .1, ROWY[ri] + RH * .25, w * .8, RH * .78], projection='polar')
        cnt = np.histogram(np.rad2deg(a) % 360, edges)[0]; frac = cnt / max(n, 1)
        th = np.deg2rad(edges); rr = frac / max(frac.max(), 1e-9) * .78 if frac.max() > 0 else frac
        for j in range(NB):
            t = np.linspace(th[j], th[j + 1], 8)
            rax.fill(np.r_[0, t, 0], np.r_[0, [rr[j]] * 8, 0], facecolor='none', edgecolor=FILL[g], lw=1.2)
        rax.scatter(a, np.full(n, .97), s=5, color=FILL[g], zorder=4, clip_on=False)
        rax.annotate('', xy=(np.deg2rad(mu), R * .78 / max(frac.max() / 1, 1e-9) * 0 + R * .9), xytext=(0, 0),
                     arrowprops=dict(arrowstyle='-|>,head_width=.25,head_length=.45', color='#111111', lw=2.0))
        rax.set_ylim(0, 1); rax.set_yticks([]); rax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        rax.set_xticklabels(['0°', '90°', '180°', '270°'], fontsize=7.5); rax.tick_params(pad=-1)
        rax.grid(color='#e6e6e6', lw=.7); rax.spines['polar'].set_color('#bdbdbd')
        ptxt = 'p < .001' if p < .001 else f'p = {p:.3f}'.replace('0.', '.', 1)
        rax.text(.5, -.2, f'{mu:.0f}°   R = {R:.2f}   {ptxt}', transform=rax.transAxes, ha='center', va='top', fontsize=9.5)
    fig.text(COLX[2 * ci][0] + .19, .975, ['Slow spindles', 'Fast spindles'][ci], ha='center', va='top', fontsize=11.5, fontweight='bold')
fig.savefig(OUT + 'fig2_d.png', dpi=300, facecolor='white'); plt.close(fig)
pd.DataFrame(ROSE).T.to_csv(OUT + 'fig2_rose_values.csv'); P.to_csv(OUT + 'fig2_pairs.csv', index=False)

