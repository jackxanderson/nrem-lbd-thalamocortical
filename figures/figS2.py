"""Supplementary Fig S2: NREM relative spectrum (F3, C3, O1) and group ratios; shading from S25."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vstyle import *
import common as E, re
from scipy import stats
OUT = E.RESULTS
ids = E.ids
sp = E.spec.copy(); sp['ID'] = sp.ID.astype(str); sp = sp[sp.ID.isin(ids.index)]
k = pd.MultiIndex.from_arrays([sp.ID, sp.CH]); sp = sp[~k.isin(list(E.EXCLUDE))]
sp['rel'] = 100 * sp.PSD / sp.groupby(['ID', 'CH']).PSD.transform('sum')
BANDS = [('slow', .5, 1), ('delta', 1, 4), ('theta', 4, 8), ('alpha', 8, 12), ('sigma', 12, 16), ('beta', 16, 30)]
MARK = {}
for nm, lo, hi in BANDS:
    t = E.deriv_table([(nm, E.qcmask(E.SPEC[f'rel_{nm}']))])
    for (l, ch), cells in t.items():
        last = cells[-1]; q = last.lstrip('<'); qv = float(re.match(r'[0-9.]+', q).group())
        MARK[(nm, ch)] = (qv < .05, re.sub(r'[<0-9.]', '', last))
CHS = ['F3', 'C3', 'O1']; COLS = {'HC': '#4a7fb5', 'PD': '#c2912f', 'DLB': '#b05c78'}
CMP = [('PD', 'HC', 'ᵃ', 'PD vs HC', 'Ratio (PD / HC)', 'PD'), ('DLB', 'HC', 'ᵇ', 'DLB vs HC', 'Ratio (DLB / HC)', 'DLB'), ('DLB', 'PD', 'ᶜ', 'DLB vs PD', 'Ratio (DLB / PD)', 'DLB')]
fig = plt.figure(figsize=(7.2, 7.0), dpi=300)
L, Wd, G = .145, .262, .025
for ci, ch in enumerate(CHS):
    d = sp[sp.CH == ch].copy(); d['G'] = ids.Group.reindex(d.ID).values
    W = d.pivot_table(index='ID', columns='F', values='rel'); g = ids.Group.reindex(W.index)
    f = W.columns.values; lg = np.log(W.clip(lower=1e-6))
    ax = fig.add_axes([L + ci * (Wd + G), .655, Wd, .30])
    for nm, lo, hi in BANDS[1:]:
        if MARK[(nm, ch)][0]: ax.axvspan(lo if nm != 'delta' else .5 if MARK[('slow', ch)][0] else 1, hi, color='#ebebeb', zorder=0)
    for grp in GRPS:
        x = lg[g == grp]; m = x.mean(); se = x.std() / np.sqrt(len(x)); tq = stats.t.ppf(.975, len(x) - 1)
        ax.fill_between(f, np.exp(m - tq * se), np.exp(m + tq * se), color=COLS[grp], alpha=.22, lw=0, zorder=1)
        ax.plot(f, np.exp(m), color=COLS[grp], lw=1.3, zorder=2, label=GLAB[grp] if grp != 'HC' else 'HC')
    ax.set_yscale('log'); ax.set_ylim(.007, 60); ax.set_xlim(.5, 30); ax.minorticks_off()
    for xv in (4, 8, 12, 16): ax.axvline(xv, color='#999999', lw=.5, ls=':', zorder=1)
    for t_, xc in [('δ', 2.5), ('θ', 6), ('α', 10), ('σ', 14), ('β', 23)]: ax.text(xc, 33, t_, ha='center', fontsize=10, style='italic', color='#555555')
    ax.set_xticks([1, 4, 8, 12, 16, 20, 25, 30]); ax.set_xticklabels([])
    ax.set_yticks([.01, .1, 1, 10]); ax.set_yticklabels(['0.01', '0.1', '1', '10'] if ci == 0 else [])
    ax.tick_params(labelsize=7.5); ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(ch, fontsize=12, fontweight='bold', pad=6)
    if ci == 0: ax.set_ylabel('Relative power (%)', fontsize=9); ax.legend(frameon=False, fontsize=8.5, loc='lower left', handlelength=1.8)
    for ri, (a, b, mk, rl, yl, cc) in enumerate(CMP):
        ax = fig.add_axes([L + ci * (Wd + G), .43 - ri * .17, Wd, .145])
        for nm, lo, hi in BANDS[1:]:
            if MARK[(nm, ch)][0] and mk in MARK[(nm, ch)][1]: ax.axvspan(lo if nm != 'delta' else 1, hi, color='#ebebeb', zorder=0)
        xa, xb = lg[g == a], lg[g == b]; diff = xa.mean() - xb.mean()
        se = np.sqrt(xa.var() / len(xa) + xb.var() / len(xb))
        ax.fill_between(f, np.exp(diff - 1.96 * se), np.exp(diff + 1.96 * se), color=COLS[cc], alpha=.22, lw=0, zorder=1)
        ax.plot(f, np.exp(diff), color=COLS[cc], lw=1.3, zorder=2); ax.axhline(1, color='#111111', lw=.7, ls='--', zorder=1)
        for xv in (4, 8, 12, 16): ax.axvline(xv, color='#999999', lw=.5, ls=':', zorder=1)
        ax.set_yscale('log'); ax.set_ylim(.25, 8); ax.set_xlim(.5, 30)
        ax.set_yticks([.25, .5, 1, 2, 4, 8]); ax.set_yticklabels(['0.25', '0.5', '1', '2', '4', '8'] if ci == 0 else [])
        ax.minorticks_off(); ax.set_xticks([1, 4, 8, 12, 16, 20, 25, 30])
        ax.set_xticklabels(['1', '4', '8', '12', '16', '20', '25', '30'] if ri == 2 else [])
        ax.tick_params(labelsize=7.5); ax.spines[['top', 'right']].set_visible(False)
        if ri == 2: ax.set_xlabel('Frequency (Hz)', fontsize=9)
        if ci == 0:
            ax.set_ylabel(yl, fontsize=8.5)
            fig.text(.03, .43 - ri * .17 + .0725, rl, rotation=90, ha='center', va='center', fontsize=10, fontweight='bold')
fig.savefig(OUT + 'figS2_relative_spectrum.png', dpi=300, facecolor='white')
print({k: v for k, v in MARK.items() if k[1] in CHS and v[0]})
