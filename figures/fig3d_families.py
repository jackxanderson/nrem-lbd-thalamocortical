"""Figure 3d: thalamic family volume and fast spindle density, frontal (F3 + F4, top) and central (C3 + C4, bottom).
Fill = standardised beta (RdBu_r, +/-0.9) for families reaching uncorrected p < 0.05. As in Figure 3b, a heavy outline
with an asterisk marks families surviving FDR across the 12 family-by-hemisphere tests (pooled LBD) or across the
12 tests within each diagnosis (DLB only, PD only). One nominal association is left unfilled and is reported in the
legend instead: right intralaminar, central, DLB only (see NOT_FILLED)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis'))
import io, contextlib, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from shapely.geometry import Polygon, box
from shapely import affinity
import pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import common as E
Mi = E.M.set_index('ID'); P = Mi[Mi.Group.isin(['PD', 'DLB']) & Mi.index.isin(E.ids.index)].copy(); P['age'] = E.num(P.Age_at_study_date); P['sex'] = E.num(P.Sex)
FAMS = ['Anterior', 'Lateral', 'Ventral', 'Intralaminar', 'Medial', 'Posterior']


def fam_stats(dens, region='central'):
    """Family volume (eTIV-residualised) vs regional spindle density: pooled and within each diagnosis, FDR across the 12 tests."""
    y = dens.reindex(P.index)[E.REGION[region]].mean(axis=1); rows = []
    for s in ('L', 'R'):
        for f in FAMS:
            d = pd.DataFrame({'Yr': y, 'Vr': E.num(P[f'fs8anat_{s}_{f}']), 'e': E.num(P.fs8_eTIV), 'age': P.age, 'sex': P.sex, 'G': P.Group}).dropna()
            d['X'] = E.z(smf.ols('Vr ~ e', d).fit().resid); d['Y'] = E.z(d.Yr)
            m = smf.ols('Y ~ X + age + sex', d).fit(); r = dict(side=s, fam=f, b=m.params.X, p=m.pvalues.X)
            for g in ('PD', 'DLB'):
                mg = smf.ols('Y ~ X + age + sex', d[d.G == g]).fit(); r[f'b_{g}'] = mg.params.X; r[f'p_{g}'] = mg.pvalues.X
            rows.append(r)
    D = pd.DataFrame(rows)
    for c in ('p', 'p_PD', 'p_DLB'): D['q' + c[1:]] = multipletests(D[c], method='fdr_bh')[1]
    return D
plt.rcParams.update({'font.family': 'Liberation Sans'})
CMAP = plt.get_cmap('RdBu_r'); NORM = TwoSlopeNorm(vmin=-.9, vcenter=0, vmax=.9)
INK, GREY, LINE = '#111111', '#4a4a4a', '#6a6a6a'
W, H = 2528, 2046
KX = 90   # shift the family key right, away from 'Within diagnosis'
PX = 72 / 300                       # points per pixel at 300 dpi

def stadium(n=200):
    t = np.linspace(0, np.pi, n)
    r = .5; top = np.c_[.5 + r * np.cos(t), r * np.sin(t) * (1 / 1.78) * 1.0 * 1.0]
    # capsule in unit box: x 0..1, y 0..1 (y down); end caps are half-ellipses of height 0.281 (= W/2 / H)
    hc = .5 / 1.78
    up = np.c_[.5 + .5 * np.cos(t), hc - hc * np.sin(t)]
    dn = np.c_[.5 - .5 * np.cos(t), 1 - hc + hc * np.sin(t)]
    return Polygon(np.r_[up, dn])
def superellipse(nexp=2.6, n=400):
    t = np.linspace(0, 2 * np.pi, n)
    x = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / nexp); y = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / nexp)
    return Polygon(np.c_[.5 + .5 * x, .5 + .5 * y])
CAP = superellipse()
def half(p1, p2, ref):
    """Half-plane on the side of the line through p1, p2 that contains point ref."""
    p1, p2 = np.array(p1), np.array(p2); d = (p2 - p1) / np.linalg.norm(p2 - p1); n = np.array([-d[1], d[0]])
    if np.dot(np.array(ref) - p1, n) < 0: n = -n
    a, b = p1 - 5 * d, p2 + 5 * d; s = 5 * n
    return Polygon([a, b, b + s, a + s])
L1 = ((.387, .007), (.329, .683)); L2 = ((.652, .013), (.597, .659))
AM = ((.635, .268), (.981, .277)); BOT = ((.019, .710), (.997, .625))
def regions():
    above = half(*BOT, (.5, 0)); below = half(*BOT, (.5, 1))
    left1 = half(*L1, (0, .4)); right1 = half(*L1, (1, .4)); left2 = half(*L2, (0, .4)); right2 = half(*L2, (1, .4))
    amu = half(*AM, (.8, 0)); aml = half(*AM, (.8, .5))
    R = {'Ventral': CAP & above & left1, 'Lateral': CAP & above & right1 & left2,
         'Anterior': CAP & right2 & amu & above, 'Medial': CAP & right2 & aml & above, 'Posterior': CAP & below}
    # orientation test: which half-plane is 'left' depends on line direction; fix by centroids
    return R
REG = regions()
# sanity: Ventral should sit at small x, Anterior near the top
assert REG['Ventral'].centroid.x < .35 and REG['Anterior'].centroid.y < .3 and REG['Posterior'].centroid.y > .75, {k: v.centroid for k, v in REG.items()}
SEG = [L1, L2, AM, BOT]

def place(geom, x0, y0, w, h, mirror):
    g = affinity.scale(geom, xfact=-1 if mirror else 1, yfact=1, origin=(.5, .5))
    g = affinity.scale(g, xfact=w, yfact=h, origin=(0, 0))
    return affinity.translate(g, x0, y0)

def star(ax, x, y, big):
    fs = 24 if big else 13                      # the glyph sits high in its box, so drop it to centre it
    ax.text(x, y + fs * .22 / PX, '*', fontsize=fs, fontweight='bold', color=INK, ha='center', va='center', zorder=10)

def draw_capsule(ax, x0, y0, w, h, mirror, est, big):
    """est: {family: (beta, survives FDR) or None}; None = uncorrected p >= 0.05 (unfilled)."""
    lw_out, lw_sig, lw_in = (4.2, 6.2, 2.0) if big else (3.4, 4.6, 1.8)
    for fam, g in REG.items():
        if est.get(fam) is not None:
            b = est[fam][0]
            pg = place(g, x0, y0, w, h, mirror); xs, ys = pg.exterior.xy
            ax.fill(xs, ys, color=CMAP(NORM(b)), lw=0, zorder=2)
    for seg in SEG:
        ln = place(Polygon([seg[0], seg[1], seg[1]]).exterior, x0, y0, w, h, mirror)
        # extend the segment to the capsule edge, then clip
        p1, p2 = np.array(seg[0]), np.array(seg[1]); d = p2 - p1
        from shapely.geometry import LineString
        full = LineString([p1 - 2 * d, p2 + 2 * d]) & CAP
        # each divider only spans its own regions
        if seg is AM: full = LineString([p1, p2 + (p2 - p1) * .2]) & CAP & half(*L2, (1, .4)).buffer(1e-3)
        if seg in (L1, L2): full = LineString([p1 - d * .2, p2]) & CAP & half(*BOT, (.5, 0)).buffer(1e-3)
        pl = place(full, x0, y0, w, h, mirror)
        for part in getattr(pl, 'geoms', [pl]):
            xs, ys = part.xy; ax.plot(xs, ys, color=LINE, lw=lw_in * PX * 1.0, zorder=3, solid_capstyle='butt')
    for fam, g in REG.items():
        if est.get(fam) is not None and est[fam][1]:
            pg = place(g, x0, y0, w, h, mirror); xs, ys = pg.exterior.xy
            ax.plot(xs, ys, color=INK, lw=lw_sig * PX, zorder=5, solid_joinstyle='round')
            star(ax, pg.centroid.x, pg.centroid.y, big)
    pc = place(CAP, x0, y0, w, h, mirror); xs, ys = pc.exterior.xy
    ax.plot(xs, ys, color=INK, lw=lw_out * PX, zorder=6)
    # intralaminar disc
    cx = x0 + w / 2; cy = y0 + h * 1.192; r = w * .12
    ax.plot([cx, cx], [y0 + h * 1.015, y0 + h * 1.123], color=LINE, lw=lw_in * PX, zorder=3)
    b, fdr = est.get('Intralaminar') or (None, False)
    circ = plt.Circle((cx, cy), r, fc=CMAP(NORM(b)) if b is not None else 'white',
                      ec=INK if fdr else LINE, lw=(lw_sig if fdr else lw_in) * PX, zorder=6)
    ax.add_patch(circ)
    if fdr: star(ax, cx, cy, big)
    return cx, cy

NOT_FILLED = {('central', 'DLB', 'R', 'Intralaminar')}      # nominal (p < 0.05, does not survive FDR); stated in the figure legend

def surv(D, side, suffix='', region=None):
    s = D[D.side == side]
    return {r['fam']: ((r['b' + suffix], r['q' + suffix] < .05) if r['p' + suffix] < .05 and (region, suffix[1:], side, r['fam']) not in NOT_FILLED else None) for _, r in s.iterrows()}

def make(dens, out, label_rows=('Fast spindles\nfrontal (F3 + F4)', 'Fast spindles\ncentral (C3 + C4)')):
    fig = plt.figure(figsize=(W / 300, H / 300), dpi=300); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    T = dict(ha='center', va='center', color=INK)
    ax.text(616, 73, 'LBD', fontsize=15.5, fontweight='bold', **T)
    ax.text(1312, 73, 'Within diagnosis', fontsize=15.5, fontweight='bold', **T)
    ax.text(1800 + KX, 73, 'Families', fontsize=15.5, fontweight='bold', **T)
    ax.text(407, 169, 'Left', fontsize=13, color='#555555', ha='center', va='center')
    ax.text(826, 169, 'Right', fontsize=13, color='#555555', ha='center', va='center')
    rows = [('top', 222, 216, 696, 628), ('bottom', 1189, 1182, 1664, 1599)]
    for (band, yb, yd, yp, ylab), lab in zip(rows, label_rows):
        D = dens[band]
        draw_capsule(ax, 224, yb, 366, 651, False, surv(D, 'L'), True)
        draw_capsule(ax, 643, yb, 366, 651, True, surv(D, 'R'), True)
        for g, yy in (('DLB', yd), ('PD', yp)):
            ax.text(1312, yy - 51, f'{g} only', fontsize=13, fontweight='bold', **T)
            draw_capsule(ax, 1135, yy, 157, 279, False, surv(D, 'L', '_' + g, {'top': 'frontal', 'bottom': 'central'}[band]), False)
            draw_capsule(ax, 1335, yy, 157, 279, True, surv(D, 'R', '_' + g, {'top': 'frontal', 'bottom': 'central'}[band]), False)
        ax.text(80, ylab, lab, rotation=90, fontsize=15, fontweight='bold', linespacing=1.15, **T)
    # key
    cx, cy = draw_capsule(ax, 1617 + KX, 222, 366, 651, False, {}, True)
    for t, (x, y) in {'V': (1687, 460), 'L': (1796, 437), 'A': (1902, 325), 'M': (1909, 516), 'P': (1809, 743)}.items():
        ax.text(x + KX, y, t, fontsize=19, fontweight='bold', **T)
    ax.text(cx, cy, 'I', fontsize=12.5, fontweight='bold', zorder=10, **T)
    for i, (k, v) in enumerate([('V', 'Ventral'), ('L', 'Lateral'), ('A', 'Anterior'), ('M', 'Medial'), ('P', 'Posterior'), ('I', 'Intralaminar')]):
        ax.text(2027 + KX, 334 + i * 96.8, f'{k}  {v}', fontsize=13.5, color='#444444', ha='left', va='center')
    cax = fig.add_axes([1646 / W, 1 - 1949 / H, 50 / W, (1949 - 1245) / H])
    cb = plt.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, ticks=[-.5, 0, .5])
    cb.ax.set_yticklabels(['−0.5', '0.0', '0.5']); cb.ax.tick_params(labelsize=11.5, colors='#333333', length=4)
    cb.outline.set_edgecolor('#cccccc')
    cb.set_label('β, volume with spindle density', fontsize=12.5, color='#444444', labelpad=10)
    fig.savefig(out, dpi=300, facecolor='white'); plt.close(fig)

if __name__ == '__main__':
    NR = E.ST['NREM']
    dens = {'top': fam_stats(NR['fast_DENS'], 'frontal'), 'bottom': fam_stats(NR['fast_DENS'], 'central')}
    make(dens, E.RESULTS + 'fig3d_family_volume_spindle_density.png')
