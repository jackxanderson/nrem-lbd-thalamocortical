"""Scalp map drawing (radial basis interpolation over the nine derivations)."""
import numpy as np
from matplotlib.patches import Circle, Polygon
from scipy.interpolate import Rbf
import matplotlib.pyplot as plt
CMAP = plt.get_cmap('RdBu_r')
POS = {'F3': (-0.410, 0.506), 'FZ': (0.000, 0.501), 'F4': (0.410, 0.506),
       'C3': (-0.501, 0.000), 'CZ': (0.000, 0.000), 'C4': (0.501, 0.000),
       'PZ': (0.000, -0.501), 'O1': (-0.309, -0.951), 'O2': (0.309, -0.951)}
POS = {k: (x * .88, y * .88) for k, (x, y) in POS.items()}
def head(ax, lw=1.2):
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec='#1f1f1f', lw=lw, zorder=6))
    ax.add_patch(Polygon([[-.10, .994], [0, 1.11], [.10, .994]], closed=False, fill=False, ec='#1f1f1f', lw=lw, zorder=6))
    for s in (-1, 1):
        ax.add_patch(Polygon([[s * .99, .13], [s * 1.09, .06], [s * 1.09, -.06], [s * .99, -.13]], closed=False, fill=False, ec='#1f1f1f', lw=lw, zorder=6))
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.16, 1.2); ax.set_aspect('equal'); ax.axis('off')
def topo(ax, vals, norm, levels, sig=(), cmap=None, dot=7, ring=86, lw=1.2, contour=True, negdash=False):
    ch = [c for c in POS if c in vals and not np.isnan(vals[c])]
    x = np.array([POS[c][0] for c in ch]); y = np.array([POS[c][1] for c in ch]); v = np.array([vals[c] for c in ch])
    gx, gy = np.meshgrid(np.linspace(-1, 1, 260), np.linspace(-1.05, 1.05, 260))
    gz = Rbf(x, y, v, function='linear', smooth=.02)(gx, gy)
    gz = np.ma.masked_where(gx ** 2 + gy ** 2 > .995, gz)
    im = ax.pcolormesh(gx, gy, gz, cmap=cmap or CMAP, norm=norm, shading='gouraud', zorder=1, rasterized=True)
    if contour and levels is not None:
        ax.contour(gx, gy, gz, levels=levels, colors='#1f1f1f', linewidths=.6, linestyles=None if negdash else 'solid', zorder=2)
    ax.scatter(x, y, s=dot, c='#1f1f1f', zorder=5)
    s = [c for c in ch if c in sig]
    if s: ax.scatter([POS[c][0] for c in s], [POS[c][1] for c in s], s=ring, facecolors='white', edgecolors='#000000', linewidths=2.1, zorder=7)
    head(ax, lw); return im
