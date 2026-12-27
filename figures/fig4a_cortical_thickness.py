"""Figure 4a: cortical thinning in DLB relative to PD, rendered with yabplot.

The first call downloads the brain meshes from OSF,
so it needs internet the first time; after that they are cached in
~/.cache/yabplot and it runs offline.

    pip install "yabplot>=0.6" matplotlib

Values are the DLB minus PD difference in cortical thickness (mm) for each
Desikan-Killiany parcel, from models adjusted for age and sex, with
Benjamini-Hochberg correction across the rows of Supplementary Table S32
(n = 32, the structural imaging sample: 14 PD, 18 DLB; controls excluded, their acquisition protocol differs).
They are read from Table_S32.csv, written by analysis/tables_mri.py.

Set THRESHOLD = True to colour only the 18 parcels surviving correction and
leave the rest white, which is the convention used in the other figures in
this paper. Set it to False to show every parcel.

Panels run left hemisphere across the top row (lateral, medial, superior)
and right hemisphere across the bottom (lateral, medial, posterior). yabplot
does not label them, so the titles are added afterwards here.
"""
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import yabplot as yab

THRESHOLD = True          # colour only FDR survivors
ALPHA = 0.05

import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pandas as pd
from config import RESULTS
# region: (difference in mm, FDR-corrected p), from Supplementary Table S32 (run analysis/tables_mri.py first)
_t = pd.read_csv(RESULTS + 'Table_S32.csv', dtype=str)
_f = lambda s: float(s.replace('−', '-').replace('<', ''))
PARCELS = {r.row.replace(' ', '_'): (_f(r['Difference (mm)']), _f(r.pFDR)) for _, r in _t.iterrows() if r.row[:2] in ('L ', 'R ')}
OUTFILE = RESULTS + 'fig4a_cortical_thickness.png'

# ---------------------------------------------------------------- values
data = {k: v[0] for k, v in PARCELS.items()
        if (v[1] < ALPHA or not THRESHOLD)}
lim = 0.35                                       # fixed symmetric colour limit (mm), as in the published panel
print(f'{len(data)} parcels plotted, colour limit +/-{lim:.2f} mm')

# ---------------------------------------------------------------- figure
# A diverging map is used because the quantity is signed. Everything here is
# negative, so only the blue half is populated; keeping the scale symmetric
# and centred on zero makes that visible rather than hiding it.
ax = yab.plot_cortical(
    data=data,
    atlas='aparc',
    vminmax=[-lim, lim],
    cmap='RdBu_r',
    nan_color='white',                  # parcels with no value stay white
    bmesh='midthickness',
    # row-major: top row is the left hemisphere, bottom row the right
    views=['left_lateral', 'left_medial', 'superior',
           'right_lateral', 'right_medial', 'posterior'],
    layout=(2, 3),
    figsize=(20, 12),
    zoom=1.1,
    style='default',
    proc_vertices='sharp',
    # thin grey outline around parcels that carry a value; borders between
    # two blank parcels are suppressed, which otherwise covers the white
    # cortex in a web of lines
    contours={'color': '#777777', 'line_width': 0.4,
              'include_nan': False},
    display_type='matplotlib',
)

# yabplot returns an axes (or array of them); get the figure it belongs to
fig = (ax if isinstance(ax, matplotlib.figure.Figure)
       else (np.ravel(ax)[0] if isinstance(ax, (list, tuple, np.ndarray))
             else ax).get_figure())

# Back to yabplot's own colourbar on the right: enlarge and label it in place.
# Do NOT remove or hide it, and do NOT call subplots_adjust or tight_layout on
# this figure — the view panels are not ordinary subplots and they vanish.
cax = min(fig.axes, key=lambda a: a.get_position().width)
pos = cax.get_position()
cax.set_position([pos.x0, 0.30, max(pos.width, 0.016), 0.40])
cax.tick_params(labelsize=26)
cax.set_ylabel('Thickness in DLB relative to PD (mm)', fontsize=30,
               rotation=90, labelpad=18)
panels = [a for a in fig.axes if a is not cax]

# yabplot leaves the view panels unlabelled; name them, because the near-empty
# right medial panel is a result rather than a failed render
LABELS = ['Left lateral', 'Left medial', 'Superior',
          'Right lateral', 'Right medial', 'Posterior']
for a, lab in zip(panels, LABELS):
    a.set_title(lab, fontsize=26, color='#141414', pad=10)

fig.savefig(OUTFILE, dpi=300, bbox_inches='tight', facecolor='white')
print('saved', OUTFILE)

# ------------------------------------------------- separate horizontal bar
# Saved as its own file on a transparent background, so it can be placed by
# hand in Illustrator/PowerPoint under the brains. Crop the vertical bar off
# the main figure there, or set CBAR_ONLY below.
barfig = plt.figure(figsize=(6.0, 1.1), dpi=300)
bax = barfig.add_axes([0.06, 0.52, 0.88, 0.22])
sm = plt.cm.ScalarMappable(norm=mcolors.Normalize(vmin=-lim, vmax=lim),
                           cmap='RdBu_r')
sm.set_array([])
cb = barfig.colorbar(sm, cax=bax, orientation='horizontal')
cb.set_label('Thickness in DLB relative to PD (mm)', fontsize=13, labelpad=10)
cb.ax.tick_params(labelsize=11)
cb.outline.set_edgecolor('#cccccc')
barfig.savefig(RESULTS + 'fig4a_colourbar.png', dpi=300,
               bbox_inches='tight', transparent=True)
print('saved thick_surface_colourbar_horizontal.png')
