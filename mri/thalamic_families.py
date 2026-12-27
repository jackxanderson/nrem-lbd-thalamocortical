"""Sum FreeSurfer 8 thalamic nuclei (segmentThalamicNuclei) into the six anatomical families used in the paper.
Input: the per-nucleus volumes (fs8_<L|R>_<nucleus>) in the master file. Output: fs8anat_<L|R>_<family>."""
import sys, os
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import MASTER, RESULTS

FAMILIES = {'Anterior': ['AV'],
            'Lateral': ['LD', 'LP'],
            'Ventral': ['VA', 'VAmc', 'VLa', 'VLp', 'VPL', 'VM'],
            'Intralaminar': ['CeM', 'CL', 'Pc', 'CM', 'Pf'],
            'Medial': ['Pt', 'MV(Re)', 'MDm', 'MDl'],
            'Posterior': ['LGN', 'MGN', 'L-Sg', 'PuA', 'PuM', 'PuL', 'PuI']}


def families(M):
    out = pd.DataFrame({'ID': M.ID})
    for side in ('L', 'R'):
        for fam, nuclei in FAMILIES.items():
            out[f'fs8anat_{side}_{fam}'] = sum(pd.to_numeric(M[f'fs8_{side}_{n}'], errors='coerce') for n in nuclei)
    return out


if __name__ == '__main__':
    M = pd.read_excel(MASTER, sheet_name='MASTER')
    families(M).to_csv(RESULTS + 'thalamic_family_volumes.csv', index=False)
