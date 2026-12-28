"""Unpack the Zenodo workbook into the input files the analysis code reads.

    python zenodo_to_inputs.py [masterfile.xlsx]

The default is the file in ../zenodo. The workbook has three participant sheets (Clinical, Thalamus,
Cortical_thickness), then one sheet per Luna table. Writes config.MASTER and, in config.LUNA, one .tsv
per Luna table and recording_info.csv.
"""
import os, sys
import pandas as pd
from config import MASTER, LUNA, HERE

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'zenodo', 'nrem-lbd-thalamocortical-masterfile.xlsx')
os.makedirs(LUNA, exist_ok=True); os.makedirs(os.path.dirname(MASTER), exist_ok=True)
X = pd.read_excel(src, sheet_name=None, engine='calamine')      # calamine: the spindle sheet has about 800,000 rows

M = X.pop('Clinical')
for s in ('Thalamus', 'Cortical_thickness'):
    M = M.merge(X.pop(s).drop(columns='Group'), on='ID', how='left')
with pd.ExcelWriter(MASTER) as w:
    M.to_excel(w, sheet_name='MASTER', index=False)

# recording platform: 1 = 512 Hz Compumedics Grael, 2 = 500 Hz Respironics Alice
pd.DataFrame({'ID': M.ID, 'srate': M.EEG_platform.map({1: 512, 2: 500})}).to_csv(LUNA + 'recording_info.csv', index=False)
for name, table in X.items():
    table.to_csv(LUNA + f'{name}.tsv', sep='\t', index=False)
print(f'{len(M)} participants {M.Group.value_counts().to_dict()}, {len(X)} Luna tables')
