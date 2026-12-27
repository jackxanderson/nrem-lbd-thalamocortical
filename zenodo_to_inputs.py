"""Unpack the Zenodo master workbook into the input files the analysis code expects.

    python zenodo_to_inputs.py nrem-lbd-thalamocortical-masterfile.xlsx

Writes, matching the defaults in config.py:
  data/master.xlsx        the Clinical, Thalamus and Cortical_thickness sheets joined on ID, as one sheet named MASTER
  data/luna/<sheet>.tsv   one tab-separated file per Luna sheet
  data/luna/recording_info.csv   ID and sampling rate (EEG_platform 1 = 512 Hz Compumedics Grael, 2 = 500 Hz Respironics Alice)
  data/luna/flat_channels.tsv, data/luna/qc_excluded.tsv   empty: the shared Luna sheets already omit the
                          channel-recordings excluded by quality control
"""
import os, sys
import pandas as pd

PARTICIPANT_SHEETS = ('Clinical', 'Thalamus', 'Cortical_thickness')
src = sys.argv[1] if len(sys.argv) > 1 else 'nrem-lbd-thalamocortical-masterfile.xlsx'
os.makedirs('data/luna', exist_ok=True)
X = pd.read_excel(src, sheet_name=None)

M = X['Clinical']
for s in PARTICIPANT_SHEETS[1:]:
    M = M.merge(X[s].drop(columns='Group'), on='ID', how='left')
with pd.ExcelWriter('data/master.xlsx') as w:
    M.to_excel(w, sheet_name='MASTER', index=False)

pd.DataFrame({'ID': M.ID, 'srate': M.EEG_platform.map({1: 512, 2: 500})}).to_csv('data/luna/recording_info.csv', index=False)
pd.DataFrame(columns=['ID', 'CH', 'frac_epochs_sd_lt1uV']).to_csv('data/luna/flat_channels.tsv', sep='\t', index=False)
pd.DataFrame(columns=['ID', 'CH']).to_csv('data/luna/qc_excluded.tsv', sep='\t', index=False)
for name, df in X.items():
    if name not in PARTICIPANT_SHEETS:
        df.to_csv(f'data/luna/{name}.tsv', sep='\t', index=False)
print(f'{len(M)} participants and {len(X) - len(PARTICIPANT_SHEETS)} Luna tables written to data/')
