"""Pull the Luna databases written by luna_pipeline.sh into the tab-separated tables the analysis reads.
    python extract.py DB_DIR OUT_DIR"""
import glob, io, os, subprocess, sys
import pandas as pd

DB, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SP = ['+SPINDLES', '-r', 'CH', '-r', 'F', '-r', 'STG']; SO = ['+SPINDLES', '-r', 'CH', '-r', 'STG']
TABLES = {  # output table: (pass, destrat strata)
    'passA_NREM_spindles': ('passA_NREM', SP), 'passA_NREM_so': ('passA_NREM', SO),
    'passA_N2_spindles': ('passA_N2', SP), 'passA_N2_so': ('passA_N2', SO),
    'passA_N3_spindles': ('passA_N3', SP), 'passA_N3_so': ('passA_N3', SO),
    'passB_NREM_spindles': ('passB_NREM', SP), 'passB_NREM_so': ('passB_NREM', SO),
    'passB_N2_spindles': ('passB_N2', SP), 'passB_N2_so': ('passB_N2', SO),
    'spectral_bands': ('spectral', ['+PSD', '-r', 'CH', '-r', 'B']), 'spectral_spectrum': ('spectral', ['+PSD', '-r', 'CH', '-r', 'F']),
    'psi_band': ('spectral', ['+PSI', '-r', 'F', '-r', 'CH']), 'psi_bands': ('psiband', ['+PSI', '-r', 'F', '-r', 'CH']),
    'fc1216_NREM_spindles': ('fc1216_NREM', SP), 'fc1216_N2_spindles': ('fc1216_N2', SP),
    'cplN_spindles': ('cplN', SP), 'cplN_so': ('cplN', SO),
    'cplN_events': ('cplN', ['+SPINDLES', '-r', 'CH', '-r', 'F', '-r', 'SPINDLE', '-r', 'STG']),
}


def destrat(db, strata):
    t = subprocess.run(['destrat', db, *strata], capture_output=True, text=True).stdout
    return pd.read_csv(io.StringIO(t), sep='\t') if t.strip() else pd.DataFrame()


for name, (p, strata) in TABLES.items():
    parts = [destrat(db, strata) for db in sorted(glob.glob(f'{DB}/{p}__*.db'))]
    d = pd.concat([x for x in parts if len(x)], ignore_index=True)
    if name == 'cplN_events':   # one row per spindle: frequency, amplitude and SO phase at the spindle peak
        d = d[['ID', 'CH', 'F', 'STG', 'AMP', 'FRQ', 'SO_NEAREST', 'SO_NEAREST_NUM', 'SO_PHASE_ANCHOR', 'START']]; name = 'cplN_events_slim'
    d.to_csv(f'{OUT}/{name}.tsv', sep='\t', index=False); print(name, len(d))
