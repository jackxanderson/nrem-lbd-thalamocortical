"""Where the input data live. Edit these paths, or set the environment variables."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# Participant-level master file (demographics, clinical scores, MRI measures), read by sheet name MASTER
MASTER = os.environ.get('NREM_MASTER', os.path.join(HERE, 'data', 'master.xlsx'))
# Folder of Luna outputs, as written by luna/extract.py, plus recording_info.csv and flat_channels.tsv from luna/edf_checks.py
# (zenodo_to_inputs.py writes all of these from the Zenodo workbook)
LUNA = os.path.join(os.environ.get('NREM_LUNA', os.path.join(HERE, 'data', 'luna')), '')
# Where tables and figures are written
RESULTS = os.path.join(os.environ.get('NREM_RESULTS', os.path.join(HERE, 'results')), '')
os.makedirs(RESULTS, exist_ok=True)
