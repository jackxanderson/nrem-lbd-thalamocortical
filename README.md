# Thalamocortical correlates of sleep spindle and slow oscillation dysfunction in Lewy body disorders

Analysis code for:

> Anderson J, Konuri A, Churchill L, Ignatavicius A, Cho G, Lam A, Naismith SL, D'Rozario AL, Grunstein RR, Lewis SJG, Matar E.
> **Thalamocortical correlates of sleep spindle and slow oscillation dysfunction in Lewy body disorders.** *Communications Biology* (under review).

The de-identified master data file (`MASTER_nrem_resubmission_v7_deidentified.xlsx`), which holds the participant-level values behind every figure and table, is on Zenodo (https://doi.org/10.5281/zenodo.22121856). Raw EEG and MRI are not shared. By default the code expects the master file in `data/` and the Luna outputs in `data/luna/`; edit `config.py` to point elsewhere.

| Folder | What it does |
|---|---|
| `luna/` | Spindle, slow oscillation, coupling, spectral power and phase slope index detection with [Luna](https://zzz.bwh.harvard.edu/luna/) (`luna_pipeline.sh`), extraction of the results to tables (`extract.py`), and the sampling-rate and flat-channel checks (`edf_checks.py`) |
| `mri/` | Summing the FreeSurfer 8 thalamic nuclei into the six anatomical families |
| `analysis/` | Every table: Tables 1 and 2 and Supplementary Tables S1–S40 |
| `figures/` | Every data panel in Figures 1–4 and Supplementary Figures S1–S3 |

To reproduce the tables and figures once the Luna outputs are in place:

```bash
pip install -r requirements.txt
bash run_all.sh
```

Results are written to `results/`. Figures 1a and 3a show single example participants and are not generated here.
