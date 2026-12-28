# Thalamocortical correlates of sleep spindle and slow oscillation dysfunction in Lewy body disorders

Analysis code for:

> Anderson J, Konuri A, Churchill L, Ignatavicius A, Cho G, Lam A, Naismith SL, D'Rozario AL, Grunstein RR, Lewis SJG, Matar E.
> **Thalamocortical correlates of sleep spindle and slow oscillation dysfunction in Lewy body disorders.** *Communications Biology* (under review).

The de-identified master data file (`nrem-lbd-thalamocortical-masterfile.xlsx`), with a data dictionary, is on Zenodo (https://doi.org/10.5281/zenodo.22121856). The workbook has the Clinical, Thalamus and Cortical_thickness sheets (one row per participant), then one sheet per Luna output. It holds the data analysed in the paper, after quality control. Raw EEG and MRI are not shared.

Unpack the data into `data/`, where `config.py` expects the inputs:

```bash
python zenodo_to_inputs.py nrem-lbd-thalamocortical-masterfile.xlsx
```

| Folder | What it does |
|---|---|
| `luna/` | Spindle, slow oscillation, coupling, spectral power and phase slope index detection with [Luna](https://zzz.bwh.harvard.edu/luna/) (`luna_pipeline.sh`), extraction of the results to tables (`extract.py`), and the sampling-rate and flat-channel checks (`edf_checks.py`) |
| `mri/` | Summing the FreeSurfer 8 thalamic nuclei into the six anatomical families |
| `analysis/` | Every table: Tables 1 and 2 and Supplementary Tables S1–S40 |
| `figures/` | Every data panel in Figures 1–4 and Supplementary Figures S1–S3 |

Then reproduce the tables and figures:

```bash
pip install -r requirements.txt
bash run_all.sh   # unpacks ../zenodo first
```

Results are written to `results/`. Figures 1a and 3a show single example participants and are not generated here.

Recording years in Supplementary Table S1 are not part of the shared data, so that column reads "not shared" when the code is run from the Zenodo file.
