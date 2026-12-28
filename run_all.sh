#!/usr/bin/env bash
# Tables first (some figures read them), then figures.
set -e
cd "$(dirname "$0")"
python3 zenodo_to_inputs.py
for s in tables_main tables_eeg tables_mri tables_discrimination; do python3 analysis/$s.py; done
for s in fig1_bc fig1_de fig2 fig3b_thalamic_volume fig3c_family_correlations fig3d_families fig3e_fig4b fig4a_cortical_thickness figS1 figS2 figS3; do
  python3 figures/$s.py
done
