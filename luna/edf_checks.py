"""Per-recording checks read straight from the EDF files (no Luna needed).
    python edf_checks.py SAMPLE_LIST [SAMPLE_LIST ...] OUT_DIR
Writes recording_info.csv (sampling rate = recording platform, recording year) and flat_channels.tsv
(per channel, the fraction of sampled 30-s epochs with a standard deviation below 1 uV; channels with more than
half their epochs flat are excluded from every EEG measure)."""
import csv, sys
import numpy as np

*LISTS, OUT = sys.argv[1:]
CH = ['F3', 'FZ', 'F4', 'C3', 'CZ', 'C4', 'PZ', 'O1', 'O2', 'M1', 'M2']
rows = [l.rstrip('\n').split('\t')[:2] for f in LISTS for l in open(f) if l.strip()]
info = csv.writer(open(f'{OUT}/recording_info.csv', 'w', newline='')); info.writerow(['ID', 'srate', 'rec_year'])
flat = csv.writer(open(f'{OUT}/flat_channels.tsv', 'w', newline=''), delimiter='\t')
flat.writerow(['ID', 'CH', 'unit', 'median_epoch_sd_uV', 'frac_epochs_sd_lt1uV'])
for pid, path in rows:
    with open(path, 'rb') as f: h = f.read(256)
    yy = int(h[174:176].decode('latin1')); year = 1900 + yy if yy >= 85 else 2000 + yy      # header start date dd.mm.yy
    try:
        with open(path, 'rb') as f: f.seek(256); ns = int(h[252:256]); s = f.read(ns * 256)
        g = lambda o, wd: [s[o + i * wd:o + (i + 1) * wd].decode('latin1').strip() for i in range(ns)]
        lab = [x.upper() for x in g(0, 16)]; dim = g(ns * 96, 8)
        pmin, pmax, dmin, dmax = (list(map(float, g(ns * k, 8))) for k in (104, 112, 120, 128))
        nsm = list(map(int, g(ns * 216, 8))); nrec = int(h[236:244]); dur = float(h[244:252])
        eeg = [i for i, c in enumerate(lab) if c in CH[:9]]
    except Exception:
        eeg = []
    if not eeg:                       # no readable EEG derivations (e.g. a trend-only export)
        info.writerow([pid, '', year]); continue
    info.writerow([pid, round(nsm[eeg[0]] / dur), year])
    d = np.memmap(path, dtype='<i2', mode='r', offset=256 + ns * 256, shape=(nrec, sum(nsm))); off = np.cumsum([0] + nsm)
    per = max(1, int(round(30 / dur))); starts = np.arange(0, nrec - per, per)[::8]   # every 8th 30-s epoch
    for c in CH:
        if c not in lab: continue
        i = lab.index(c); sc = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) * (1000 if dim[i] == 'mV' else 1)
        sds = np.array([d[s0:s0 + per, off[i]:off[i + 1]].astype(float).std() * sc for s0 in starts])
        flat.writerow([pid, c, dim[i], round(float(np.median(sds)), 3), round(float((sds < 1).mean()), 3)])
