"""Supplementary Table S40: discrimination of diagnostic groups by NREM sleep measures over and above age and sex.
Leave-one-out logistic regression (predictors standardised within each training fold); AUC with 2,000 bootstrap CIs."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *


def loo_pred(X, y):
    p = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i; mu, sd = X[tr].mean(0), X[tr].std(0)
        m = LogisticRegression(max_iter=5000).fit((X[tr] - mu) / sd, y[tr]); p[i] = m.predict_proba((X[i:i + 1] - mu) / sd)[0, 1]
    return p


SRC = {'Slow spindle density': NR['slow_DENS'], 'Fast spindle density': NR['fast_DENS'], 'Slow oscillation density': NR['SO_RATE'],
       'Fast spindle coupling strength (MRL z)': NR['fast_COUPL_MAG_Z']}
T = {}
for o, fr in SRC.items():
    for r in ('frontal', 'central'):
        sec = f'{o}, {r} ({"+".join(REGION[r])})'; v = region(fr, REGION[r])
        for lab, a, b in [('PD vs controls', 'HC', 'PD'), ('DLB vs controls', 'HC', 'DLB'), ('DLB vs PD', 'PD', 'DLB')]:
            d = pd.DataFrame({'age': ids.age, 'sex': ids.sex, 'v': v, 'G': ids.Group}).dropna(); d = d[d.G.isin([a, b])]
            y = (d.G == b).astype(int).values
            p0 = loo_pred(d[['age', 'sex']].values.astype(float), y); p1 = loo_pred(d[['age', 'sex', 'v']].values.astype(float), y)
            a0, a1 = roc_auc_score(y, p0), roc_auc_score(y, p1)
            rng = np.random.default_rng(2026); bs1, bsd = [], []
            while len(bs1) < 2000:
                i = rng.integers(0, len(y), len(y))
                if y[i].min() == y[i].max(): continue
                u1 = roc_auc_score(y[i], p1[i]); bs1.append(u1); bsd.append(u1 - roc_auc_score(y[i], p0[i]))
            l1, h1 = np.percentile(bs1, [2.5, 97.5]); ld, hd = np.percentile(bsd, [2.5, 97.5])
            T[(sec, lab)] = [f'{a0:.2f}', f'{a1:.2f} ({l1:.2f}–{h1:.2f})', f'{sgn(a1 - a0)} ({sgn(ld)}, {sgn(hd)})']

if __name__ == '__main__':
    save('Table_S40', T, ['AUC, age and sex', 'AUC, plus sleep measure (95% CI)', 'Difference (95% CI)'])
