import numpy as np
import tracefold_v2  # registers dfg_wl_canon2, dfg_wl_canon2c, tok3n_canon2
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
from llm_score import build

DETS = ['dfg_wl', 'dfg_wl_canon', 'dfg_wl_canon2', 'tok3', 'tok3_norm', 'tok3n_canon', 'tok3n_canon2']

def best_tau(y, s):
    best_f1, best_t = -1.0, 0.5
    for t in np.linspace(0.01, 0.99, 99):
        _, _, f1, _ = precision_recall_fscore_support(y, (s >= t).astype(int), average='binary', zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return round(float(best_t), 2)

def boot_diff(y, sa, sb, ta, tb, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    d_roc, d_f1 = [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_roc.append(roc_auc_score(yb, sa[idx]) - roc_auc_score(yb, sb[idx]))
        fa = precision_recall_fscore_support(yb, (sa[idx] >= ta).astype(int), average='binary', zero_division=0)[2]
        fb = precision_recall_fscore_support(yb, (sb[idx] >= tb).astype(int), average='binary', zero_division=0)[2]
        d_f1.append(fa - fb)
    obs_roc = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    obs_f1 = (precision_recall_fscore_support(y, (sa >= ta).astype(int), average='binary', zero_division=0)[2] -
              precision_recall_fscore_support(y, (sb >= tb).astype(int), average='binary', zero_division=0)[2])
    return (obs_roc, *np.percentile(d_roc, [2.5, 97.5])), (obs_f1, *np.percentile(d_f1, [2.5, 97.5]))

df = build()
from calibration_harness import best_tau
dev_m = df[(df.split == 'dev') & (df.cat != 'llm_deep')]
tst_m = df[(df.split == 'test') & (df.cat != 'llm_deep')]
tst_sv = df[(df.split == 'test') & (df.cat.isin(['llm_shallow', 'llm_hard_neg']))]
tst_all = df[df.split == 'test']

taus = {}
print('== FROZEN TEST RESULTS (tau calibrated on dev) ==')
print(f'{"detector":15s} {"tau":>5s} {"ROC":>7s} {"PR":>7s} {"sh-vs-hd":>9s} {"P":>6s} {"R":>6s} {"F1":>6s}')
for d in DETS:
    t = best_tau(dev_m.label.values, dev_m[d].values)
    taus[d] = t
    y, s = tst_m.label.values, tst_m[d].values
    p, r, f1, _ = precision_recall_fscore_support(y, (s >= t).astype(int), average='binary', zero_division=0)
    print(f'{d:15s} {t:5.2f} {roc_auc_score(y, s):7.3f} {average_precision_score(y, s):7.3f} '
          f'{roc_auc_score(tst_sv.label, tst_sv[d]):9.3f} {p:6.3f} {r:6.3f} {f1:6.3f}')

print('\n== PER CATEGORY ON TEST (recall for pos / FPR for neg) ==')
print(f'{"cat":14s} {"n":>4s} ' + ' '.join(f'{d:>13s}' for d in DETS))
for c in ['easy_neg', 'llm_deep', 'llm_hard_neg', 'llm_shallow']:
    sub = tst_all[tst_all.cat == c]
    vals = ' '.join(f'{(sub[d] >= taus[d]).mean():13.3f}' for d in DETS)
    print(f'{c:14s} {len(sub):4d} {vals}')

print('\n== PAIRED BOOTSTRAP 95% CI (A minus B, test, B=1000) ==')
pairs = [
    ('dfg_wl_canon', 'dfg_wl'),
    ('dfg_wl_canon2', 'dfg_wl_canon'),
    ('tok3n_canon', 'tok3_norm'),
    ('tok3n_canon2', 'tok3n_canon'),
    ('dfg_wl_canon', 'tok3n_canon'),
    ('dfg_wl_canon2', 'tok3n_canon2'),
]
y = tst_m.label.values
for a, b in pairs:
    roc_ci, f1_ci = boot_diff(y, tst_m[a].values, tst_m[b].values, taus[a], taus[b])
    print(f'{a:14s} - {b:14s} | dROC={roc_ci[0]:+.3f} [{roc_ci[1]:+.3f}, {roc_ci[2]:+.3f}] | dF1={f1_ci[0]:+.3f} [{f1_ci[1]:+.3f}, {f1_ci[2]:+.3f}]')
