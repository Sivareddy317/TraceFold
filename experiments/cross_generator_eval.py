"""Step 10: cross-generator check. tau is calibrated on the Gemini DEV data, evaluation uses ANOTHER generator's TEST rewrites.
  python cross_generator_eval.py --dev llm_launder_dataset.jsonl --other llm_launder_dataset_qwen.jsonl
Run once, after the ablations."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import tracefold_v2                                       # registers v2 detectors
from calibration_harness import DET, prf, best_tau
import llm_score
import ablation_eval                                      # confirmatory configs suggested by the ablations (seen on Gemini dev+test)
DET['dfg_h1'] = ablation_eval.make_det('dfg', h=1)                      # WL depth 1, v1 canonicalizer
DET['dfg_h1_noctrl'] = ablation_eval.make_det('dfg', h=1, control=False)  # WL depth 1, no control-dependence edges

NAMES = ['dfg_wl', 'dfg_wl_canon', 'dfg_wl_canon2', 'dfg_h1', 'dfg_h1_noctrl', 'tok3_norm', 'tok3n_canon', 'tok3n_canon2']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev', default='llm_launder_dataset.jsonl')
    ap.add_argument('--other', required=True)
    a = ap.parse_args()
    dev_all = llm_score.build(a.dev)
    oth_all = llm_score.build(a.other)
    dev = dev_all[(dev_all.split == 'dev') & (dev_all.cat != 'llm_deep')]
    test_all = oth_all[oth_all.split == 'test']
    test = test_all[test_all.cat != 'llm_deep']
    print('OTHER-generator TEST counts:\n', test_all.cat.value_counts().to_string(), '\n')
    taus = {n: best_tau(dev.label.values, dev[n].values) for n in NAMES}
    sv = test[test.cat.isin(['llm_shallow', 'llm_hard_neg'])]
    rows = []
    for n in NAMES:
        p, r, f = prf(test.label.values, test[n].values, taus[n])
        deep = test_all[test_all.cat == 'llm_deep']
        rows.append({'detector': n, 'tau(Gemini dev)': taus[n], 'ROC': round(roc_auc_score(test.label, test[n]), 3),
                     'ROC sh-vs-hd': round(roc_auc_score(sv.label, sv[n]), 3), 'P': round(p, 3), 'R': round(r, 3), 'F1': round(f, 3),
                     'deep rec': round(float((deep[n] >= taus[n]).mean()), 3) if len(deep) else float('nan'),
                     'hardFPR': round(float((test[test.cat == 'llm_hard_neg'][n] >= taus[n]).mean()), 3),
                     'easyFPR': round(float((test[test.cat == 'easy_neg'][n] >= taus[n]).mean()), 3)})
    print('== CROSS-GENERATOR TEST (tau from Gemini dev) ==\n', pd.DataFrame(rows).to_string(index=False))
    print('\n== PAIRED BOOTSTRAP 95% CI (A minus B) ==')
    for A, B in [('dfg_wl_canon', 'tok3n_canon'), ('dfg_wl_canon2', 'tok3n_canon2'), ('dfg_wl_canon', 'dfg_wl'), ('tok3n_canon', 'tok3_norm'),
                 ('dfg_h1', 'dfg_wl_canon'), ('dfg_h1', 'tok3n_canon')]:
        b = llm_score.boot(test, A, B, taus[A], taus[B])
        print(f'{A:14s} - {B:12s} | dROC={b["ROC"][0]:+.3f} [{b["ROC"][1]:+.3f}, {b["ROC"][2]:+.3f}] | dF1={b["F1"][0]:+.3f} [{b["F1"][1]:+.3f}, {b["F1"][2]:+.3f}]')


if __name__ == '__main__':
    main()
