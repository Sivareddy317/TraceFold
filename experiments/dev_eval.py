"""Step 6: compare canonicalizer v1 vs v2 on the DEV split only (rules were designed on dev failures; test stays untouched).
  python dev_eval.py
Needs llm_launder_dataset.jsonl and all pipeline modules, incl. tracefold_v2.py. Prints DEV numbers only."""
import numpy as np
import tracefold_v2                                   # registers dfg_wl_canon2 / dfg_wl_canon2c / tok3n_canon2 in DET
from sklearn.metrics import roc_auc_score
from llm_score import build

NAMES = ['dfg_wl_canon', 'dfg_wl_canon2', 'dfg_wl_canon2c', 'tok3n_canon', 'tok3n_canon2']


def main():
    df = build()
    d = df[df.split == 'dev']
    y = d.label.values
    sh, hn = d[d.cat == 'llm_shallow'], d[d.cat == 'llm_hard_neg']
    sv = d[d.cat.isin(['llm_shallow', 'llm_hard_neg'])]
    print(f'DEV: {len(sh)} shallow, {len(hn)} hard-neg, {(d.cat == "easy_neg").sum()} easy-neg (llm_deep excluded from ROC)\n')
    print(f'{"detector":16s} {"ROC all":>8s} {"ROC shallow-vs-hard":>20s} {"mean shallow":>13s} {"mean hard":>10s} {"mean easy":>10s} {"gap(sh-hard)":>13s}')
    main_set = d[d.cat != 'llm_deep']
    for n in NAMES:
        if n not in d:
            continue
        print(f'{n:16s} {roc_auc_score(main_set.label, main_set[n]):8.3f} {roc_auc_score(sv.label, sv[n]):20.3f} '
              f'{sh[n].mean():13.3f} {hn[n].mean():10.3f} {d[d.cat == "easy_neg"][n].mean():10.3f} {sh[n].mean() - hn[n].mean():13.3f}')


if __name__ == '__main__':
    main()
