"""Step 8: memorization / convergence check on INDEPENDENT solutions (needs >= 2 verified independent samples per task).
  python contamination_check.py --file llm_launder_dataset_indep2.jsonl [--split dev]
For each task with independent solutions A and B (generated from the prompt only) and the canonical solution C:
  sim(A, C), sim(B, C)  vs  sim(A, B).
If independent-vs-canonical is clearly HIGHER than independent-vs-independent, the model is likely reproducing the benchmark's
canonical solution (memorization); if similar, similarity reflects natural convergence on a short specification."""
import argparse, json, itertools, sys
import numpy as np
import tracefold_v2                                     # registers v2 detectors
from calibration_harness import DET, clean, src_of
from llm_generate import load_rows

NAMES = ['dfg_wl_canon', 'dfg_wl_canon2', 'tok3n_canon', 'tok3n_canon2']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--file', required=True)
    p.add_argument('--split', default='dev')
    a = p.parse_args()
    rows = load_rows()
    by = {}
    for r in map(json.loads, open(a.file)):
        if r['kind'] == 'indep' and r['split'] == a.split:
            by.setdefault(r['task_id'], []).append(r['clean_code'])
    tasks = {t: v for t, v in by.items() if len(set(v)) >= 2}
    if not tasks:
        sys.exit('Need at least 2 distinct verified independent solutions per task in the file.')
    print(f'{len(tasks)} tasks with >=2 distinct independent solutions (split={a.split})\n')
    print(f'{"detector":15s} {"indep-vs-canon":>15s} {"indep-vs-indep":>15s} {"tasks canon>indep":>18s}')
    for n in NAMES:
        ic, ii, wins = [], [], []
        for t, v in tasks.items():
            r = rows[t]
            c = src_of(clean(r['prompt'] + r['canonical_solution'], r['entry_point']))
            sc = np.mean([DET[n](x, c) for x in v])
            si = np.mean([DET[n](x, y) for x, y in itertools.combinations(v, 2)])
            ic.append(sc); ii.append(si); wins.append(1.0 if sc > si else 0.5 if sc == si else 0.0)
        print(f'{n:15s} {np.mean(ic):15.3f} {np.mean(ii):15.3f} {np.mean(wins):18.2f}')
    print('\nchance for the last column is 0.50; values well above it suggest memorization of the canonical solution.')


if __name__ == '__main__':
    main()
