"""Step 7: per-task paired test - does the laundered rewrite look MORE similar to the original than the independent solution does?
Also stratified by function size (original's canonical-DFG node count). DEV only unless --allow-test.
  python size_analysis.py
Win = sim(original, shallow rewrite) > sim(original, independent solution) for the same task (ties count 0.5); chance = 0.5."""
import argparse, json, sys
import numpy as np
import pandas as pd
import tracefold_v2                                     # registers v2 detectors in DET
from calibration_harness import DET, clean, src_of
from ast_canonicalizer import canon_src
from dfg_extractor import function_graphs
from llm_generate import load_rows

NAMES = ['dfg_wl_canon', 'dfg_wl_canon2', 'tok3n_canon', 'tok3n_canon2']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--file', default='llm_launder_dataset.jsonl')
    p.add_argument('--split', default='dev')
    p.add_argument('--allow-test', action='store_true')
    a = p.parse_args()
    if a.split != 'dev' and not a.allow_test:
        sys.exit('Exploration on DEV only; pass --allow-test for a final, pre-declared report.')
    rows = load_rows()
    recs = [r for r in map(json.loads, open(a.file)) if r['split'] == a.split]
    by = {}
    for r in recs:
        by.setdefault(r['task_id'], {}).setdefault(r['kind'], r['clean_code'])
    out = []
    for t, d in by.items():
        if 'shallow' not in d or 'indep' not in d:
            continue
        row = rows[t]
        orig = src_of(clean(row['prompt'] + row['canonical_solution'], row['entry_point']))
        rec = {'task': t, 'size': len(next(iter(function_graphs(canon_src(orig)).values())))}
        for n in NAMES:
            s, h = DET[n](orig, d['shallow']), DET[n](orig, d['indep'])
            rec[n + '_diff'] = s - h
            rec[n + '_win'] = 1.0 if s > h else 0.5 if s == h else 0.0
        out.append(rec)
    df = pd.DataFrame(out)
    df['size_bin'] = pd.qcut(df['size'], 3, labels=['small', 'medium', 'large'], duplicates='drop')
    print(f'{len(df)} tasks with both a shallow rewrite and an independent solution (split={a.split}); chance win rate = 0.50')
    print('size ranges (canonical DFG nodes):', df.groupby('size_bin', observed=True)['size'].agg(['min', 'max', 'count']).to_dict('index'))
    print(f'\n{"detector":15s} {"win all":>8s} ' + ' '.join(f'{b:>8s}' for b in df.size_bin.cat.categories) + f' {"spearman(size, diff)":>22s}')
    for n in NAMES:
        w = df.groupby('size_bin', observed=True)[n + '_win'].mean()
        print(f'{n:15s} {df[n + "_win"].mean():8.2f} ' + ' '.join(f'{w.get(b, float("nan")):8.2f}' for b in df.size_bin.cat.categories)
              + f' {df["size"].corr(df[n + "_diff"], method="spearman"):22.2f}')
    print('\n(win rate by size tercile is based on ~10 tasks per bin: treat as descriptive, not significant)')


if __name__ == '__main__':
    main()
