"""Step 11: why do two generators behave so differently? Side-by-side description of two verified datasets (TEST split).
  python generator_compare.py --a llm_launder_dataset.jsonl --b llm_launder_dataset_qwen.jsonl
Reports, per generator: mean similarity by category (so you can see whether shallow rewrites stay close to the original or whether
independent solutions drift away), how much the shallow rewrites rename identifiers, and how many shallow rewrites collapse to the
original (identical canonical data-flow graph)."""
import argparse, json
import numpy as np
import pandas as pd
import tracefold_v2                                       # registers v2 detectors
from calibration_harness import DET, clean, src_of
from failure_analysis import fn_of, locals_of
from llm_generate import load_rows
import llm_score

SHOW = ['dfg_wl_canon', 'tok3n_canon']


def describe(label, path, rows):
    df = llm_score.build(path)
    t = df[df.split == 'test']
    print(f'\n=== {label}: {path} ===')
    print('pairs by category:', t.cat.value_counts().to_dict())
    m = t.groupby('cat')[SHOW].mean().round(3)
    print('mean similarity to the original (test):\n', m.to_string())
    if {'llm_shallow', 'llm_hard_neg'} <= set(m.index):
        print('gap (shallow - hard-neg):', {d: round(m.loc['llm_shallow', d] - m.loc['llm_hard_neg', d], 3) for d in SHOW})
    ren, collapse, n = [], 0, 0
    for r in map(json.loads, open(path)):
        if r['split'] != 'test' or r['kind'] != 'shallow':
            continue
        row = rows[r['task_id']]
        orig = src_of(clean(row['prompt'] + row['canonical_solution'], row['entry_point']))
        lo = locals_of(fn_of(orig)) - {fn_of(orig).name}
        ren.append(len(lo - locals_of(fn_of(r['clean_code']))) / max(1, len(lo)))
        collapse += DET['dfg_wl_canon'](orig, r['clean_code']) >= 0.999          # same canonical graph (names ignored)
        n += 1
    print(f'shallow rewrites: {n}; mean share of original locals renamed = {np.mean(ren):.2f}; '
          f'same canonical data-flow graph as the original (similarity 1.0) = {collapse}/{n}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', default='llm_launder_dataset.jsonl')
    ap.add_argument('--b', required=True)
    a = ap.parse_args()
    rows = load_rows()
    describe('Generator A (Gemini)', a.a, rows)
    describe('Generator B', a.b, rows)


if __name__ == '__main__':
    main()
