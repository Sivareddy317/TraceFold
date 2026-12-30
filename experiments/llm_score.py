"""Step 4c: score the verified LLM dataset offline with all 5 detectors."""
import json, sys
import numpy as np
import pandas as pd
try:
    DET, prf, best_tau, auc, clean, src_of
except NameError:
    from calibration_harness import DET, prf, best_tau, auc, clean, src_of
from sklearn.metrics import roc_auc_score
from llm_generate import load_rows

CAT = {'shallow': ('llm_shallow', 1), 'deep': ('llm_deep', 1), 'indep': ('llm_hard_neg', 0)}

def build(path='llm_launder_dataset.jsonl', easy_cap=300, seed=0):
    rows = load_rows()
    with open(path) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if not recs:
        sys.exit(f'{path} is empty.')
    canon = {}
    for t in {r['task_id'] for r in recs}:
        r = rows[t]
        canon[t] = src_of(clean(r['prompt'] + r['canonical_solution'], r['entry_point']))
    out = [(r['task_id'], r['split'], CAT[r['kind']][0], CAT[r['kind']][1], canon[r['task_id']], r['clean_code']) for r in recs]
    rng = np.random.default_rng(seed)
    for sp in ('dev', 'test'):
        ts = sorted({r['task_id'] for r in recs if r['split'] == sp})
        pr = [(a, b) for i, a in enumerate(ts) for b in ts[i + 1:]]
        for k in rng.permutation(len(pr))[:easy_cap]:
            a, b = pr[k]
            out.append((f'{a}x{b}', sp, 'easy_neg', 0, canon[a], canon[b]))
    df = pd.DataFrame(out, columns=['task', 'split', 'cat', 'label', 'a', 'b'])
    for d, f in DET.items():
        df[d] = [f(a, b) for a, b in zip(df.a, df.b)]
    return df.drop(columns=['a', 'b'])

def boot(test, d1, d2, t1, t2, B=1000, seed=0):
    groups = [g for _, g in test.groupby('task')]
    rng = np.random.default_rng(seed)
    res = {'ROC': [], 'F1': []}
    for _ in range(B):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if s.label.nunique() < 2:
            continue
        y = s.label.values
        res['ROC'].append(roc_auc_score(y, s[d1]) - roc_auc_score(y, s[d2]))
        res['F1'].append(prf(y, s[d1].values, t1)[2] - prf(y, s[d2].values, t2)[2])
    if not res['ROC']:
        return {'ROC': None, 'F1': None}
    return {k: (round(float(np.mean(v)), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)) for k, v in res.items()}

def report(df):
    pos = df[df.cat != 'llm_deep']
    dev, test = pos[pos.split == 'dev'], pos[pos.split == 'test']
    print('== COUNTS ==\n', pd.crosstab(df.cat, df.split).to_string())
    if dev.empty or test.empty:
        sys.exit('Need both dev and test splits populated in llm_launder_dataset.jsonl.')
    rows, taus = [], {}
    for d in DET:
        taus[d] = best_tau(dev.label.values, dev[d].values)
        r, p = auc(test.label.values, test[d].values)
        pr, rc, f1 = prf(test.label.values, test[d].values, taus[d])
        hn = test[test.cat.isin(['llm_shallow', 'llm_hard_neg'])]
        rows.append({'detector': d, 'tau(dev)': taus[d], 'ROC test': round(r, 3), 'PR test': round(p, 3),
                     'ROC shallow-vs-hard': round(auc(hn.label.values, hn[d].values)[0], 3),
                     'P': round(pr, 3), 'R': round(rc, 3), 'F1': round(f1, 3)})
    print('\n== TEST (held-out model/tasks), tau chosen on dev ==\n', pd.DataFrame(rows).to_string(index=False))
    print('\n== PER CATEGORY on TEST at dev tau: recall (positives) / FPR (negatives) ==')
    t = df[df.split == 'test']
    print(pd.DataFrame([{'cat': c, 'n': len(g), **{d: round(float((g[d] >= taus[d]).mean()), 3) for d in DET}}
                        for c, g in t.groupby('cat')]).to_string(index=False))
    print('\n== MEAN SCORE BY CATEGORY (test) ==\n', t.groupby('cat')[list(DET)].mean().round(3).to_string())
    print('\n== PAIRED BOOTSTRAP 95% CI: dfg_wl_canon minus tok3n_canon (test) ==')
    print(boot(test, 'dfg_wl_canon', 'tok3n_canon', taus['dfg_wl_canon'], taus['tok3n_canon']))

if __name__ == '__main__':
    df = build()
    df.to_csv('llm_scores.csv', index=False)
    report(df)
