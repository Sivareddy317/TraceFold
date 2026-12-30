"""Step 5: failure-mode analysis of SHALLOW LLM rewrites. Uses DEV split only (design rules on dev; keep test untouched).
  python failure_analysis.py                      -> console summary + failure_report.md
  python failure_analysis.py --worst 15 --file llm_launder_dataset.jsonl
Needs: llm_launder_dataset.jsonl (from llm_verify.py) + the pipeline modules in the same folder."""
import argparse, ast, builtins, collections, json, sys
import numpy as np
try:
    DET, canon_src, function_graphs
except NameError:
    from calibration_harness import DET, clean, src_of
    from ast_canonicalizer import canon_src
    from dfg_extractor import function_graphs
from llm_generate import load_rows

BUILTINS = {n for n in dir(builtins) if not n.startswith('_')}
CMP = {ast.Lt: '<', ast.Gt: '>', ast.LtE: '<=', ast.GtE: '>='}


def fn_of(code):
    return [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)][0]


def locals_of(fn):
    s = {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
    s |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return s


def feats(fn):
    c = collections.Counter(type(n).__name__ for n in ast.walk(fn))
    calls = collections.Counter(n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in BUILTINS)
    cmp_ = collections.Counter(CMP[type(o)] for n in ast.walk(fn) if isinstance(n, ast.Compare) for o in n.ops if type(o) in CMP)
    stmts = sum(isinstance(n, ast.stmt) for n in ast.walk(fn))
    if_else = sum(isinstance(n, ast.If) and bool(n.orelse) for n in ast.walk(fn))
    recursive = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn.name for n in ast.walk(fn))
    return dict(c=c, calls=calls, cmp=cmp_, stmts=stmts, if_else=if_else, recursive=recursive, size=sum(c.values()))


def changes(a, b):
    """What did the rewrite b change relative to the original a? (computed on the RAW, uncanonicalized ASTs)"""
    fa, fb = feats(a), feats(b)
    ca, cb = fa['c'], fb['c']
    comp = lambda c: sum(c[k] for k in ('ListComp', 'SetComp', 'DictComp', 'GeneratorExp'))
    flags = []
    if (ca['For'], ca['While']) != (cb['For'], cb['While']): flags.append('loop_idiom (for/while count)')
    if comp(ca) != comp(cb): flags.append('comprehension added/removed')
    if fa['calls'] != fb['calls']: flags.append('builtin calls differ')
    if (ca['If'], fa['if_else']) != (cb['If'], fb['if_else']): flags.append('if/else structure')
    if ca['IfExp'] != cb['IfExp']: flags.append('ternary added/removed')
    if cb['Assign'] + cb['AugAssign'] - ca['Assign'] - ca['AugAssign'] >= 1: flags.append('extra variables/assignments')
    if fb['stmts'] - fa['stmts'] <= -2: flags.append('statements collapsed')
    if fa['cmp'] != fb['cmp']: flags.append('comparison operators differ')
    if fa['recursive'] != fb['recursive']: flags.append('recursion <-> iteration')
    r = fb['size'] / max(1, fa['size'])
    if r < 0.7 or r > 1.4: flags.append('size changed >30%')
    return flags, round(r, 2)


def label_diff(code_a, code_b):
    ga = next(iter(function_graphs(canon_src(code_a)).values()))
    gb = next(iter(function_graphs(canon_src(code_b)).values()))
    la = collections.Counter(d['label'] for _, d in ga.nodes(data=True))
    lb = collections.Counter(d['label'] for _, d in gb.nodes(data=True))
    miss, extra = la - lb, lb - la
    f = lambda c: ', '.join(f'{k} x{v}' for k, v in c.most_common(4)) or '-'
    return f(miss), f(extra), (len(ga), len(gb))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--file', default='llm_launder_dataset.jsonl')
    p.add_argument('--split', default='dev')
    p.add_argument('--worst', type=int, default=12)
    p.add_argument('--allow-test', action='store_true')
    a = p.parse_args()
    if a.split != 'dev' and not a.allow_test:
        sys.exit('Design analysis on DEV only. Pass --allow-test only for a final, rule-frozen report.')
    rows = load_rows()
    recs = [r for r in map(json.loads, open(a.file)) if r['split'] == a.split and r['kind'] == 'shallow']
    if not recs:
        sys.exit('No shallow records for that split.')
    out = []
    for r in recs:
        t = rows[r['task_id']]
        orig_fn = clean(t['prompt'] + t['canonical_solution'], t['entry_point'])
        orig = src_of(orig_fn)
        rew = r['clean_code']
        fa, fb = fn_of(orig), fn_of(rew)
        flags, ratio = changes(fa, fb)
        lo, lr = locals_of(fa) - {fa.name}, locals_of(fb)
        renamed = len(lo - lr) / max(1, len(lo))
        miss, extra, sizes = label_diff(orig, rew)
        out.append(dict(task=r['task_id'], orig=orig, rew=rew, flags=flags, ratio=ratio, renamed=renamed, miss=miss, extra=extra, sizes=sizes,
                        **{d: DET[d](orig, rew) for d in ('dfg_wl', 'dfg_wl_canon', 'tok3', 'tok3_norm', 'tok3n_canon')}))
    n = len(out)
    sc = lambda k: np.array([o[k] for o in out])
    print(f'== {n} verified SHALLOW rewrites, split={a.split} ==')
    print('mean similarity  ' + '  '.join(f'{d}={sc(d).mean():.3f}' for d in ('dfg_wl', 'dfg_wl_canon', 'tok3', 'tok3_norm', 'tok3n_canon')))
    print('\n== DID THE MODEL ACTUALLY LAUNDER? (identifier renaming) ==')
    rn = sc('renamed')
    print(f'identifiers renamed: mean {rn.mean():.2f} of original locals; >=50% renamed in {(rn >= .5).mean():.0%} of rewrites; '
          f'nothing renamed in {(rn == 0).mean():.0%}; raw token 3-gram sim > 0.6 in {(sc("tok3") > .6).mean():.0%}')
    print('\n== CHANGE TYPES (taxonomy): count, and mean canonical-DFG similarity with vs without ==')
    allflags = collections.Counter(f for o in out for f in o['flags'])
    print(f'{"change type":34s} {"n":>3s} {"with":>6s} {"without":>8s}')
    for f, c in allflags.most_common():
        w = np.mean([o['dfg_wl_canon'] for o in out if f in o['flags']])
        wo = np.mean([o['dfg_wl_canon'] for o in out if f not in o['flags']]) if c < n else float('nan')
        print(f'{f:34s} {c:3d} {w:6.2f} {wo:8.2f}')
    print(f'{"(no structural change detected)":34s} {sum(not o["flags"] for o in out):3d} '
          f'{np.mean([o["dfg_wl_canon"] for o in out if not o["flags"]] or [np.nan]):6.2f}')
    worst = sorted(out, key=lambda o: o['dfg_wl_canon'])[:a.worst]
    print(f'\n== {len(worst)} LOWEST canonical-DFG pairs ==')
    for o in worst:
        print(f'{o["task"]:15s} dfg_canon={o["dfg_wl_canon"]:.2f} tok3n_canon={o["tok3n_canon"]:.2f} renamed={o["renamed"]:.0%} | '
              f'{"; ".join(o["flags"]) or "no flag"}')
        print(f'{"":15s} graph nodes {o["sizes"][0]}->{o["sizes"][1]} | missing: {o["miss"]} | extra: {o["extra"]}')
    with open('failure_report.md', 'w', encoding='utf-8') as f:
        f.write(f'# Failure analysis ({a.split}, {n} shallow rewrites)\n\n')
        for o in worst:
            f.write(f'## {o["task"]}  dfg_canon={o["dfg_wl_canon"]:.2f}  tok3n_canon={o["tok3n_canon"]:.2f}\n'
                    f'Changes: {"; ".join(o["flags"]) or "none detected"}  \nMissing nodes: {o["miss"]}  \nExtra nodes: {o["extra"]}\n\n'
                    f'Original:\n```python\n{o["orig"]}```\nRewrite:\n```python\n{o["rew"]}```\n\n')
    print('\nfull side-by-side code for the pairs above -> failure_report.md')


if __name__ == '__main__':
    main()
