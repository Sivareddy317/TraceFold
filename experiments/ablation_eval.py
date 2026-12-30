"""Step 9: ablations - WL depth, control-dependence edges, per-rule canonicalizer (leave-one-out of the 5 v1 rules; add-one of the 4 v2 rules).
  python ablation_eval.py            # DEV only: tau and metrics all from dev (use this to look at results)
  python ablation_eval.py --final    # run ONCE: test at dev-calibrated tau + paired bootstrap vs the base config of the same family
Pairs come from llm_score.build(), i.e. exactly the pairs used in the frozen results (deep rewrites excluded from ROC/F1)."""
import argparse, ast, copy
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import tracefold_v2 as V                                  # also registers v2 detectors
from ast_canonicalizer import _lists, _flatten_if, _for_to_while
from calibration_harness import DET, tok3, prf, best_tau
from dfg_extractor import function_graphs
from wl_kernel import wl_sim
import llm_score

V1 = ('for', 'aug', 'cmp', 'truthy', 'flatten')


class _CanonFlags(ast.NodeTransformer):
    """The v1 canonicalizer's expression-level rules, each switchable."""
    def __init__(self, cmp, aug, truthy):
        self.cmp, self.aug, self.truthy = cmp, aug, truthy

    def visit_Compare(self, n):
        self.generic_visit(n)
        if self.cmp and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Gt, ast.GtE)):
            op = ast.Lt() if isinstance(n.ops[0], ast.Gt) else ast.LtE()
            return ast.Compare(n.comparators[0], [op], [n.left])
        return n

    def visit_AugAssign(self, n):
        self.generic_visit(n)
        if self.aug and isinstance(n.target, ast.Name):
            return ast.Assign([ast.Name(n.target.id, ast.Store())], ast.BinOp(ast.Name(n.target.id, ast.Load()), n.op, n.value))
        return n

    def _cond(self, n):
        self.generic_visit(n)
        t = n.test
        if self.truthy and isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.left, ast.Name) \
                and isinstance(t.comparators[0], ast.Constant) and type(t.comparators[0].value) is int and t.comparators[0].value == 0:
            if isinstance(t.ops[0], ast.NotEq):
                n.test = t.left
            elif isinstance(t.ops[0], ast.Eq):
                n.test = ast.UnaryOp(ast.Not(), t.left)
        return n
    visit_If = visit_While = visit_IfExp = _cond


def canon_variant(code, v1=V1, v2=()):
    fn = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)][0]
    t = copy.deepcopy(fn)
    if 'listcomp' in v2: _lists(t, V._expand_listcomp)
    if 'rangelen' in v2: _lists(t, V._range_len)
    if 'ctor' in v2: t = V._Ctor().visit(t)
    if 'nnf' in v2: t = V._NNF().visit(t)
    if 'for' in v1: _lists(t, _for_to_while)
    t = _CanonFlags('cmp' in v1, 'aug' in v1, 'truthy' in v1).visit(t)
    if 'flatten' in v1: _lists(t, _flatten_if)
    return ast.unparse(ast.fix_missing_locations(t)) + '\n'


def make_det(family, v1=V1, v2=(), h=3, control=True):
    cache = {}

    def prep(code):
        if code not in cache:
            c = canon_variant(code, v1, v2)
            cache[code] = c if family == 'tok' else next(iter(function_graphs(c, control_deps=control).values()))
        return cache[code]
    if family == 'dfg':
        return lambda a, b: wl_sim(prep(a), prep(b), h)
    return lambda a, b: tok3(prep(a), prep(b), True)


def variants():
    out = {}                                                  # name -> (group, family, detector)
    for fam in ('dfg', 'tok'):
        out[f'{fam}_BASE (v1, 5 rules)'] = ('base', fam, make_det(fam))
        for r in V1:
            out[f'{fam}_-{r}'] = ('leave-one-out (v1)', fam, make_det(fam, tuple(x for x in V1 if x != r)))
        for r in ('nnf', 'listcomp', 'rangelen', 'ctor'):
            out[f'{fam}_+{r}'] = ('add-one (v2 rule on top of v1)', fam, make_det(fam, V1, (r,)))
    for h in (1, 2, 4):
        out[f'dfg_h={h}'] = ('WL depth (base h=3)', 'dfg', make_det('dfg', h=h))
    out['dfg_no_control_edges'] = ('control-dependence edges', 'dfg', make_det('dfg', control=False))
    return out


def metrics(d, name, tau):
    y, s = d.label.values, d[name].values
    sv = d[d.cat.isin(['llm_shallow', 'llm_hard_neg'])]
    p, r, f = prf(y, s, tau)
    return {'ROC': roc_auc_score(y, s), 'ROC sh-vs-hd': roc_auc_score(sv.label, sv[name]), 'tau': tau, 'P': p, 'R': r, 'F1': f,
            'hardFPR': float((d[d.cat == 'llm_hard_neg'][name] >= tau).mean()), 'easyFPR': float((d[d.cat == 'easy_neg'][name] >= tau).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true', help='evaluate on TEST (run once, after looking at dev)')
    ap.add_argument('--boot', type=int, default=500)
    a = ap.parse_args()
    V_ = variants()
    for n, (_, _, f) in V_.items():
        DET[n] = f
    df = llm_score.build()
    df = df[df.cat != 'llm_deep']
    dev, test = df[df.split == 'dev'], df[df.split == 'test']
    taus = {n: best_tau(dev.label.values, dev[n].values) for n in V_}
    part, label = (test, 'TEST at dev-calibrated tau') if a.final else (dev, 'DEV (tau chosen on dev)')
    rows = []
    for n, (g, fam, _) in V_.items():
        m = metrics(part, n, taus[n]); m.update(group=g, family=fam, variant=n)
        rows.append(m)
    res = pd.DataFrame(rows)
    for fam in ('dfg', 'tok'):
        base = res[res.variant.str.startswith(f'{fam}_BASE')].iloc[0]
        res.loc[res.family == fam, 'dROC vs base'] = res.loc[res.family == fam, 'ROC'] - base['ROC']
        res.loc[res.family == fam, 'dF1 vs base'] = res.loc[res.family == fam, 'F1'] - base['F1']
    if a.final:
        for i, r in res.iterrows():
            base = f"{r.family}_BASE (v1, 5 rules)"
            if r.variant == base:
                continue
            b = llm_score.boot(test, r.variant, base, taus[r.variant], taus[base], B=a.boot)
            res.loc[i, 'dROC 95% CI'] = f"[{b['ROC'][1]:+.3f}, {b['ROC'][2]:+.3f}]"
            res.loc[i, 'dF1 95% CI'] = f"[{b['F1'][1]:+.3f}, {b['F1'][2]:+.3f}]"
    cols = ['variant', 'ROC', 'ROC sh-vs-hd', 'tau', 'P', 'R', 'F1', 'hardFPR', 'easyFPR', 'dROC vs base', 'dF1 vs base'] + \
           (['dROC 95% CI', 'dF1 95% CI'] if a.final else [])
    print(f'== ABLATIONS: {label}; deep rewrites excluded ==')
    for g in res.group.unique():
        print(f'\n-- {g} --')
        print(res[res.group == g][cols].round(3).to_string(index=False))
    res.to_csv('ablation_test.csv' if a.final else 'ablation_dev.csv', index=False)


if __name__ == '__main__':
    main()
