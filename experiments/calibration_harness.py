"""Step 3: calibration harness = the frozen "BEFORE" baseline (no AST canonicalization yet).
Colab: paste as a new cell AFTER dfg_extractor / wl_kernel cells, then it runs run() itself.
Linux/Colab only (SIGALRM timeouts). Pairs: pure_rename, 5 syntax-shallow mutations (+composite),
hard negatives (independent solutions, test-verified), easy negatives (different tasks)."""
import ast, copy, collections, gzip, io, json, keyword, os, tokenize, urllib.request
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
try:
    function_graphs, wl_sim
except NameError:
    from dfg_extractor import function_graphs
    from wl_kernel import wl_sim
try:
    canon_src
except NameError:
    from ast_canonicalizer import canon_src

HE_URL = 'https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz'

# Independent second solutions (hard negatives). Each is verified against the task's tests at run time.
ALT = {
 0: "def has_close_elements(numbers, threshold):\n    s = sorted(numbers)\n    for i in range(len(s) - 1):\n        if s[i + 1] - s[i] < threshold:\n            return True\n    return False\n",
 3: "def below_zero(operations):\n    total = 0\n    for o in operations:\n        total = total + o\n        if total < 0:\n            return True\n    return False\n",
 4: "def mean_absolute_deviation(numbers):\n    n = len(numbers)\n    m = sum(numbers) / n\n    total = 0.0\n    for x in numbers:\n        total += abs(x - m)\n    return total / n\n",
 7: "def filter_by_substring(strings, substring):\n    result = []\n    for s in strings:\n        if s.find(substring) != -1:\n            result.append(s)\n    return result\n",
 8: "def sum_product(numbers):\n    p = 1\n    for n in numbers:\n        p *= n\n    return (sum(numbers), p)\n",
 12: "def longest(strings):\n    best = None\n    for s in strings:\n        if best is None or len(s) > len(best):\n            best = s\n    return best\n",
 13: "def greatest_common_divisor(a, b):\n    if b == 0:\n        return a\n    return greatest_common_divisor(b, a % b)\n",
 15: "def string_sequence(n):\n    out = ''\n    for i in range(n + 1):\n        out += str(i)\n        if i < n:\n            out += ' '\n    return out\n",
 16: "def count_distinct_characters(string):\n    seen = []\n    for ch in string.lower():\n        if ch not in seen:\n            seen.append(ch)\n    return len(seen)\n",
 18: "def how_many_times(string, substring):\n    count = 0\n    start = 0\n    while True:\n        idx = string.find(substring, start)\n        if idx == -1:\n            break\n        count += 1\n        start = idx + 1\n    return count\n",
 22: "def filter_integers(values):\n    result = []\n    for v in values:\n        if isinstance(v, int):\n            result.append(v)\n    return result\n",
 24: "def largest_divisor(n):\n    d = n - 1\n    while d > 0:\n        if n % d == 0:\n            return d\n        d -= 1\n    return 1\n",
 29: "def filter_by_prefix(strings, prefix):\n    return list(filter(lambda s: s[:len(prefix)] == prefix, strings))\n",
 30: "def get_positive(l):\n    out = []\n    for i in range(len(l)):\n        if l[i] > 0:\n            out.append(l[i])\n    return out\n",
 31: "def is_prime(n):\n    if n < 2:\n        return False\n    if n < 4:\n        return True\n    if n % 2 == 0:\n        return False\n    i = 3\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 2\n    return True\n",
 34: "def unique(l):\n    seen = set()\n    for x in l:\n        seen.add(x)\n    result = list(seen)\n    result.sort()\n    return result\n",
 35: "def max_element(l):\n    best = l[0]\n    for i in range(1, len(l)):\n        if l[i] > best:\n            best = l[i]\n    return best\n",
 42: "def incr_list(l):\n    result = []\n    for x in l:\n        result.append(x + 1)\n    return result\n",
 48: "def is_palindrome(text):\n    left, right = 0, len(text) - 1\n    while left < right:\n        if text[left] != text[right]:\n            return False\n        left += 1\n        right -= 1\n    return True\n",
 49: "def modp(n, p):\n    result = 1\n    while n > 0:\n        result = result * 2 % p\n        n -= 1\n    return result\n",
 52: "def below_threshold(l, t):\n    return all(x < t for x in l)\n",
 55: "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
 58: "def common(l1, l2):\n    result = []\n    for x in sorted(set(l1)):\n        if x in l2:\n            result.append(x)\n    return result\n",
 59: "def largest_prime_factor(n):\n    factor = 2\n    while factor * factor <= n:\n        if n % factor == 0:\n            n //= factor\n        else:\n            factor += 1\n    return n\n",
 60: "def sum_to_n(n):\n    total = 0\n    for i in range(1, n + 1):\n        total += i\n    return total\n",
}


# ---------------------------------------------------------------- code normalisation / execution
def clean(src, entry):
    """Keep only the entry function; drop docstrings + annotations so all detectors see equal input."""
    fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == entry][-1]
    for n in ast.walk(fn):
        if isinstance(n, ast.arg):
            n.annotation = None
        if isinstance(n, ast.FunctionDef):
            n.returns = None
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], 'value', None), ast.Constant) \
                    and isinstance(n.body[0].value.value, str) and len(n.body) > 1:
                n.body.pop(0)
    return fn


def passes(code, test, timeout=3):
    """Run the HumanEval check() on `code` in a subprocess (Windows/Linux/Colab safe)."""
    import subprocess, sys, tempfile
    name = [n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)][0]
    prog = 'from typing import *\nimport math\n' + code + '\n\n' + test + f'\n\ncheck({name})\n'
    fd, path = tempfile.mkstemp(suffix='.py')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(prog)
        return subprocess.run([sys.executable, path], capture_output=True, timeout=timeout).returncode == 0
    except BaseException:
        return False
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ---------------------------------------------------------------- semantic-preserving mutations
def _lists(tree, fix):
    for node in ast.walk(tree):
        for f in ('body', 'orelse', 'finalbody'):
            seq = getattr(node, f, None)
            if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                setattr(node, f, fix(seq))


def _flatten_if(seq):
    """if c: return x / else|elif ...  ->  if c: return x ; <rest hoisted>   (elif <-> sequential if)"""
    out = []
    for s in seq:
        out.append(s)
        if isinstance(s, ast.If) and s.orelse and isinstance(s.body[-1], (ast.Return, ast.Raise)):
            rest, s.orelse = s.orelse, []
            out.extend(_flatten_if(rest))
    return out


def _nest_else(seq):
    """if c: return x ; rest  ->  if c: return x / else: rest   (sequential if <-> elif/else chain)"""
    for i, s in enumerate(seq[:-1]):
        if isinstance(s, ast.If) and not s.orelse and isinstance(s.body[-1], (ast.Return, ast.Raise)):
            s.orelse = _nest_else(seq[i + 1:])
            return seq[:i + 1]
    return seq


def _for_to_while(seq):
    out = []
    for s in seq:
        it = getattr(s, 'iter', None)
        if (isinstance(s, ast.For) and not s.orelse and isinstance(s.target, ast.Name)
                and isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == 'range'
                and len(it.args) in (1, 2) and not any(isinstance(n, ast.Continue) for n in ast.walk(s))):
            start, stop = (ast.Constant(0), it.args[0]) if len(it.args) == 1 else (it.args[0], it.args[1])
            i = s.target.id
            out.append(ast.Assign([ast.Name(i, ast.Store())], start, lineno=0))
            step = ast.AugAssign(ast.Name(i, ast.Store()), ast.Add(), ast.Constant(1))
            out.append(ast.While(ast.Compare(ast.Name(i, ast.Load()), [ast.Lt()], [stop]), s.body + [step], []))
        else:
            out.append(s)
    return out


class _Cmp(ast.NodeTransformer):
    M = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE}

    def visit_Compare(self, n):
        self.generic_visit(n)
        if len(n.ops) == 1 and type(n.ops[0]) in self.M:
            return ast.Compare(n.comparators[0], [self.M[type(n.ops[0])]()], [n.left])
        return n


class _Aug(ast.NodeTransformer):
    def visit_AugAssign(self, n):
        self.generic_visit(n)
        if isinstance(n.target, ast.Name):
            return ast.Assign([ast.Name(n.target.id, ast.Store())],
                              ast.BinOp(ast.Name(n.target.id, ast.Load()), n.op, n.value))
        return n


class _Truthy(ast.NodeTransformer):
    def _t(self, n):
        self.generic_visit(n)
        t = n.test
        if isinstance(t, ast.Name):
            n.test = ast.Compare(t, [ast.NotEq()], [ast.Constant(0)])
        elif isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not) and isinstance(t.operand, ast.Name):
            n.test = ast.Compare(t.operand, [ast.Eq()], [ast.Constant(0)])
        return n
    visit_If = visit_While = _t


class _Commute(ast.NodeTransformer):
    def visit_BinOp(self, n):
        self.generic_visit(n)
        return ast.BinOp(n.right, n.op, n.left) if isinstance(n.op, (ast.Add, ast.Mult)) else n


def _temp_var(seq):
    out = []
    for s in seq:
        if isinstance(s, ast.Return) and isinstance(s.value, (ast.BinOp, ast.Call, ast.Compare, ast.BoolOp)):
            out += [ast.Assign([ast.Name('_ret', ast.Store())], s.value, lineno=0), ast.Return(ast.Name('_ret', ast.Load()))]
        else:
            out.append(s)
    return out


def _loads(n):
    return {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}


def _reorder(seq):
    """swap the first adjacent pair of independent, call-free simple assignments"""
    ok = lambda s: (isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                    and not any(isinstance(x, ast.Call) for x in ast.walk(s.value)))
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        if ok(a) and ok(b):
            ta, tb = a.targets[0].id, b.targets[0].id
            if ta != tb and ta not in _loads(b.value) and tb not in _loads(a.value):
                seq[i], seq[i + 1] = b, a
                return seq
    return seq


def m_commute(t):     return _Commute().visit(t)
def m_temp_var(t):    _lists(t, _temp_var); return t
def m_stmt_reorder(t): _lists(t, _reorder); return t
def m_if_flatten(t):  _lists(t, _flatten_if); return t
def m_if_nest(t):     _lists(t, _nest_else); return t
def m_cmp_flip(t):    return _Cmp().visit(t)
def m_for_to_while(t): _lists(t, _for_to_while); return t
def m_truthy(t):      return _Truthy().visit(t)
def m_aug_expand(t):  return _Aug().visit(t)


MUTS = {'if_flatten': m_if_flatten, 'if_nest': m_if_nest, 'cmp_flip': m_cmp_flip, 'for_to_while': m_for_to_while,
        'truthy_explicit': m_truthy, 'aug_expand': m_aug_expand,
        # held-out: the canonicalizer has NO rule for these
        'HO_commute': m_commute, 'HO_temp_var': m_temp_var, 'HO_stmt_reorder': m_stmt_reorder}
COMPOSITE = [m_if_nest, m_cmp_flip, m_for_to_while, m_truthy, m_aug_expand]   # if_flatten omitted: it would undo if_nest


def rename(fn, prefix='v'):
    fn = copy.deepcopy(fn)
    names = {fn.name}
    for n in ast.walk(fn):
        if isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
        elif isinstance(n, ast.FunctionDef):
            names.add(n.name)
    mp = {nm: f'{prefix}{i}' for i, nm in enumerate(sorted(names))}
    for n in ast.walk(fn):
        if isinstance(n, ast.arg) and n.arg in mp:
            n.arg = mp[n.arg]
        elif isinstance(n, ast.Name) and n.id in mp:
            n.id = mp[n.id]
        elif isinstance(n, ast.FunctionDef) and n.name in mp:
            n.name = mp[n.name]
    return fn


def src_of(fn):
    return ast.unparse(ast.fix_missing_locations(copy.deepcopy(fn))) + '\n'


# ---------------------------------------------------------------- detectors
_SKIP = {tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER, tokenize.COMMENT}


def _tokens(code, norm):
    out = []
    for t in tokenize.generate_tokens(io.StringIO(code).readline):
        if t.type in _SKIP:
            continue
        if norm:
            if t.type == tokenize.NAME and not keyword.iskeyword(t.string):
                out.append('ID')
            elif t.type == tokenize.NUMBER:
                out.append('NUM')
            elif t.type == tokenize.STRING:
                out.append('STR')
            else:
                out.append(t.string)
        else:
            out.append(t.string)
    return out


def tok3(a, b, norm=False):
    """Token 3-gram Jaccard similarity."""
    g = lambda c: {tuple(x[i:i + 3]) for x in [_tokens(c, norm)] for i in range(len(x) - 2)}
    A, B = g(a), g(b)
    return len(A & B) / len(A | B) if A | B else 0.0


_GC = {}


def dfg(a, b):
    for c in (a, b):
        if c not in _GC:
            _GC[c] = next(iter(function_graphs(c).values()))
    return wl_sim(_GC[a], _GC[b])


DET = {'dfg_wl': dfg, 'tok3': tok3, 'tok3_norm': lambda a, b: tok3(a, b, True),
       'dfg_wl_canon': lambda a, b: dfg(canon_src(a), canon_src(b)),
       'tok3n_canon': lambda a, b: tok3(canon_src(a), canon_src(b), True)}


# ---------------------------------------------------------------- pair construction
def load_tasks(ids):
    path = '/tmp/HumanEval.jsonl.gz'
    if not os.path.exists(path):
        urllib.request.urlretrieve(HE_URL, path)
    rows = {r['task_id']: r for r in map(json.loads, gzip.open(path, 'rt'))}
    return [rows[f'HumanEval/{i}'] for i in ids]


def build_pairs():
    tasks = load_tasks(sorted(ALT))
    pairs, dropped = [], collections.Counter()
    canon = {}
    for k, r in enumerate(tasks):
        tid, entry, split = int(r['task_id'].split('/')[1]), r['entry_point'], ('dev' if k % 2 == 0 else 'test')
        fn = clean(r['prompt'] + r['canonical_solution'], entry)
        code = src_of(fn)
        assert passes(code, r['test']), f'canonical failed {tid}'
        canon[tid] = (code, split)
        altfn = clean(ALT[tid], entry)
        alt = src_of(altfn)
        assert passes(alt, r['test']), f'ALT failed {tid}'
        pairs.append((tid, split, 'hard_neg', 0, code, alt))
        for srcfn, scode in ((fn, code), (altfn, alt)):
            rn = src_of(rename(srcfn))
            assert passes(rn, r['test']), f'rename failed {tid}'
            pairs.append((tid, split, 'pure_rename', 1, scode, rn))
            # single mutations and composite (always followed by renaming, like a real laundering pass)
            for name, seq in list(MUTS.items()) + [('composite', COMPOSITE)]:
                t = copy.deepcopy(srcfn)
                for m in (seq if isinstance(seq, list) else [seq]):
                    t = m(t)
                ast.fix_missing_locations(t)
                if ast.dump(t) == ast.dump(srcfn):
                    dropped[(name, 'n/a')] += 1
                    continue
                mc = src_of(rename(t))
                if not passes(mc, r['test']):
                    dropped[(name, 'failed tests')] += 1
                    continue
                pairs.append((tid, split, name, 1, scode, mc))
    ids = sorted(canon)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if canon[a][1] == canon[b][1]:
                pairs.append((f'{a}x{b}', canon[a][1], 'easy_neg', 0, canon[a][0], canon[b][0]))
    return pairs, dropped


# ---------------------------------------------------------------- metrics
def prf(y, s, tau):
    p = s >= tau
    tp, fp, fn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def best_tau(y, s):
    grid = np.round(np.arange(0.05, 1.0001, 0.01), 2)
    f = [prf(y, s, t)[2] for t in grid]
    return float(grid[len(f) - 1 - int(np.argmax(f[::-1]))])        # ties -> higher tau


def auc(y, s):
    return (roc_auc_score(y, s), average_precision_score(y, s)) if 0 < y.sum() < len(y) else (float('nan'),) * 2


def run(csv_path='calibration_scores.csv'):
    pairs, dropped = build_pairs()
    df = pd.DataFrame(pairs, columns=['task', 'split', 'cat', 'label', 'a', 'b'])
    for d, f in DET.items():
        df[d] = [f(a, b) for a, b in zip(df.a, df.b)]
    df.drop(columns=['a', 'b']).to_csv(csv_path, index=False)
    print('\n== PAIR COUNTS (cat x split) ==')
    print(pd.crosstab(df.cat, df.split).to_string())
    print('\nmutations skipped (not applicable / failed behaviour tests):')
    for k, v in sorted(dropped.items()):
        print('  ', k, v)
    print('\n== SCORE BY CATEGORY: mean / min  (all splits) ==')
    g = df.groupby('cat')[list(DET)].agg(['mean', 'min']).round(3)
    print(g.to_string())
    dev, test = df[df.split == 'dev'], df[df.split == 'test']
    print('\n== THRESHOLD SWEEP on DEV  (P / R / F1) ==')
    rows = []
    for t in np.round(np.arange(0.60, 0.9501, 0.05), 2):
        rows.append([t] + [f'{a:.2f}/{b:.2f}/{c:.2f}' for d in DET for a, b, c in [prf(dev.label.values, dev[d].values, t)]])
    print(pd.DataFrame(rows, columns=['tau'] + list(DET)).to_string(index=False))
    print('\n== THRESHOLD-INDEPENDENT + dev-chosen operating point ==')
    hn = lambda d: d[d.cat.isin(['hard_neg']) | ((d.label == 1) & (d.cat != 'pure_rename'))]
    out = []
    for d in DET:
        tau = best_tau(dev.label.values, dev[d].values)
        row = {'detector': d, 'tau(dev F1)': tau}
        for nm, part in (('dev', dev), ('test', test)):
            row[f'ROC {nm}'], row[f'PR {nm}'] = [round(x, 3) for x in auc(part.label.values, part[d].values)]
        row['ROC test shallow-vs-hard'] = round(auc(hn(test).label.values, hn(test)[d].values)[0], 3)
        p, r, f = prf(test.label.values, test[d].values, tau)
        row.update({'P test': round(p, 3), 'R test': round(r, 3), 'F1 test': round(f, 3)})
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False))
    print('\n== PER-CATEGORY on TEST at dev tau: recall (pos cats) / false-positive rate (neg cats) ==')
    rows = []
    for c in df.cat.unique():
        part = test[test.cat == c]
        if not len(part):
            continue
        row = {'cat': c, 'n': len(part)}
        for d in DET:
            tau = best_tau(dev.label.values, dev[d].values)
            row[d] = round(float((part[d] >= tau).mean()), 3)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'\nscores saved to {csv_path}')
    return df


if __name__ == '__main__':
    run()
