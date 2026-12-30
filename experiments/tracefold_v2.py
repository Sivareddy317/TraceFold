"""TraceFold v2: extra canonicalizer rules derived from the DEV failure analysis + graph-level assignment collapsing.
New canonical rules (applied BEFORE the v1 five-rule pass):
  R6 negation normal form: not (a > b) -> a <= b ; not (A and B) -> (not A) or (not B)
  R7 single-generator list comprehension -> explicit append loop
  R8 `for i in range(len(x))` / `range(0, len(x))` using only x[i] -> `for e in x`
  R9 constructor literals: list() -> [], dict() -> {}
Graph option: collapse_assign=True (pass-through assignments add no node) - ablation only, not the default.
Importing this module registers dfg_wl_canon2, dfg_wl_canon2c (ablation) and tok3n_canon2 in calibration_harness.DET."""
import ast
import copy
from ast_canonicalizer import canonicalize, _lists
from dfg_extractor import function_graphs
from wl_kernel import wl_sim


class _NNF(ast.NodeTransformer):
    INV = {ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
           ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is}

    def visit_UnaryOp(self, n):
        self.generic_visit(n)
        if isinstance(n.op, ast.Not):
            x = n.operand
            if isinstance(x, ast.Compare) and len(x.ops) == 1 and type(x.ops[0]) in self.INV:
                return ast.Compare(x.left, [self.INV[type(x.ops[0])]()], x.comparators)
            if isinstance(x, ast.BoolOp):
                op = ast.Or() if isinstance(x.op, ast.And) else ast.And()
                return self.visit(ast.BoolOp(op, [ast.UnaryOp(ast.Not(), v) for v in x.values]))
        return n


class _Ctor(ast.NodeTransformer):
    def visit_Call(self, n):
        self.generic_visit(n)
        if isinstance(n.func, ast.Name) and not n.args and not n.keywords:
            if n.func.id == 'list':
                return ast.List([], ast.Load())
            if n.func.id == 'dict':
                return ast.Dict([], [])
        return n


def _append_loop(acc, comp):
    g = comp.generators[0]
    body = [ast.Expr(ast.Call(ast.Attribute(ast.Name(acc, ast.Load()), 'append', ast.Load()), [comp.elt], []))]
    for cond in reversed(g.ifs):
        body = [ast.If(cond, body, [])]
    return ast.For(g.target, g.iter, body, [])


def _expand_listcomp(seq):
    out = []
    for s in seq:
        if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) \
                and isinstance(s.value, ast.ListComp) and len(s.value.generators) == 1 and not s.value.generators[0].is_async:
            t = s.targets[0].id
            out += [ast.Assign([ast.Name(t, ast.Store())], ast.List([], ast.Load()), lineno=0), _append_loop(t, s.value)]
        elif isinstance(s, ast.Return) and isinstance(s.value, ast.ListComp) and len(s.value.generators) == 1 \
                and not s.value.generators[0].is_async:
            out += [ast.Assign([ast.Name('_acc', ast.Store())], ast.List([], ast.Load()), lineno=0), _append_loop('_acc', s.value),
                    ast.Return(ast.Name('_acc', ast.Load()))]
        else:
            out.append(s)
    return out


def _only_index_use(loop, i, x):
    parents = {c: p for p in ast.walk(loop) for c in ast.iter_child_nodes(p)}
    for n in ast.walk(loop):
        if isinstance(n, ast.Name) and n.id == i and n is not loop.target:
            p = parents.get(n)
            if not (isinstance(p, ast.Subscript) and p.slice is n and isinstance(p.value, ast.Name) and p.value.id == x
                    and isinstance(p.ctx, ast.Load)):
                return False
        if isinstance(n, ast.Name) and n.id == x and isinstance(n.ctx, ast.Store):
            return False
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == x:
            return False
    return True


class _Elem(ast.NodeTransformer):
    def __init__(self, i, x):
        self.i, self.x = i, x

    def visit_Subscript(self, n):
        self.generic_visit(n)
        if isinstance(n.slice, ast.Name) and n.slice.id == self.i and isinstance(n.value, ast.Name) and n.value.id == self.x:
            return ast.Name('_e', ast.Load())
        return n


def _range_len(seq):
    is_len = lambda a: isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id == 'len' and len(a.args) == 1 \
        and isinstance(a.args[0], ast.Name)
    for s in seq:
        it = getattr(s, 'iter', None)
        if isinstance(s, ast.For) and not s.orelse and isinstance(s.target, ast.Name) and isinstance(it, ast.Call) \
                and isinstance(it.func, ast.Name) and it.func.id == 'range':
            a = it.args
            if (len(a) == 1 and is_len(a[0])) or (len(a) == 2 and isinstance(a[0], ast.Constant) and a[0].value == 0 and is_len(a[1])):
                x = a[-1].args[0].id
                if _only_index_use(s, s.target.id, x):
                    s.body = [_Elem(s.target.id, x).visit(b) for b in s.body]
                    s.target, s.iter = ast.Name('_e', ast.Store()), ast.Name(x, ast.Load())
    return seq


def canonicalize2(fn):
    t = copy.deepcopy(fn)
    _lists(t, _expand_listcomp)
    _lists(t, _range_len)
    t = _Ctor().visit(t)
    t = _NNF().visit(t)
    return canonicalize(ast.fix_missing_locations(t))          # then the v1 five rules


_C2 = {}


def canon2_src(code):
    if code not in _C2:
        fn = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)][0]
        _C2[code] = ast.unparse(canonicalize2(fn)) + '\n'
    return _C2[code]


_G2 = {}


def dfg_v2(a, b, collapse=False):
    """collapse=False is the candidate; collapse=True is an ablation (it LOWERED similarity on the dev worst-12 pairs)."""
    for c in (a, b):
        if (c, collapse) not in _G2:
            _G2[(c, collapse)] = next(iter(function_graphs(canon2_src(c), collapse_assign=collapse).values()))
    return wl_sim(_G2[(a, collapse)], _G2[(b, collapse)])


def register():
    try:
        from calibration_harness import DET, tok3
    except ImportError:
        return
    DET['dfg_wl_canon2'] = dfg_v2
    DET['dfg_wl_canon2c'] = lambda a, b: dfg_v2(a, b, True)      # ablation: + assignment collapsing
    DET['tok3n_canon2'] = lambda a, b: tok3(canon2_src(a), canon2_src(b), True)


register()
