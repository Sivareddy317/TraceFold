"""AST canonicalizer: deterministic pre-pass applied BEFORE graph extraction (or tokenization).
Maps equivalent syntactic idioms to one canonical form. Canonical form need not be executable-equivalent
for non-numeric truthiness; it only has to be the same for both sides of a comparison.
Rules: (1) range-for -> counter while, (2) x += e -> x = x + e, (3) a > b -> b < a, a >= b -> b <= a,
(4) `x != 0` -> `x`, `x == 0` -> `not x` in conditions, (5) early-return else/elif chains -> sequential ifs."""
import ast
import copy


def _lists(tree, fix):
    for node in ast.walk(tree):
        for f in ('body', 'orelse', 'finalbody'):
            seq = getattr(node, f, None)
            if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                setattr(node, f, fix(seq))


def _flatten_if(seq):
    out = []
    for s in seq:
        out.append(s)
        if isinstance(s, ast.If) and s.orelse and isinstance(s.body[-1], (ast.Return, ast.Raise)):
            rest, s.orelse = s.orelse, []
            out.extend(_flatten_if(rest))
    return out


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


class _Canon(ast.NodeTransformer):
    def visit_Compare(self, n):
        self.generic_visit(n)
        if len(n.ops) == 1 and isinstance(n.ops[0], (ast.Gt, ast.GtE)):
            op = ast.Lt() if isinstance(n.ops[0], ast.Gt) else ast.LtE()
            return ast.Compare(n.comparators[0], [op], [n.left])
        return n

    def visit_AugAssign(self, n):
        self.generic_visit(n)
        if isinstance(n.target, ast.Name):
            return ast.Assign([ast.Name(n.target.id, ast.Store())],
                              ast.BinOp(ast.Name(n.target.id, ast.Load()), n.op, n.value))
        return n

    def _cond(self, n):
        self.generic_visit(n)
        t = n.test
        if (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.left, ast.Name)
                and isinstance(t.comparators[0], ast.Constant) and type(t.comparators[0].value) is int
                and t.comparators[0].value == 0):
            if isinstance(t.ops[0], ast.NotEq):
                n.test = t.left
            elif isinstance(t.ops[0], ast.Eq):
                n.test = ast.UnaryOp(ast.Not(), t.left)
        return n
    visit_If = visit_While = visit_IfExp = _cond


def canonicalize(fn):
    """Return a canonicalized deep copy of a FunctionDef."""
    t = copy.deepcopy(fn)
    _lists(t, _for_to_while)
    t = _Canon().visit(t)
    _lists(t, _flatten_if)
    return ast.fix_missing_locations(t)


_CC = {}


def canon_src(code):
    """Source string of a single-function module -> canonicalized source string (cached)."""
    if code not in _CC:
        fn = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)][0]
        _CC[code] = ast.unparse(canonicalize(fn)) + '\n'
    return _CC[code]
