"""Intra-procedural data-flow graph extractor (reference implementation).

Nodes are operations labelled by TYPE only (no identifier names), so renaming
cannot change the graph. Edges are def->use / operand->operation (+ optional
control dependence from IF/FOR/WHILE heads).
Run `python dfg_extractor.py` for the self-check.
"""
import ast
import builtins
import networkx as nx


class DFGExtractor(ast.NodeVisitor):
    def __init__(self, control_deps=True, collapse_assign=False):
        self.collapse_assign = collapse_assign   # True: `x = e` adds no node (invariant to temp variables)
        self.graph = nx.DiGraph()
        self.scopes = [{}]        # scope stack: name -> [reaching def node ids]
        self.ctrl = []            # stack of controlling IF/FOR/WHILE nodes
        self.control_deps = control_deps
        self._ids = {}            # (id(ast node), label) -> graph node id (idempotent re-visits)

    # ------------------------------------------------------------ helpers
    def _create_node(self, label, node):
        key = (id(node), label)
        if key in self._ids:
            return self._ids[key]
        nid = len(self.graph)
        self.graph.add_node(nid, label=label)
        self._ids[key] = nid
        if self.control_deps and self.ctrl:
            self.graph.add_edge(self.ctrl[-1], nid)
        return nid

    def _link(self, srcs, dst):
        for s in srcs:
            if s != dst:
                self.graph.add_edge(s, dst)

    def _lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def _define(self, name, nid, weak=False):
        old = (self._lookup(name) or []) if weak else []
        self.scopes[-1][name] = list(dict.fromkeys(old + (nid if isinstance(nid, list) else [nid])))

    def _snap(self):
        return {k: list(v) for k, v in self.scopes[-1].items()}

    @staticmethod
    def _merge(a, b):
        return {k: list(dict.fromkeys(a.get(k, []) + b.get(k, []))) for k in a.keys() | b.keys()}

    # -------------------------------------------------------- parameters
    def _params(self, a):
        groups = [(a.posonlyargs, 'PARAM'), (a.args, 'PARAM'),
                  ([a.vararg] if a.vararg else [], 'VARARG'),
                  (a.kwonlyargs, 'PARAM'),
                  ([a.kwarg] if a.kwarg else [], 'KWARG')]
        for args, label in groups:
            for arg in args:
                self._define(arg.arg, self._create_node(label, arg))

    # ------------------------------------------------------- expressions
    def visit_expr(self, node):
        """Return the graph node ids whose value flows out of this expression."""
        if node is None:
            return []
        handler = getattr(self, 'expr_' + type(node).__name__, None)
        return handler(node) if handler else self._generic_expr(node)

    def _generic_expr(self, node):
        srcs = []
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                srcs += self.visit_expr(child)
        nid = self._create_node(type(node).__name__.upper(), node)
        self._link(srcs, nid)
        return [nid]

    def _op(self, label, node, children):
        srcs = []
        for c in children:
            srcs += self.visit_expr(c)
        nid = self._create_node(label, node)
        self._link(srcs, nid)
        return [nid]

    def expr_Constant(self, n):
        return [self._create_node('CONST:' + type(n.value).__name__, n)]

    def expr_Name(self, n):
        return list(self._lookup(n.id) or [self._create_node('FREE', n)])

    def expr_BinOp(self, n):
        return self._op('BINOP:' + type(n.op).__name__, n, [n.left, n.right])

    def expr_UnaryOp(self, n):
        return self._op('UNARY:' + type(n.op).__name__, n, [n.operand])

    def expr_BoolOp(self, n):
        return self._op('BOOL:' + type(n.op).__name__, n, n.values)

    def expr_Compare(self, n):
        label = 'COMPARE:' + '-'.join(type(o).__name__ for o in n.ops)
        return self._op(label, n, [n.left] + n.comparators)

    def expr_Call(self, n):
        f = n.func
        if isinstance(f, ast.Name) and self._lookup(f.id) is None:
            label = 'CALL:' + f.id if hasattr(builtins, f.id) else 'CALL'   # keep builtin names, drop user names
            srcs = []
        else:
            label, srcs = 'CALL', self.visit_expr(f)
        for a in n.args:
            srcs += self.visit_expr(a)
        for k in n.keywords:
            srcs += self.visit_expr(k.value)
        nid = self._create_node(label, n)
        self._link(srcs, nid)
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            self._define(f.value.id, nid, weak=True)    # res.append(x) mutates res
        return [nid]

    def expr_Lambda(self, n):
        for d in n.args.defaults + [d for d in n.args.kw_defaults if d]:
            self.visit_expr(d)
        self.scopes.append({})
        self._params(n.args)
        srcs = self.visit_expr(n.body)
        self.scopes.pop()
        nid = self._create_node('LAMBDA', n)
        self._link(srcs, nid)
        return [nid]

    def expr_NamedExpr(self, n):
        return self._store(n.target, self.visit_expr(n.value))

    def _comp(self, node, elts):
        gens = node.generators
        first = self.visit_expr(gens[0].iter)            # first iter is evaluated in the enclosing scope
        self.scopes.append({})                           # comprehension scope: target does not leak
        srcs = []
        for i, g in enumerate(gens):
            it = first if i == 0 else self.visit_expr(g.iter)
            cf = self._create_node('COMP_FOR', g)
            self._link(it, cf)
            self._store(g.target, [cf])
            for cond in g.ifs:
                ci = self._create_node('COMP_IF', cond)
                self._link(self.visit_expr(cond), ci)
                srcs.append(ci)
        for e in elts:
            srcs += self.visit_expr(e)
        self.scopes.pop()
        nid = self._create_node(type(node).__name__.upper(), node)
        self._link(srcs, nid)
        return [nid]

    def expr_ListComp(self, n):      return self._comp(n, [n.elt])
    def expr_SetComp(self, n):       return self._comp(n, [n.elt])
    def expr_GeneratorExp(self, n):  return self._comp(n, [n.elt])
    def expr_DictComp(self, n):      return self._comp(n, [n.key, n.value])

    # ------------------------------------------------------------ stores
    def _store(self, t, srcs):
        """Bind target t to value sources; returns the def node ids created."""
        if isinstance(t, ast.Name):
            if self.collapse_assign and srcs:
                self._define(t.id, list(srcs))
                return list(srcs)
            nid = self._create_node('ASSIGN', t)
            self._link(srcs, nid)
            self._define(t.id, nid)
            return [nid]
        if isinstance(t, (ast.Tuple, ast.List)):
            out = []
            for e in t.elts:
                out += self._store(e, srcs)
            return out
        if isinstance(t, ast.Starred):
            return self._store(t.value, srcs)
        # Attribute / Subscript target: mutates the base object (weak update)
        label = 'STORE_ATTR' if isinstance(t, ast.Attribute) else 'STORE_SUBSCR'
        nid = self._create_node(label, t)
        extra = self.visit_expr(t.value)
        if isinstance(t, ast.Subscript):
            extra += self.visit_expr(t.slice)
        self._link(list(srcs) + extra, nid)
        base = t.value
        while isinstance(base, (ast.Attribute, ast.Subscript)):
            base = base.value
        if isinstance(base, ast.Name):
            self._define(base.id, nid, weak=True)
        return [nid]

    def _read_target(self, t):
        if isinstance(t, ast.Name):
            return list(self._lookup(t.id) or [self._create_node('FREE', t)])
        return self.visit_expr(t)

    # -------------------------------------------------------- statements
    def visit_Assign(self, n):
        srcs = self.visit_expr(n.value)
        for t in n.targets:
            self._store(t, srcs)

    def visit_AnnAssign(self, n):
        if n.value is not None:
            self._store(n.target, self.visit_expr(n.value))

    def visit_AugAssign(self, n):
        # same label as BinOp so `x += 1` and `x = x + 1` give identical graphs
        op = self._create_node('BINOP:' + type(n.op).__name__, n)
        self._link(self.visit_expr(n.value) + self._read_target(n.target), op)
        self._store(n.target, [op])

    def visit_Expr(self, n):
        self.visit_expr(n.value)

    def visit_Return(self, n):
        nid = self._create_node('RETURN', n)
        self._link(self.visit_expr(n.value), nid)

    def _sink(self, n):                       # Raise / Assert: consume values, define nothing
        srcs = []
        for c in ast.iter_child_nodes(n):
            if isinstance(c, ast.expr):
                srcs += self.visit_expr(c)
        self._link(srcs, self._create_node(type(n).__name__.upper(), n))
    visit_Raise = visit_Assert = _sink

    def visit_If(self, n):
        head = self._create_node('IF', n)
        self._link(self.visit_expr(n.test), head)
        pre = self._snap()
        self.ctrl.append(head)
        for s in n.body:
            self.visit(s)
        after_body = self._snap()
        self.scopes[-1] = {k: list(v) for k, v in pre.items()}
        for s in n.orelse:
            self.visit(s)
        self.ctrl.pop()
        self.scopes[-1] = self._merge(after_body, self._snap())   # no else -> merges with pre

    def _loop(self, n, head, bind):
        """Fixpoint over the back edge: defs at loop end reach uses at loop head."""
        pre = self._snap()
        self.ctrl.append(head)
        for _ in range(8):                                        # bound; converges in 2-3 passes
            edges = self.graph.number_of_edges()
            bind()
            for s in n.body:
                self.visit(s)
            self.scopes[-1] = self._merge(pre, self._snap())      # 0..k iterations
            if self.graph.number_of_edges() == edges:
                break
        self.ctrl.pop()
        for s in n.orelse:
            self.visit(s)

    def visit_For(self, n):
        head = self._create_node('FOR', n)
        self._link(self.visit_expr(n.iter), head)
        self._loop(n, head, lambda: self._store(n.target, [head]))
    visit_AsyncFor = visit_For

    def visit_While(self, n):
        head = self._create_node('WHILE', n)
        self._loop(n, head, lambda: self._link(self.visit_expr(n.test), head))

    def visit_With(self, n):
        for it in n.items:
            srcs = self.visit_expr(it.context_expr)
            if it.optional_vars is not None:
                self._store(it.optional_vars, srcs)
        for s in n.body:
            self.visit(s)
    visit_AsyncWith = visit_With

    def visit_Try(self, n):
        pre = self._snap()
        for s in n.body:
            self.visit(s)
        state = self._merge(pre, self._snap())
        for h in n.handlers:
            self.scopes[-1] = {k: list(v) for k, v in state.items()}
            if h.name:
                self._define(h.name, self._create_node('EXC', h))
            for s in h.body:
                self.visit(s)
            state = self._merge(state, self._snap())
        self.scopes[-1] = state
        for s in n.orelse + n.finalbody:
            self.visit(s)
    visit_TryStar = visit_Try

    def visit_Import(self, n):
        for a in n.names:
            self._define((a.asname or a.name).split('.')[0], self._create_node('IMPORT', a))

    def visit_ImportFrom(self, n):
        for a in n.names:
            if a.name != '*':
                self._define(a.asname or a.name, self._create_node('IMPORT', a))

    def visit_FunctionDef(self, n):
        for d in n.args.defaults + [d for d in n.args.kw_defaults if d]:
            self.visit_expr(d)                                    # defaults live in the enclosing scope
        fn = self._create_node('FUNCDEF', n)
        self.scopes.append({})                                    # scope push: no bleed between functions
        saved, self.ctrl = self.ctrl, []
        self._params(n.args)
        for s in n.body:
            self.visit(s)
        self.ctrl = saved
        self.scopes.pop()
        self._define(n.name, fn)
    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, n):
        self.scopes.append({})
        for s in n.body:
            self.visit(s)
        self.scopes.pop()
        self._define(n.name, self._create_node('CLASSDEF', n))


def function_graphs(src, control_deps=True, collapse_assign=False):
    """One graph per function (the unit the detector compares)."""
    out = {}
    for fn in ast.walk(ast.parse(src)):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ex = DFGExtractor(control_deps, collapse_assign)
            ex.scopes.append({})
            ex._params(fn.args)
            for s in fn.body:
                ex.visit(s)
            out[f'{fn.name}@{fn.lineno}'] = ex.graph
    return out


def wl(g, h=3):
    return nx.weisfeiler_lehman_graph_hash(g, node_attr='label', iterations=h)


def _labels(g):
    return [d['label'] for _, d in g.nodes(data=True)]


def demo():
    # 1. rename invariance + `x += 1` == `x = x + 1`
    a = "def f(a, b):\n    x = a + b\n    y = x * 2\n    return y\n"
    b = "def g(num1, num2):\n    result = num1 + num2\n    out = result * 2\n    return out\n"
    assert wl(next(iter(function_graphs(a).values()))) == wl(next(iter(function_graphs(b).values())))
    c = "def f(n):\n    n += 1\n    return n\n"
    d = "def f(n):\n    n = n + 1\n    return n\n"
    assert wl(next(iter(function_graphs(c).values()))) == wl(next(iter(function_graphs(d).values())))

    # 2. scope bleed: g's free `x` must not be fed by f's local x
    ex = DFGExtractor()
    ex.visit(ast.parse("def f():\n    x = 1\n    return x\ndef g():\n    return x\n"))
    G = ex.graph
    ret_g = [n for n, d in G.nodes(data=True) if d['label'] == 'RETURN'][1]
    assert not {'ASSIGN', 'CONST:int'} & {G.nodes[n]['label'] for n in nx.ancestors(G, ret_g)}

    # 3. while: loop-carried def must reach the loop test
    ex = DFGExtractor(control_deps=False)
    ex.visit(ast.parse("def f(n):\n    i = 0\n    while i < n:\n        i += 1\n    return i\n"))
    G = ex.graph
    cmp_ = next(n for n, d in G.nodes(data=True) if d['label'].startswith('COMPARE'))
    assert sum(G.nodes[p]['label'] == 'ASSIGN' for p in G.predecessors(cmp_)) == 2   # i=0 and i+=1

    # 4. comprehension keeps the def-use chain; target does not leak
    G = next(iter(function_graphs("def f(xs):\n    return [x * 2 for x in xs]\n").values()))
    p = next(n for n, d in G.nodes(data=True) if d['label'] == 'PARAM')
    r = next(n for n, d in G.nodes(data=True) if d['label'] == 'RETURN')
    assert nx.has_path(G, p, r)

    # 5. all argument kinds
    G = next(iter(function_graphs("def f(a, /, b, *c, d, **e):\n    return a\n").values()))
    assert sorted(_labels(G)).count('PARAM') == 3 and 'VARARG' in _labels(G) and 'KWARG' in _labels(G)

    # 6. mutation: res.append(x) must reach `return res`
    G = next(iter(function_graphs("def f(x):\n    res = []\n    res.append(x)\n    return res\n").values()))
    p = next(n for n, d in G.nodes(data=True) if d['label'] == 'PARAM')
    r = next(n for n, d in G.nodes(data=True) if d['label'] == 'RETURN')
    assert nx.has_path(G, p, r)
    # 7. collapse_assign: temp variable before return must not change the graph
    t1 = "def f(a):\n    r = a + 1\n    return r\n"
    t2 = "def f(a):\n    return a + 1\n"
    h = lambda src: wl(next(iter(function_graphs(src, collapse_assign=True).values())))
    assert h(t1) == h(t2)
    assert wl(next(iter(function_graphs(t1).values()))) != wl(next(iter(function_graphs(t2).values())))   # default unchanged
    print('all DFG self-checks passed')


if __name__ == '__main__':
    demo()
