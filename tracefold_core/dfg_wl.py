"""Intra-Procedural Data-Flow Graph Extractor & Direction-Aware WL Kernel."""

from __future__ import annotations

import ast
import builtins
import hashlib
import math
import textwrap
from collections import Counter, defaultdict


class IntraDFGExtractor(ast.NodeVisitor):
    """Builds a variable-erased semantic Data-Flow & Control-Dependency Graph."""

    def __init__(self, control_deps: bool = True):
        self.control_deps = control_deps
        self.nodes: dict[int, str] = {}
        self.edges: set[tuple[int, int, str]] = set()
        self._ids: dict[tuple[int, str], int] = {}
        self.scopes: list[dict[str, set[int]]] = [defaultdict(set)]
        self.ctrl_stack: list[int] = []

    def _node(self, ast_obj: ast.AST, label: str) -> int:
        key = (id(ast_obj), label)
        if key not in self._ids:
            nid = len(self.nodes)
            self.nodes[nid] = label
            self._ids[key] = nid
            if self.ctrl_stack and self.control_deps:
                self.edges.add((self.ctrl_stack[-1], nid, "ctrl"))
        return self._ids[key]

    def _fresh_node(self, label: str) -> int:
        nid = len(self.nodes)
        self.nodes[nid] = label
        if self.ctrl_stack and self.control_deps:
            self.edges.add((self.ctrl_stack[-1], nid, "ctrl"))
        return nid

    def _read_var(self, name: str) -> set[int]:
        for scope in reversed(self.scopes):
            if name in scope:
                return set(scope[name])
        return set()

    def _write_var(self, name: str, defs: set[int], weak: bool = False) -> None:
        cur = self.scopes[-1]
        if weak and name in cur:
            cur[name] |= set(defs)
        else:
            cur[name] = set(defs)

    def _eval(self, expr: ast.AST | None) -> set[int]:
        if expr is None:
            return set()
        if isinstance(expr, ast.Name):
            return self._read_var(expr.id)
        if isinstance(expr, ast.Constant):
            tname = type(expr.value).__name__
            return {self._node(expr, f"CONST:{tname}")}
        if isinstance(expr, ast.BinOp):
            nid = self._node(expr, f"BINOP:{type(expr.op).__name__}")
            for src in self._eval(expr.left) | self._eval(expr.right):
                self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, ast.UnaryOp):
            nid = self._node(expr, f"UNARY:{type(expr.op).__name__}")
            for src in self._eval(expr.operand):
                self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, ast.BoolOp):
            nid = self._node(expr, f"BOOL:{type(expr.op).__name__}")
            for val in expr.values:
                for src in self._eval(val):
                    self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, ast.Compare):
            ops = "_".join(type(o).__name__ for o in expr.ops)
            nid = self._node(expr, f"COMPARE:{ops}")
            srcs = self._eval(expr.left)
            for c in expr.comparators:
                srcs |= self._eval(c)
            for src in srcs:
                self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Name) and hasattr(builtins, expr.func.id):
                lbl = f"CALL:{expr.func.id}"
            elif isinstance(expr.func, ast.Attribute):
                lbl = f"METHOD:{expr.func.attr}"
            else:
                lbl = "CALL"
            nid = self._node(expr, lbl)
            srcs = set()
            if isinstance(expr.func, ast.Attribute):
                base_srcs = self._eval(expr.func.value)
                srcs |= base_srcs
                if isinstance(expr.func.value, ast.Name):
                    self._write_var(expr.func.value.id, {nid}, weak=True)
            for a in expr.args:
                srcs |= self._eval(a)
            for kw in expr.keywords:
                srcs |= self._eval(kw.value)
            for src in srcs:
                self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, ast.Subscript):
            nid = self._node(expr, "SUBSCRIPT")
            for src in self._eval(expr.value) | self._eval(expr.slice):
                self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, ast.Attribute):
            nid = self._node(expr, f"ATTR:{expr.attr}")
            for src in self._eval(expr.value):
                self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            nid = self._node(expr, type(expr).__name__.upper())
            for elt in expr.elts:
                for src in self._eval(elt):
                    self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, ast.Dict):
            nid = self._node(expr, "DICT")
            for k, v in zip(expr.keys, expr.values):
                for src in self._eval(k) | self._eval(v):
                    self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, ast.IfExp):
            nid = self._node(expr, "IFEXP")
            for src in self._eval(expr.test) | self._eval(expr.body) | self._eval(expr.orelse):
                self.edges.add((src, nid, "data"))
            return {nid}
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            nid = self._node(expr, type(expr).__name__.upper())
            self.scopes.append(defaultdict(set))
            for gen in expr.generators:
                it_srcs = self._eval(gen.iter)
                self._bind_target(gen.target, it_srcs)
                for cond in gen.ifs:
                    for src in self._eval(cond):
                        self.edges.add((src, nid, "data"))
            for src in self._eval(expr.elt):
                self.edges.add((src, nid, "data"))
            self.scopes.pop()
            return {nid}
        nid = self._node(expr, type(expr).__name__.upper())
        return {nid}

    def _bind_target(self, target: ast.AST, srcs: set[int]) -> None:
        if isinstance(target, ast.Name):
            self._write_var(target.id, srcs)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._bind_target(elt, srcs)
        elif isinstance(target, ast.Subscript):
            nid = self._node(target, "STORE_SUBSCR")
            for s in srcs | self._eval(target.value) | self._eval(target.slice):
                self.edges.add((s, nid, "data"))
            if isinstance(target.value, ast.Name):
                self._write_var(target.value.id, {nid}, weak=True)
        elif isinstance(target, ast.Attribute):
            nid = self._node(target, f"STORE_ATTR:{target.attr}")
            for s in srcs | self._eval(target.value):
                self.edges.add((s, nid, "data"))
            if isinstance(target.value, ast.Name):
                self._write_var(target.value.id, {nid}, weak=True)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            pid = self._node(arg, "PARAM")
            self._write_var(arg.arg, {pid})
        if node.args.vararg:
            pid = self._node(node.args.vararg, "VARARG")
            self._write_var(node.args.vararg.arg, {pid})
        if node.args.kwarg:
            pid = self._node(node.args.kwarg, "KWARG")
            self._write_var(node.args.kwarg.arg, {pid})
        for stmt in node.body:
            self.visit(stmt)

    def visit_Assign(self, node: ast.Assign) -> None:
        rhs = self._eval(node.value)
        aid = self._node(node, "ASSIGN")
        for s in rhs:
            self.edges.add((s, aid, "data"))
        for tgt in node.targets:
            self._bind_target(tgt, {aid})

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            rhs = self._eval(node.value)
            aid = self._node(node, "ASSIGN")
            for s in rhs:
                self.edges.add((s, aid, "data"))
            self._bind_target(node.target, {aid})

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        rhs = self._eval(node.value)
        lhs = self._eval(node.target)
        bid = self._node(node, f"BINOP:{type(node.op).__name__}")
        for s in lhs | rhs:
            self.edges.add((s, bid, "data"))
        aid = self._fresh_node("ASSIGN")
        self.edges.add((bid, aid, "data"))
        self._bind_target(node.target, {aid})

    def visit_Return(self, node: ast.Return) -> None:
        rid = self._node(node, "RETURN")
        for s in self._eval(node.value):
            self.edges.add((s, rid, "data"))

    def visit_Expr(self, node: ast.Expr) -> None:
        self._eval(node.value)

    def visit_If(self, node: ast.If) -> None:
        if_id = self._node(node, "IF")
        for s in self._eval(node.test):
            self.edges.add((s, if_id, "data"))
        snap = {k: set(v) for k, v in self.scopes[-1].items()}
        self.ctrl_stack.append(if_id)
        for st_item in node.body:
            self.visit(st_item)
        body_scope = {k: set(v) for k, v in self.scopes[-1].items()}
        self.scopes[-1] = defaultdict(set, {k: set(v) for k, v in snap.items()})
        for st_item in node.orelse:
            self.visit(st_item)
        else_scope = self.scopes[-1]
        self.ctrl_stack.pop()
        merged: dict[str, set[int]] = defaultdict(set)
        for k in set(body_scope.keys()) | set(else_scope.keys()):
            merged[k] = body_scope.get(k, set()) | else_scope.get(k, set())
        self.scopes[-1] = merged

    def visit_While(self, node: ast.While) -> None:
        wid = self._node(node, "WHILE")
        for _ in range(4):
            prev_edges = len(self.edges)
            for s in self._eval(node.test):
                self.edges.add((s, wid, "data"))
            self.ctrl_stack.append(wid)
            for st_item in node.body:
                self.visit(st_item)
            self.ctrl_stack.pop()
            if len(self.edges) == prev_edges:
                break

    def visit_For(self, node: ast.For) -> None:
        fid = self._node(node, "FOR")
        it_srcs = self._eval(node.iter)
        for s in it_srcs:
            self.edges.add((s, fid, "data"))
        self._bind_target(node.target, {fid})
        for _ in range(4):
            prev_edges = len(self.edges)
            self.ctrl_stack.append(fid)
            for st_item in node.body:
                self.visit(st_item)
            self.ctrl_stack.pop()
            if len(self.edges) == prev_edges:
                break


def extract_dfg(code: str, control_deps: bool = True) -> IntraDFGExtractor:
    """Extract the intra-procedural DFG for the first top-level function in code."""
    tree = ast.parse(textwrap.dedent(code))
    ext = IntraDFGExtractor(control_deps=control_deps)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            ext.visit(node)
            break
    return ext


def wl_feature_vector(ext: IntraDFGExtractor, h: int = 3) -> Counter:
    """Compute direction-aware Weisfeiler-Lehman subtree histogram up to depth h."""
    colors = dict(ext.nodes)
    out_adj: dict[int, list[int]] = defaultdict(list)
    in_adj: dict[int, list[int]] = defaultdict(list)
    for u, v, _ in ext.edges:
        out_adj[u].append(v)
        in_adj[v].append(u)

    feats: Counter = Counter()
    for _, lbl in colors.items():
        feats[(0, lbl)] += 1

    for t in range(1, h + 1):
        new_colors: dict[int, str] = {}
        for nid in colors:
            out_sig = ",".join(sorted(colors[u] for u in out_adj[nid]))
            in_sig = ",".join(sorted(colors[u] for u in in_adj[nid]))
            raw_sig = f"{colors[nid]}|>{out_sig}|<{in_sig}"
            digest = hashlib.md5(raw_sig.encode("utf-8")).hexdigest()[:12]
            new_colors[nid] = digest
            feats[(t, digest)] += 1
        colors = new_colors
    return feats


def wl_cosine_similarity(code_a: str, code_b: str, h: int = 3, control_deps: bool = True) -> float:
    """Cosine similarity between direction-aware WL feature vectors of two functions."""
    fa = wl_feature_vector(extract_dfg(code_a, control_deps=control_deps), h=h)
    fb = wl_feature_vector(extract_dfg(code_b, control_deps=control_deps), h=h)
    if not fa or not fb:
        return 0.0
    dot = sum(fa[k] * fb[k] for k in fa.keys() & fb.keys())
    na = math.sqrt(sum(v * v for v in fa.values()))
    nb = math.sqrt(sum(v * v for v in fb.values()))
    return round(dot / (na * nb), 4) if na and nb else 0.0
