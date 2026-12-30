"""Deterministic 5-Rule Python AST Canonicalizer (TraceFold v1)."""

from __future__ import annotations

import ast
import copy
import textwrap

_CMP_FLIP = {
    ast.Gt: ast.Lt,
    ast.GtE: ast.LtE,
}


def strip_docstrings_and_annotations(tree: ast.AST) -> ast.AST:
    """Remove module/class/function docstrings and parameter/return type hints."""
    tree = copy.deepcopy(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body.pop(0)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.returns = None
            for arg in (
                node.args.posonlyargs
                + node.args.args
                + node.args.kwonlyargs
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                arg.annotation = None
    return tree


def _has_continue_in_current_loop(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, ast.Continue):
            return True
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt) and _has_continue_in_current_loop([child]):
                return True
    return False


def _is_zero_int(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == 0


def _normalize_truthiness(test: ast.expr) -> ast.expr:
    """R4: Normalize explicit zero comparisons (x != 0 -> x, x == 0 -> not x)."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        left, right = test.left, test.comparators[0]
        if isinstance(op, ast.NotEq):
            if _is_zero_int(right):
                return left
            if _is_zero_int(left):
                return right
        elif isinstance(op, ast.Eq):
            if _is_zero_int(right):
                return ast.UnaryOp(op=ast.Not(), operand=left)
            if _is_zero_int(left):
                return ast.UnaryOp(op=ast.Not(), operand=right)
    return test


class CanonicalizerV1(ast.NodeTransformer):
    """Applies the 5 semantics-preserving normalization rules R1-R5."""

    def _transform_block(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            res = self.visit(stmt)
            if res is None:
                continue
            if isinstance(res, list):
                out.extend(res)
            else:
                out.append(res)
        return out

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._transform_block(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.body = self._transform_block(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        node.body = self._transform_block(node.body)
        return node

    def visit_For(self, node: ast.For):
        node.body = self._transform_block(node.body)
        node.orelse = self._transform_block(node.orelse)
        # R1: Range-for lowering into explicit while loop
        if (
            isinstance(node.target, ast.Name)
            and not node.orelse
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
            and not node.iter.keywords
            and len(node.iter.args) in (1, 2)
            and not _has_continue_in_current_loop(node.body)
        ):
            if len(node.iter.args) == 1:
                start_expr: ast.expr = ast.Constant(value=0)
                stop_expr = node.iter.args[0]
            else:
                start_expr = node.iter.args[0]
                stop_expr = node.iter.args[1]

            var_name = node.target.id
            init_stmt = ast.Assign(
                targets=[ast.Name(id=var_name, ctx=ast.Store())],
                value=copy.deepcopy(start_expr),
            )
            step_stmt = ast.Assign(
                targets=[ast.Name(id=var_name, ctx=ast.Store())],
                value=ast.BinOp(
                    left=ast.Name(id=var_name, ctx=ast.Load()),
                    op=ast.Add(),
                    right=ast.Constant(value=1),
                ),
            )
            while_stmt = ast.While(
                test=ast.Compare(
                    left=ast.Name(id=var_name, ctx=ast.Load()),
                    ops=[ast.Lt()],
                    comparators=[copy.deepcopy(stop_expr)],
                ),
                body=node.body + [step_stmt],
                orelse=[],
            )
            return [init_stmt, while_stmt]
        return node

    def visit_While(self, node: ast.While) -> ast.While:
        node.test = _normalize_truthiness(self.visit(node.test))
        node.body = self._transform_block(node.body)
        node.orelse = self._transform_block(node.orelse)
        return node

    def visit_If(self, node: ast.If):
        node.test = _normalize_truthiness(self.visit(node.test))
        node.body = self._transform_block(node.body)
        node.orelse = self._transform_block(node.orelse)
        # R5: Early-return else/elif flattening
        if node.orelse and node.body and isinstance(node.body[-1], (ast.Return, ast.Raise)):
            hoisted = node.orelse
            node.orelse = []
            return [node] + hoisted
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.IfExp:
        node.test = _normalize_truthiness(self.visit(node.test))
        node.body = self.visit(node.body)
        node.orelse = self.visit(node.orelse)
        return node

    def visit_AugAssign(self, node: ast.AugAssign):
        node.value = self.visit(node.value)
        # R2: Augmented assignment expansion (x += y -> x = x + y)
        if isinstance(node.target, ast.Name):
            return ast.Assign(
                targets=[ast.Name(id=node.target.id, ctx=ast.Store())],
                value=ast.BinOp(
                    left=ast.Name(id=node.target.id, ctx=ast.Load()),
                    op=node.op,
                    right=node.value,
                ),
            )
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.Compare:
        node.left = self.visit(node.left)
        node.comparators = [self.visit(c) for c in node.comparators]
        # R3: Comparison direction normalization (> -> <, >= -> <=)
        if len(node.ops) == 1 and len(node.comparators) == 1:
            op_type = type(node.ops[0])
            if op_type in _CMP_FLIP:
                new_left = node.comparators[0]
                new_comp = node.left
                node.left = new_left
                node.comparators = [new_comp]
                node.ops = [_CMP_FLIP[op_type]()]
        return node


def canonicalize_python(code: str, apply_v1: bool = True) -> str:
    """Parse Python source, strip docstrings/type hints, optionally apply R1-R5, and unparse."""
    tree = ast.parse(textwrap.dedent(code))
    tree = strip_docstrings_and_annotations(tree)
    if apply_v1:
        tree = CanonicalizerV1().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)
