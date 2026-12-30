"""Identifier-Normalized Token 3-Gram Jaccard Similarity Baseline."""

from __future__ import annotations

import io
import keyword
import textwrap
import tokenize

_SKIP_TOKENS = {
    tokenize.NEWLINE,
    tokenize.NL,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
    tokenize.COMMENT,
    tokenize.ENCODING,
}


def normalized_tokens(code: str) -> list[str]:
    """Tokenize Python source while replacing non-keyword identifiers with ID."""
    toks: list[str] = []
    reader = io.StringIO(textwrap.dedent(code)).readline
    for tok in tokenize.generate_tokens(reader):
        if tok.type in _SKIP_TOKENS:
            continue
        if tok.type == tokenize.NAME:
            toks.append(tok.string if keyword.iskeyword(tok.string) else "ID")
        elif tok.type == tokenize.NUMBER:
            toks.append("NUM")
        elif tok.type == tokenize.STRING:
            toks.append("STR")
        else:
            toks.append(tok.string)
    return toks


def tok3_jaccard(code_a: str, code_b: str) -> float:
    """Jaccard similarity over normalized token 3-grams."""
    ta = normalized_tokens(code_a)
    tb = normalized_tokens(code_b)
    if len(ta) < 3 or len(tb) < 3:
        sa, sb = set(ta), set(tb)
    else:
        sa = {tuple(ta[i : i + 3]) for i in range(len(ta) - 2)}
        sb = {tuple(tb[i : i + 3]) for i in range(len(tb) - 2)}
    union = sa | sb
    return round(len(sa & sb) / len(union), 4) if union else 0.0
