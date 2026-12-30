"""Dependency-free Weisfeiler-Lehman similarity for labelled DiGraphs (direction-aware)."""
import math
from collections import Counter


def wl_features(g, h=3):
    """Histogram of (iteration, compressed label) over iterations 0..h."""
    lab = {n: str(d['label']) for n, d in g.nodes(data=True)}
    feats = Counter((0, l) for l in lab.values())
    for it in range(1, h + 1):
        new = {}
        for n in g:
            succ = ','.join(sorted(lab[s] for s in g.successors(n)))
            pred = ','.join(sorted(lab[p] for p in g.predecessors(n)))
            new[n] = f"{lab[n]}|>{succ}|<{pred}"
        # compress long signatures to stable short labels (same string -> same label across graphs)
        lab = {n: format(hash_str(v), 'x') for n, v in new.items()}
        feats.update((it, l) for l in lab.values())
    return feats


def hash_str(s):
    import hashlib
    return int(hashlib.md5(s.encode()).hexdigest()[:12], 16)


def wl_sim(g1, g2, h=3):
    """Normalized (cosine) WL kernel in [0, 1]."""
    a, b = wl_features(g1, h), wl_features(g2, h)
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0
