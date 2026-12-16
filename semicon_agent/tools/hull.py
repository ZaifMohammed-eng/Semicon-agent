"""Energy above the hull of reference phases computed with the SAME engine settings.

min_w  sum_j w_j E_j   s.t.  sum_j w_j x_j = x_candidate,  w >= 0      (per-atom energies, atom fractions)
E_hull = E_candidate - min.  Only meaningful when every reference is computed with the same
pseudopotentials, cutoffs and k-spacing as the candidate (the engine signature).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import linprog


def fractions(symbols) -> dict[str, float]:
    c = Counter(symbols)
    n = sum(c.values())
    return {k: v / n for k, v in c.items()}


def e_above_hull(cand_symbols, cand_e_per_atom: float, refs: list[tuple[dict, float]]) -> dict:
    """refs: list of (composition fractions, energy per atom)."""
    x = fractions(cand_symbols)
    elements = sorted(set(x) | {e for comp, _ in refs for e in comp})
    A = np.array([[comp.get(e, 0.0) for comp, _ in refs] for e in elements])
    b = np.array([x.get(e, 0.0) for e in elements])
    c = np.array([e for _, e in refs])
    res = linprog(c, A_eq=A, b_eq=b, bounds=[(0, None)] * len(refs), method="highs")
    if not res.success:
        return {"ok": False, "reason": "candidate composition is outside the span of the references"}
    return {"ok": True, "e_hull_ev": float(cand_e_per_atom - res.fun),
            "decomposition": {i: float(w) for i, w in enumerate(res.x) if w > 1e-8}}
