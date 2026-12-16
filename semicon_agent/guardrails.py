"""Deterministic pre-flight and post-flight checks. The LLM cannot override these."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schemas import OXIDATION, Candidate


@dataclass
class GuardResult:
    ok: bool = True
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.violations.append(msg)


def _norm(name: str) -> str:
    return re.sub(r"[\s_\-]", "", name).lower()


def _tokens(text: str) -> list[str]:
    return [_norm(t) for t in re.split(r"[+,;/&]|\band\b", text) if t.strip()]


def precursor_index(cfg) -> dict[str, dict]:
    """normalized precursor name -> record (with its metal)."""
    out = {}
    for metal, recs in cfg.precursors.items():
        for rec in recs:
            out[_norm(rec["name"])] = {**rec, "metal": metal}
    return out


def check_precursors(cand: Candidate, cfg) -> GuardResult:
    res = GuardResult()
    banned = {_norm(b) for b in cfg.guardrails.banned_precursors}
    index = precursor_index(cfg)
    covered = set()
    for raw in cand.precursors + [cand.co_reactant]:
        for tok in _tokens(raw):
            if tok in banned:
                res.fail(f"banned precursor: {raw}")
                continue
            rec = index.get(tok)
            if rec is None:
                if tok not in ("h2o", "o3", "o2", "n2o"):
                    res.fail(f"precursor '{raw}' is not in the qualified precursor table")
                continue
            covered.add(rec["metal"])
            if "pyrophoric" in rec["hazards"] and not cfg.guardrails.allow_pyrophoric:
                res.fail(f"{rec['name']} is pyrophoric and site policy disallows pyrophorics")
            lo, hi = rec["ald_window_k"]
            if not lo <= cand.deposition_temp_k <= hi:
                res.warnings.append(
                    f"{rec['name']}: deposition {cand.deposition_temp_k:.0f} K outside ALD window {lo}-{hi} K")
            if cand.co_reactant not in rec["co_reactants"]:
                res.warnings.append(f"{rec['name']} not qualified with co-reactant {cand.co_reactant}")
    missing = set(cand.metals) - covered
    if missing:
        res.fail(f"no precursor supplies {sorted(missing)}")
    return res


def check_thermal(cand: Candidate, cfg) -> GuardResult:
    res = GuardResult()
    budget = float(cfg.guardrails.thermal_budget_k)
    if cand.deposition_temp_k > budget:
        res.fail(f"deposition {cand.deposition_temp_k:.1f} K exceeds thermal budget {budget:.1f} K")
    if cand.anneal_temp_k > budget:
        res.fail(f"anneal {cand.anneal_temp_k:.1f} K exceeds thermal budget {budget:.1f} K")
    return res


def check_design_space(cand: Candidate, cfg) -> GuardResult:
    res = GuardResult()
    ds = cfg.design_space
    if cand.host not in ds.hosts:
        res.fail(f"host {cand.host} outside design space")
    if cand.dopant not in ds.dopants:
        res.fail(f"dopant {cand.dopant} outside design space")
    if cand.dopant != "none" and cand.dopant_fraction not in ds.fractions:
        res.fail(f"fraction {cand.dopant_fraction} outside design space")
    if cand.dopant != "none" and cand.dopant_fraction == 0.0:
        res.fail("dopant given with zero fraction")
    if cand.phase not in ds.phases:
        res.fail(f"phase {cand.phase} outside design space")
    for el in cand.metals:
        if el not in OXIDATION:
            res.fail(f"no oxidation state known for {el}")
    return res


def check_budget(core_hours_used: float, cfg) -> GuardResult:
    res = GuardResult()
    if core_hours_used >= cfg.guardrails.max_core_hours:
        res.fail(f"core-hour budget exhausted ({core_hours_used:.1f}/{cfg.guardrails.max_core_hours})")
    return res


def preflight(cand: Candidate, cfg, core_hours_used: float = 0.0) -> GuardResult:
    total = GuardResult()
    for part in (check_design_space(cand, cfg), check_precursors(cand, cfg),
                 check_thermal(cand, cfg), check_budget(core_hours_used, cfg)):
        total.violations += part.violations
        total.warnings += part.warnings
        total.ok = total.ok and part.ok
    return total


def net_charge(symbols: list[str]) -> float:
    return float(sum(OXIDATION[s] for s in symbols))


def postflight_structure(symbols: list[str]) -> GuardResult:
    res = GuardResult()
    q = net_charge(symbols)
    if abs(q) > 1e-6:
        res.fail(f"structure not charge neutral (formal charge {q:+.1f})")
    return res
