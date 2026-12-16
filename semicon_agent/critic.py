"""The skeptical critic. Deterministic spec checks decide; an optional LLM review can only veto."""
from __future__ import annotations

import json
from pathlib import Path

from .schemas import CandidateResult


def low_errors(cfg) -> dict:
    """Calibrated low-tier error (|low - high|) per property; defaults until calibration has run."""
    err = dict(cfg.planner.default_low_error)
    path = Path(cfg.workdir) / "validation.json"
    if path.exists():
        cal = json.loads(path.read_text()).get("calibration", {})
        for k, v in cal.get("low_tier_error", {}).items():
            if v is not None:
                err[k] = max(float(v), 1e-3)
    return err


def evaluate_specs(m: dict, cfg, low_err: dict | None = None) -> dict[str, str]:
    """Spec status per property. A low-fidelity result can fail a spec (if it misses by more than the
    calibrated low-tier error) but can never pass one: passing needs the high tier."""
    if m.get("_fidelity") == "low":
        return _evaluate_low(m, cfg, low_err or dict(cfg.planner.default_low_error))
    s = cfg.specs
    out: dict[str, str] = {}

    gap = m.get("band_gap_ev")
    if gap is None:
        out["band_gap"] = "unverified"
    elif cfg.qe.gap_correction == "none":
        # PBE is a lower bound: pass only if it already clears the spec
        if gap >= s.min_band_gap_ev:
            out["band_gap"] = "pass"
        elif gap + float(cfg.qe.pbe_max_underestimate_ev) < s.min_band_gap_ev:
            out["band_gap"] = "fail"
        else:
            out["band_gap"] = "unverified"
    else:
        out["band_gap"] = "pass" if gap >= s.min_band_gap_ev else "fail"

    k = m.get("k")
    if k is None:
        out["k"] = "unverified"
    elif m.get("unstable_modes_cm1"):
        out["k"] = "unverified"            # eps0 of a dynamically unstable phase is not physical
    else:
        out["k"] = "pass" if k >= s.min_k else "fail"

    eh = m.get("e_hull_ev")
    out["e_hull"] = "unverified" if eh is None else ("pass" if eh <= s.max_e_hull_ev else "fail")

    d = m.get("diffusivity_cm2_s")
    if d is None:
        out["diffusivity"] = "unverified"
    else:
        lo, hi = m.get("diffusivity_interval_cm2_s", [d, d])
        if hi <= s.max_diffusivity_cm2_s:
            out["diffusivity"] = "pass"
        elif lo > s.max_diffusivity_cm2_s:
            out["diffusivity"] = "fail"
        else:
            out["diffusivity"] = "unverified"   # prediction interval straddles the spec

    if s.get("min_cbo_ev") is not None:
        c = m.get("cbo_ev")
        out["cbo"] = "unverified" if c is None else ("pass" if c >= s.min_cbo_ev else "fail")
    return out


def _evaluate_low(m, cfg, err) -> dict[str, str]:
    s = cfg.specs
    out = {"band_gap": "unverified", "k": "unverified", "e_hull": "unverified", "diffusivity": "unverified"}
    gap = m.get("band_gap_ev")
    if gap is not None:
        margin = err.get("band_gap_ev", 0.3)
        if cfg.qe.gap_correction == "none":
            margin += float(cfg.qe.pbe_max_underestimate_ev)
        if gap + margin < s.min_band_gap_ev:
            out["band_gap"] = "fail"
    k = m.get("k")
    if k is not None and not m.get("unstable_modes_cm1") and k + err.get("k", 3.0) < s.min_k:
        out["k"] = "fail"
    if s.get("min_cbo_ev") is not None:
        out["cbo"] = "unverified"
    return out


def approved(res: CandidateResult, cfg) -> bool:
    if res.metrics.get("_fidelity") == "low":
        return False
    if any(v == "fail" for v in res.specs.values()):
        return False
    return all(res.specs.get(r) == "pass" for r in cfg.specs.required)


def summarize(res: CandidateResult) -> str:
    m = res.metrics
    parts = [f"{res.candidate.chem_key}:"]
    for key, label, fmt in (("band_gap_ev", "gap", "{:.2f} eV"), ("k", "k", "{:.1f}"),
                            ("e_hull_ev", "E_hull", "{:.3f} eV/at"), ("diffusivity_cm2_s", "D", "{:.1e} cm2/s")):
        if m.get(key) is not None:
            parts.append(f"{label}={fmt.format(m[key])}")
    bad = [f"{k} {v}" for k, v in res.specs.items() if v != "pass"]
    if bad:
        parts.append("[" + ", ".join(bad) + "]")
    errs = [f"{s.stage}: {s.detail[:120]}" for s in res.stages if s.status in ("error", "skipped") and s.detail]
    if errs:
        parts.append("stages: " + "; ".join(errs))
    return " ".join(parts + res.notes[:2])


def review(results: list[CandidateResult], cfg, llm=None) -> tuple[list[CandidateResult], str]:
    passing = []
    lines = []
    for r in results:
        r.approved_by_critic = approved(r, cfg)
        lines.append(("PASS " if r.approved_by_critic else "REJECT ") + summarize(r))
        if r.approved_by_critic:
            passing.append(r)
    if passing and llm is not None and llm.enabled:
        passing = _llm_veto(passing, cfg, llm, lines)
    return passing, "\n".join(lines)


def _llm_veto(passing, cfg, llm, lines):
    schema = {"type": "object", "additionalProperties": False, "required": ["reviews"],
              "properties": {"reviews": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["key", "block", "concerns"],
                  "properties": {"key": {"type": "string"}, "block": {"type": "boolean"},
                                 "concerns": {"type": "array", "items": {"type": "string"}}}}}}}
    payload = [{"key": r.candidate.key, "metrics": {k: v for k, v in r.metrics.items() if k != "md"},
                "notes": r.notes} for r in passing]
    system = ("You are a skeptical semiconductor process reviewer. Look for reasons a candidate gate "
              "dielectric would fail in a fab that the numbers might hide: interface reactions with Si, "
              "crystallization during anneal, dopant segregation, precursor incompatibility, leakage. "
              "Block only with a concrete physical reason.")
    try:
        out = llm.chat_json(system, json.dumps({"specs": dict(cfg.specs), "candidates": payload}, default=float),
                            schema, model=cfg.llm.critic_model or cfg.llm.model)
    except Exception as err:     # the review is advisory; never let it crash the loop
        lines.append(f"(LLM critic unavailable: {err})")
        return passing
    verdict = {r["key"]: r for r in out.get("reviews", [])}
    kept = []
    for r in passing:
        v = verdict.get(r.candidate.key)
        if v:
            r.notes += [f"critic: {c}" for c in v["concerns"]]
        if v and v["block"]:
            r.approved_by_critic = False
            lines.append(f"VETO {r.candidate.key}: {'; '.join(v['concerns'])}")
        else:
            kept.append(r)
    return kept
