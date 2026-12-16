"""Run report: a Markdown table of every evaluated candidate plus a JSON summary."""
from __future__ import annotations

import json
from pathlib import Path

from .schemas import CandidateResult


def _fmt(v, f):
    return "" if v is None else f.format(v)


def write_report(run_dir: Path, state: dict, cfg) -> Path:
    results = [CandidateResult(**r) for r in state.get("results", [])]
    s = cfg.specs
    lines = [f"# Discovery run {state['run_id']}", "",
             f"Status: **{state.get('status')}** after {state.get('iteration', 0)} iteration(s), "
             f"{state.get('core_hours', 0.0):.2f} core-hours.", "",
             f"Specs: k >= {s.min_k}, gap >= {s.min_band_gap_ev} eV ({cfg.qe.gap_correction} correction), "
             f"D(O, anneal) <= {s.max_diffusivity_cm2_s:.0e} cm2/s, E_hull <= {s.max_e_hull_ev} eV/atom. "
             f"Thermal budget {cfg.guardrails.thermal_budget_k} K.", "",
             "| Candidate | Precursors | Gap (eV) | k | E_hull (eV/at) | D_O at anneal (cm2/s) | Specs | Critic |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        m = r.metrics
        specs = ", ".join(f"{k}:{v}" for k, v in r.specs.items())
        lines.append(f"| {r.candidate.chem_key.replace('|', ' / ')} | {' + '.join(r.candidate.precursors)} / {r.candidate.co_reactant} "
                     f"| {_fmt(m.get('band_gap_ev'), '{:.2f}')} | {_fmt(m.get('k'), '{:.1f}')} "
                     f"| {_fmt(m.get('e_hull_ev'), '{:.3f}')} | {_fmt(m.get('diffusivity_cm2_s'), '{:.1e}')} "
                     f"| {specs} | {'approved' if r.approved_by_critic else 'rejected'} |")
    if state.get("blocked"):
        lines += ["", "## Blocked by guardrails", ""]
        lines += [f"- {b['candidate']['host']} {b['candidate']['dopant']}: {'; '.join(b['violations'])}"
                  for b in state["blocked"]]
    if state.get("decision"):
        d = state["decision"]
        lines += ["", f"## Engineer decision", "", f"{d['decision']} by {d['engineer']}: {d.get('notes', '')}"]
    lines += ["", "## Critic log", "", "```", state.get("feedback", ""), "```", "",
              "Every job, input hash and output hash is in trace.jsonl; per-candidate files are under candidates/."]
    out = Path(run_dir) / "report.md"
    out.write_text("\n".join(lines) + "\n")
    (Path(run_dir) / "summary.json").write_text(json.dumps(
        {k: state.get(k) for k in ("run_id", "status", "iteration", "core_hours", "decision")} |
        {"specs": dict(cfg.specs), "results": [r.model_dump() for r in results]}, indent=2, default=float))
    return out
