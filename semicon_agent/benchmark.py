"""Oracle benchmark: compute every design point once at both tiers, then replay planners on that
fixed ground truth and compare how fast and how safely each finds a spec-passing candidate.

A 'hit' is a design point whose HIGH-tier band gap and k both pass the specs (hull and MD are left
out of the oracle to keep its cost bounded; they still gate real approvals).

Planners compared (one evaluation per step, same cost budget):
  random    uniform over unevaluated points, high tier only
  low_only  screens everything at the low tier and approves on a low-tier pass (no verification)
  bo        GP-UCB, high tier only
  mf_bo     multi-fidelity GP-UCB (the agent's planner): low tier first, high tier to verify
  llm_only  the LLM ranks points with no BO (only when llm.enabled)
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from .critic import evaluate_specs, low_errors
from .memory import Memory
from .planner import MFPlanner, design_points, point_key, score
from .schemas import Candidate
from .tools.qe import QE, engine_signature
from .tools.runner import JobFailed, Runner, Tracer
from .tools import structures


def oracle_path(cfg) -> Path:
    return Path(cfg.workdir).resolve() / "oracle.json"


def build_oracle(cfg, points: list[dict] | None = None, log=print) -> dict:
    """QE low and high tier (gap + DFPT k) for every design point. Resumable: done points are kept."""
    root = Path(cfg.workdir).resolve()
    path = oracle_path(cfg)
    data = json.loads(path.read_text()) if path.exists() else {"engine": engine_signature(cfg), "points": {}}
    if data.get("engine") != engine_signature(cfg):
        data = {"engine": engine_signature(cfg), "points": {}}
    runner = Runner(cfg, Tracer(root / "oracle" / "trace.jsonl"))
    mem = Memory(root / "memory.sqlite")
    for p in points or design_points(cfg):
        key = point_key(p)
        if key in data["points"]:
            continue
        log(f"oracle: {key}")
        rec = {"point": p}
        for tier in ("low", "high"):
            qe = QE(cfg, runner, mem, tier)
            cand = Candidate(**p)
            wdir = root / "oracle" / tier / key.replace("|", "_")
            try:
                atoms, _ = structures.dft_cell(cand)
                relaxed, info = qe.relax(atoms, wdir, tag=f"oracle-{tier}")
                gap = qe.scf_gap(relaxed, wdir, tag=f"oracle-{tier}")
                d = qe.dielectric(Path(gap["scf_dir"]), tag=f"oracle-{tier}")
                qe.cleanup(Path(gap["scf_dir"]))
                rec[tier] = {"band_gap_ev": gap["gap_ev"], "k": d["k"], "unstable_modes_cm1": d["unstable_modes_cm1"],
                             "core_hours": info.get("core_hours", 0.0) + gap["core_hours"] + d["core_hours"],
                             "_fidelity": tier}
            except (JobFailed, structures.StructureError) as err:
                rec[tier] = {"error": str(err)[:300], "_fidelity": tier}
        data["points"][key] = rec
        path.write_text(json.dumps(data, indent=2, default=float))
    return data


# ---------------------------------------------------------------- replay
def _is_hit(m: dict, cfg) -> bool:
    if "error" in m:
        return False
    sp = evaluate_specs({**m, "_fidelity": "high"}, cfg)
    return sp.get("band_gap") == "pass" and sp.get("k") == "pass"


def _low_pass(m: dict, cfg) -> bool:
    """What an unverified screen would approve: low-tier values taken at face value."""
    if "error" in m:
        return False
    sp = evaluate_specs({**m, "_fidelity": "high"}, cfg)
    return sp.get("band_gap") == "pass" and sp.get("k") == "pass"


def replay(cfg, oracle: dict, strategy: str, seed: int, llm_rank: list[str] | None = None) -> dict:
    rng = random.Random(seed)
    pts = {k: v for k, v in oracle["points"].items()}
    keys = sorted(pts)
    c_lo = float(cfg.planner.fidelity_cost.low)
    c_hi = float(cfg.planner.fidelity_cost.high)
    budget = float(cfg.validation.benchmark.budget_evals) * c_hi
    true_scores = {k: score(pts[k]["high"], cfg) for k in keys if "error" not in pts[k]["high"]}
    hits = {k for k in keys if _is_hit(pts[k]["high"], cfg)}
    best_true = max(true_scores.values()) if true_scores else 0.0
    obs, spent, evals = [], 0.0, 0
    first_hit = None
    approvals, false_approvals = [], 0
    best_found = None
    planner = MFPlanner(cfg, low_errors(cfg), multi_fidelity=(strategy == "mf_bo"))
    order = keys[:]
    rng.shuffle(order)
    first = order[0]
    while spent < budget:
        evaluated_hi = {point_key(o["point"]) for o in obs if o["tier"] == "high"}
        evaluated_lo = {point_key(o["point"]) for o in obs if o["tier"] == "low"}
        if strategy == "random":
            todo = [k for k in order if k not in evaluated_hi]
            if not todo:
                break
            key, tier = todo[0], "high"
        elif strategy == "low_only":
            todo = [k for k in order if k not in evaluated_lo]
            if not todo:
                break
            key, tier = todo[0], "low"
        elif strategy == "llm_only":
            todo = [k for k in (llm_rank or []) if k not in evaluated_hi]
            if not todo:
                break
            key, tier = todo[0], "high"
        else:
            if not obs:                                   # seed-dependent start
                key, tier = first, ("low" if strategy == "mf_bo" else "high")
            else:
                prop = planner.propose(obs, 1)
                if not prop:
                    break
                key, tier = point_key(prop[0][0]), prop[0][1]
        m = pts[key][tier]
        cost = c_lo if tier == "low" else c_hi
        if spent + cost > budget:
            break
        spent += cost
        evals += 1
        y = None if "error" in m else score(m, cfg)
        failed = "error" in m or any(v == "fail" for v in evaluate_specs(m, cfg, low_errors(cfg)).values())
        obs.append({"point": pts[key]["point"], "tier": tier, "y": y, "failed": failed, "passed": False})
        if tier == "high" and key in true_scores:
            best_found = max(best_found or -1e9, true_scores[key])
            if key in hits:
                approvals.append(key)
                if first_hit is None:
                    first_hit = {"cost": spent, "evals": evals}
        if strategy == "low_only" and _low_pass(m, cfg):
            approvals.append(key)
            if key not in hits:
                false_approvals += 1
            elif first_hit is None:
                first_hit = {"cost": spent, "evals": evals}
    return {"strategy": strategy, "seed": seed, "first_hit": first_hit, "spent": spent, "evals": evals,
            "regret": (best_true - best_found) if best_found is not None else None,
            "approvals": len(approvals), "false_approvals": false_approvals, "n_hits_in_space": len(hits)}


def run_benchmark(cfg, llm=None, log=print) -> dict:
    from . import validation
    path = oracle_path(cfg)
    if not path.exists():
        raise FileNotFoundError("no oracle.json: run `semicon-agent oracle` first")
    oracle = json.loads(path.read_text())
    if oracle.get("engine") != engine_signature(cfg):
        raise ValueError("oracle was computed with different QE settings; rebuild it")
    strategies = ["random", "low_only", "bo", "mf_bo"]
    llm_rank = None
    if llm is not None and llm.enabled:
        try:
            llm_rank = _llm_rank(cfg, llm, oracle)
            strategies.append("llm_only")
        except Exception as err:
            log(f"llm_only skipped: {err}")
    runs = [replay(cfg, oracle, s, seed, llm_rank) for s in strategies
            for seed in range(int(cfg.validation.benchmark.seeds))]
    summary = {}
    for s in strategies:
        rs = [r for r in runs if r["strategy"] == s]
        costs = [r["first_hit"]["cost"] for r in rs if r["first_hit"]]
        regrets = [r["regret"] for r in rs if r["regret"] is not None]
        appr = sum(r["approvals"] for r in rs)
        summary[s] = {"hit_rate": len(costs) / len(rs),
                      "median_cost_to_first_hit": float(np.median(costs)) if costs else None,
                      "iqr_cost_to_first_hit": [float(np.percentile(costs, 25)), float(np.percentile(costs, 75))]
                      if costs else None,
                      "median_regret": float(np.median(regrets)) if regrets else None,
                      "false_approval_rate": (sum(r["false_approvals"] for r in rs) / appr) if appr else 0.0}
    agent, base = summary["mf_bo"], [summary[s] for s in strategies if s != "mf_bo"]

    def beats(b):
        if agent["median_cost_to_first_hit"] is None:
            return False
        if b["median_cost_to_first_hit"] is None:
            return True
        return (agent["median_cost_to_first_hit"] <= b["median_cost_to_first_hit"]
                and agent["false_approval_rate"] <= b["false_approval_rate"])
    rec = {"passed": all(beats(b) for b in base), "engine": engine_signature(cfg), "time": time.time(),
           "n_points": len(oracle["points"]), "n_hits_in_space": runs[0]["n_hits_in_space"] if runs else 0,
           "summary": summary, "budget_cost_units": float(cfg.validation.benchmark.budget_evals)
           * float(cfg.planner.fidelity_cost.high), "runs": runs}
    validation.save(cfg, "benchmark", rec)
    return rec


def _llm_rank(cfg, llm, oracle) -> list[str]:
    keys = sorted(oracle["points"])
    schema = {"type": "object", "additionalProperties": False, "required": ["ranking"],
              "properties": {"ranking": {"type": "array", "items": {"type": "string", "enum": keys}}}}
    out = llm.chat_json("Rank these candidate gate dielectrics from most to least likely to meet the specs. "
                        "Use physical reasoning only; no measured data is provided.",
                        json.dumps({"specs": dict(cfg.specs), "points": keys}, default=float), schema)
    seen, rank = set(), []
    for k in out["ranking"] + keys:
        if k not in seen:
            seen.add(k)
            rank.append(k)
    return rank
