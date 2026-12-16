"""Reward function for GRPO/RLVR post-training of the planner model (e.g. with Hugging Face TRL).

Accepts a JSON object, a JSON list, or {"candidates": [...]} -- the planner's real output format --
and scores each candidate with the same guardrails the agent enforces, plus physics terms taken
from properties the agent has already computed (semantic memory), never from the model's own claims.
"""
from __future__ import annotations

import json

from . import guardrails
from .schemas import Candidate


def _items(text: str) -> list[dict]:
    data = json.loads(text)
    if isinstance(data, dict) and "candidates" in data:
        data = data["candidates"]
    return data if isinstance(data, list) else [data]


def make_reward(cfg, memory=None, engine: str | None = None):
    def reward(completions, **kwargs) -> list[float]:
        scores = []
        for comp in completions:
            text = comp[0]["content"] if isinstance(comp, list) else comp
            try:
                items = _items(text)
                if not items:
                    raise ValueError("empty")
                per = []
                for it in items:
                    it.setdefault("anneal_temp_k", float(cfg.guardrails.thermal_budget_k))
                    cand = Candidate(**it)
                    g = guardrails.preflight(cand, cfg)
                    if not g.ok:
                        per.append(-1.0)
                        continue
                    s = 1.0 - 0.1 * len(g.warnings)
                    if memory is not None:
                        k = memory.get_fact(cand.chem_key, "k", engine)
                        gap = memory.get_fact(cand.chem_key, "band_gap", engine)
                        if k and k["value"] is not None:
                            s += 0.5 if k["value"] >= cfg.specs.min_k else -0.5
                        if gap and gap["value"] is not None:
                            s += 0.5 if gap["value"] >= cfg.specs.min_band_gap_ev else -0.5
                    per.append(s)
                scores.append(sum(per) / len(per))
            except Exception:
                scores.append(-1.0)
        return scores
    return reward
