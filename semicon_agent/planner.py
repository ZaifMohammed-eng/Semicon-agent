"""Planner: multi-fidelity Bayesian optimization over the design space, with optional LLM priors.

The BO model picks the candidates and the fidelity tier. The LLM (when enabled) never picks
candidates: it returns a prior mean in [-1, 1] per design point plus exclusions, with reasons,
which shift the GP prior. Observations come in as plain dicts, so the same planner can be
replayed against a fixed oracle in the benchmark.

Model: GP on (x, tier) with k = k_rbf(x, x') * (1 if tier == tier' else rho); the low tier gets
observation noise equal to its calibrated error (in objective units), the high tier is near
noise-free. Acquisition: UCB at the high tier. Fidelity rule: a point is first run at the low
tier while the GP is still uncertain about it (std > promote_if_std_below x low-tier error) and
it has no low-tier result yet; otherwise it goes straight to the high tier.
"""
from __future__ import annotations

import itertools
import json

import numpy as np

from .llm import LLMClient
from .schemas import Candidate, host_metals


# ---------------------------------------------------------------- design space and features
def design_points(cfg) -> list[dict]:
    ds = cfg.design_space
    pts = []
    for host, dop, frac, phase in itertools.product(ds.hosts, ds.dopants, ds.fractions, ds.phases):
        if (dop == "none") != (frac == 0.0):
            continue
        pts.append({"host": host, "dopant": dop, "dopant_fraction": float(frac), "phase": phase})
    return pts


def point_key(p: dict) -> str:
    frac = 0.0 if p["dopant"] == "none" else float(p["dopant_fraction"])
    return f"{p['host']}|{p['dopant']}|{frac:.4f}|{p['phase']}"


def featurize(p: dict, cfg) -> np.ndarray:
    ds = cfg.design_space
    v = [float(p["host"] == h) for h in ds.hosts] + [float(p["dopant"] == d) for d in ds.dopants]
    v += [float(p["phase"] == ph) for ph in ds.phases] + [4.0 * float(p["dopant_fraction"])]
    return np.array(v)


def score(metrics: dict, cfg) -> float | None:
    """Objective: spec-normalized gap and k (capped), so neither property can buy the other."""
    s = cfg.specs
    if metrics.get("band_gap_ev") is None:
        return None
    val = min(metrics["band_gap_ev"] / s.min_band_gap_ev, 1.5)
    if metrics.get("k") is not None:
        val += min(metrics["k"] / s.min_k, 2.0)
    return float(val)


def low_error_in_score(cfg, low_err: dict) -> float:
    s = cfg.specs
    return float(low_err.get("band_gap_ev", 0.3) / s.min_band_gap_ev + low_err.get("k", 3.0) / s.min_k)


# ---------------------------------------------------------------- process recipe for a point
def choose_process(p: dict, cfg) -> dict:
    metals = list(host_metals(p["host"])) + ([p["dopant"]] if p["dopant"] != "none" else [])
    budget = float(cfg.guardrails.thermal_budget_k)
    chosen = []
    for m in metals:
        recs = [r for r in cfg.precursors.get(m, [])
                if cfg.guardrails.allow_pyrophoric or "pyrophoric" not in r["hazards"]]
        recs = recs or list(cfg.precursors.get(m, []))
        recs = sorted(recs, key=lambda r: (r["ald_window_k"][0] > budget, r["ald_window_k"][0]))
        if recs:
            chosen.append(recs[0])
    common = set.intersection(*(set(r["co_reactants"]) for r in chosen)) if chosen else {"H2O"}
    co = "H2O" if (not common or "H2O" in common) else sorted(common)[0]
    lo = max([r["ald_window_k"][0] for r in chosen] or [473.0])
    hi = min([r["ald_window_k"][1] for r in chosen] + [budget])
    t_dep = (lo + hi) / 2 if lo <= hi else min(lo, budget)
    return {"precursors": [r["name"] for r in chosen], "co_reactant": co,
            "deposition_temp_k": round(float(t_dep), 2), "anneal_temp_k": budget}


# ---------------------------------------------------------------- observations from memory
def observations_from_memory(memory, cfg) -> list[dict]:
    obs = []
    for ep in memory.episodes(limit=5000):
        if ep["outcome"] == "blocked":
            continue
        m = ep["metrics"]
        c = ep["candidate"]
        obs.append({"point": {k: c[k] for k in ("host", "dopant", "dopant_fraction", "phase")},
                    "tier": m.get("_fidelity", "high"), "y": score(m, cfg),
                    "failed": ep["outcome"] in ("fail", "error") or
                    any(v == "fail" for v in m.get("_specs", {}).values()),
                    "passed": ep["outcome"] == "pass"})
    return obs


# ---------------------------------------------------------------- the planner
class MFPlanner:
    def __init__(self, cfg, low_err: dict | None = None, multi_fidelity: bool = True, rho: float = 0.9):
        pc = cfg.planner
        self.cfg = cfg
        self.beta = float(pc.beta)
        self.length = float(pc.length_scale)
        self.rho = rho
        self.multi_fidelity = multi_fidelity
        self.low_err_score = low_error_in_score(cfg, low_err or dict(pc.default_low_error))
        self.promote = float(pc.promote_if_std_below)

    def _k(self, A, B):
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-0.5 * d2 / self.length ** 2)

    def posterior(self, obs: list[dict], pts: list[dict], priors: dict[str, float] | None = None):
        priors = priors or {}
        Xq = np.array([featurize(p, self.cfg) for p in pts])
        prior_q = np.array([priors.get(point_key(p), 0.0) for p in pts])
        data = [o for o in obs if o["y"] is not None]
        if not data:
            return prior_q, np.ones(len(pts))
        X = np.array([featurize(o["point"], self.cfg) for o in data])
        tiers = np.array([o["tier"] for o in data])
        y = np.array([o["y"] for o in data])
        prior_d = np.array([priors.get(point_key(o["point"]), 0.0) for o in data])
        mu0 = float(y.mean())
        same = (tiers[:, None] == tiers[None, :]).astype(float)
        K = self._k(X, X) * (same + (1 - same) * self.rho)
        noise = np.where(tiers == "low", self.low_err_score ** 2, 1e-4)
        K = K + np.diag(noise)
        # query at the high tier: cross-covariance scaled by rho for low-tier data
        Ks = self._k(Xq, X) * np.where(tiers == "high", 1.0, self.rho)[None, :]
        L = np.linalg.cholesky(K + 1e-9 * np.eye(len(K)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y - mu0 - prior_d))
        mu = mu0 + prior_q + Ks @ alpha
        v = np.linalg.solve(L, Ks.T)
        var = np.clip(1.0 - (v * v).sum(0), 1e-12, None)
        return mu, np.sqrt(var)

    def propose(self, obs: list[dict], n: int, exclude: set[str] | None = None,
                priors: dict[str, float] | None = None, banned: set[str] | None = None) -> list[tuple[dict, str, float]]:
        """Returns [(point, tier, ucb)]. Points with a failed result, a high-tier result, or in
        `exclude`/`banned` are not proposed again."""
        exclude = set(exclude or ()) | set(banned or ())
        pts = design_points(self.cfg)
        done_high = {point_key(o["point"]) for o in obs if o["tier"] == "high"}
        done_low = {point_key(o["point"]) for o in obs if o["tier"] == "low"}
        failed = {point_key(o["point"]) for o in obs if o["failed"]}
        mu, sd = self.posterior(obs, pts, priors)
        ucb = mu + self.beta * sd
        out: list[tuple[dict, str, float]] = []
        for i in np.argsort(-ucb, kind="stable"):
            p = pts[int(i)]
            key = point_key(p)
            if key in done_high or key in failed or key in exclude:
                continue
            if any(q["host"] == p["host"] and q["dopant"] == p["dopant"] and q["phase"] == p["phase"]
                   for q, _, _ in out):
                continue                                         # diversity within a batch
            tier = "high"
            if self.multi_fidelity and key not in done_low and sd[int(i)] > self.promote * self.low_err_score:
                tier = "low"
            out.append((p, tier, float(ucb[int(i)])))
            if len(out) == n:
                break
        return out

    def candidates(self, obs, n, exclude=None, priors=None, banned=None) -> list[tuple[Candidate, str]]:
        res = []
        for p, tier, u in self.propose(obs, n, exclude, priors, banned):
            res.append((Candidate(**p, **choose_process(p, self.cfg),
                                  rationale=f"MF-BO UCB={u:.2f}, tier={tier}, n_obs={len(obs)}"), tier))
        return res


# ---------------------------------------------------------------- LLM priors (never picks candidates)
class LLMPriors:
    def __init__(self, cfg, llm: LLMClient):
        self.cfg, self.llm = cfg, llm

    def schema(self) -> dict:
        ds = self.cfg.design_space
        return {"type": "object", "additionalProperties": False, "required": ["priors"], "properties": {
            "priors": {"type": "array", "maxItems": 64, "items": {
                "type": "object", "additionalProperties": False,
                "required": ["host", "dopant", "dopant_fraction", "phase", "prior", "reason"],
                "properties": {
                    "host": {"type": "string", "enum": list(ds.hosts)},
                    "dopant": {"type": "string", "enum": list(ds.dopants)},
                    "dopant_fraction": {"type": "number", "enum": [float(f) for f in ds.fractions]},
                    "phase": {"type": "string", "enum": list(ds.phases)},
                    "prior": {"type": "number", "minimum": -1, "maximum": 1},
                    "reason": {"type": "string", "maxLength": 300}}}}}}

    def get(self, context: dict, feedback: str) -> tuple[dict[str, float], list[str]]:
        system = ("You advise a Bayesian optimizer searching for high-k gate dielectrics. You do not choose "
                  "experiments. For design points where physics or the evidence gives you a real reason, "
                  "return a prior in [-1, 1] (positive = likely to meet the specs) and a one-line reason. "
                  "Leave out points you have no reason to judge. Do not invent measured values.")
        user = json.dumps({"specs": dict(self.cfg.specs), "design_points": design_points(self.cfg),
                           "past_failures": context.get("warnings", []), "computed_facts": context.get("facts", []),
                           "literature": context.get("literature", []), "feedback": feedback}, default=float)
        data = self.llm.chat_json(system, user, self.schema())
        priors, reasons = {}, []
        for item in data.get("priors", []):
            if item["dopant"] == "none":
                item["dopant_fraction"] = 0.0
            key = point_key(item)
            priors[key] = float(item["prior"]) * 0.5          # bounded influence on the GP mean
            reasons.append(f"{key}: {item['prior']:+.2f} {item['reason']}")
        return priors, reasons
