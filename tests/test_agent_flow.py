"""The LangGraph loop end to end with a stubbed funnel: validation gate, MF-BO tiers, critic,
interrupt at the fab gate, approve and reject paths."""
import json
from pathlib import Path

from semicon_agent import pipeline
from semicon_agent.agent import Agent
from semicon_agent.critic import evaluate_specs, low_errors
from semicon_agent.schemas import CandidateResult


def fake_evaluate(self, cand):
    good = cand.host == "ZrO2" and cand.dopant == "none" and cand.phase == "cubic"
    import numpy as np                       # real tools return numpy scalars
    m = {"_fidelity": self.tier, "band_gap_ev": np.float64(5.6 if good else 3.0), "k": np.float64(30.0 if good else 12.0)}
    if self.tier == "high":
        m.update(e_hull_ev=0.02, diffusivity_cm2_s=1e-15 if good else 1e-9)
    res = CandidateResult(candidate=cand, metrics=m, workdir=str(self.run_dir))
    res.specs = evaluate_specs(m, self.cfg, low_errors(self.cfg))
    return res


def make_agent(cfg, monkeypatch, require=()):
    cfg.validation.require = list(require)
    cfg.design_space.hosts = ["ZrO2", "HfO2"]
    cfg.design_space.dopants = ["none"]
    cfg.design_space.fractions = [0.0]
    cfg.batch_size = 2
    cfg.max_iterations = 6
    monkeypatch.setattr(pipeline.Funnel, "evaluate", fake_evaluate)
    return Agent(cfg)


def run_to_gate(agent):
    rid = agent.start("t1")
    st = agent.status(rid)
    assert st["awaiting_engineer"], st
    return rid, st


def test_gate_blocks_without_validation(cfg, monkeypatch):
    agent = make_agent(cfg, monkeypatch, require=["known_materials"])
    rid = agent.start("blocked")
    st = agent.status(rid)
    assert st["status"] == "blocked_validation" and st["n_results"] == 0


def test_low_tier_first_then_high_then_gate(cfg, monkeypatch):
    agent = make_agent(cfg, monkeypatch)
    rid, st = run_to_gate(agent)
    trace = [json.loads(l) for l in (Path(cfg.workdir) / "runs" / rid / "trace.jsonl").read_text().splitlines()]
    tiers = [r["tier"] for r in trace if r["kind"] == "candidate"]
    assert tiers[0] == "low" and "high" in tiers
    pkg = st["awaiting_engineer"]["candidates"]
    assert len(pkg) == 1 and pkg[0]["candidate"]["host"] == "ZrO2"
    assert pkg[0]["metrics"]["_fidelity"] == "high"


def test_approve_writes_release_and_dpo(cfg, monkeypatch, tmp_path):
    agent = make_agent(cfg, monkeypatch)
    rid, _ = run_to_gate(agent)
    agent.decide(rid, "approve", "eng-01", "ok for pilot lot")
    st = agent.status(rid)
    assert st["status"] == "released" and not st["next"]
    rel = json.loads((Path(cfg.workdir) / "runs" / rid / "release.json").read_text())
    assert rel["approved_by"] == "eng-01"
    from semicon_agent.memory import Memory
    from semicon_agent.metrology import export_dpo
    root = Path(cfg.workdir).resolve()
    n = export_dpo(Memory(root / "memory.sqlite"), root, tmp_path / "dpo.jsonl")
    assert n >= 1


def test_reject_replans_and_does_not_repropose(cfg, monkeypatch):
    agent = make_agent(cfg, monkeypatch)
    rid, st = run_to_gate(agent)
    it = st["iteration"]
    agent.decide(rid, "reject", "eng-02", "interface layer concern")
    st2 = agent.status(rid)
    assert st2["iteration"] > it
    # the rejected candidate already has a high-tier result, so it is not proposed again
    summary = json.loads((Path(cfg.workdir) / "runs" / rid / "summary.json").read_text())
    keys = [r["candidate"]["host"] + r["metrics"]["_fidelity"] for r in summary["results"]]
    assert keys.count("ZrO2high") == 1
