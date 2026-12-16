"""The discovery agent as a LangGraph state machine.

[validation gate] retrieve -> plan (MF-BO) -> simulate (low/high tier) -> critique --(approved)--> fab_gate --(approve)--> report
               ^                    |                        |
               +----(rejected)------+<-----(engineer reject)-+          (stops at max_iterations)

The fab gate uses langgraph.types.interrupt(): the run is checkpointed to SQLite and waits for
an engineer decision, delivered with Command(resume={...}) from the CLI or the API.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from . import critic, guardrails
from .llm import LLMClient
from .memory import Memory
from .pipeline import Funnel
from . import validation
from .planner import LLMPriors, MFPlanner, observations_from_memory
from .rag import LocalRAG
from .schemas import Candidate, CandidateResult, DiscoveryState
from .tools.runner import Runner, Tracer


def jsonable(obj):
    """Plain JSON types only (numpy scalars break the msgpack checkpointer)."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


class Agent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg.workdir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.memory = Memory(self.root / "memory.sqlite")
        self.llm = LLMClient(cfg)
        self.rag = LocalRAG(cfg.docs_dir)
        conn = sqlite3.connect(str(self.root / "checkpoints.sqlite"), check_same_thread=False)
        self.checkpointer = SqliteSaver(conn)
        self.graph = self._build().compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------ plumbing
    def run_dir(self, run_id: str) -> Path:
        d = self.root / "runs" / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def tracer(self, run_id: str) -> Tracer:
        return Tracer(self.run_dir(run_id) / "trace.jsonl")

    @staticmethod
    def config(run_id: str) -> dict:
        return {"configurable": {"thread_id": run_id}}

    # ------------------------------------------------------------ nodes
    def n_retrieve(self, s: DiscoveryState) -> dict:
        gate = validation.gate_status(self.cfg)
        if not gate["ok"]:
            self.tracer(s["run_id"]).log("validation_gate", **gate)
            return {"status": "blocked_validation", "feedback": "validation gate: " + "; ".join(gate["missing"])}
        ctx = {"warnings": self.memory.warnings(),
               "facts": [f"{f['subject']} {f['property']}={f['value']} {f['unit'] or ''} ({f['method']})"
                         for f in self.memory.facts()[:40]], "validation": gate}
        ctx.update(self.rag.context_for(self.cfg))
        self.tracer(s["run_id"]).log("retrieve", n_warnings=len(ctx["warnings"]),
                                     n_literature=len(ctx["literature"]))
        return {"context": ctx, "status": "planning"}

    def n_plan(self, s: DiscoveryState) -> dict:
        tr = self.tracer(s["run_id"])
        n = int(self.cfg.batch_size)
        priors, prior_notes = {}, []
        if self.llm.enabled:
            try:
                priors, prior_notes = LLMPriors(self.cfg, self.llm).get(s.get("context", {}), s.get("feedback", ""))
            except Exception as err:
                tr.log("llm_priors_unavailable", error=str(err))
        planner = MFPlanner(self.cfg, critic.low_errors(self.cfg))
        obs = observations_from_memory(self.memory, self.cfg)
        banned: set[str] = set()
        valid, blocked = [], list(s.get("blocked", []))
        for _ in range(4):
            proposals = planner.candidates(obs, n - len(valid), exclude={c.chem_key for c, _ in valid},
                                           priors=priors, banned=banned)
            if not proposals:
                break
            for cand, tier in proposals:
                g = guardrails.preflight(cand, self.cfg, s.get("core_hours", 0.0))
                if g.ok:
                    valid.append((cand, tier))
                else:
                    banned.add(cand.chem_key)
                    blocked.append({"candidate": cand.model_dump(), "violations": g.violations})
                    self.memory.record_episode(s["run_id"], s.get("iteration", 0) + 1, cand.model_dump(), cand.key,
                                               cand.chem_key, "blocked", g.violations, {})
            if len(valid) >= n:
                break
        tr.log("plan", proposed=[f"{c.key}@{t}" for c, t in valid], llm_priors=prior_notes[:20],
               blocked=len(blocked) - len(s.get("blocked", [])))
        return {"proposed": jsonable([{"candidate": c.model_dump(), "tier": t} for c, t in valid]),
                "blocked": jsonable(blocked), "iteration": s.get("iteration", 0) + 1,
                "status": "simulating" if valid else "exhausted"}

    def n_simulate(self, s: DiscoveryState) -> dict:
        run_id = s["run_id"]
        runner = Runner(self.cfg, self.tracer(run_id), core_hours_used=s.get("core_hours", 0.0))
        funnels = {t: Funnel(self.cfg, runner, self.memory, self.run_dir(run_id), run_id, t) for t in ("low", "high")}
        new = []
        for item in s.get("proposed", []):
            res = funnels[item["tier"]].evaluate(Candidate(**item["candidate"]))
            new.append(jsonable(res.model_dump()))
            self.tracer(run_id).log("candidate", key=res.candidate.key, tier=item["tier"], specs=res.specs,
                                    metrics={k: v for k, v in res.metrics.items() if k != "md"})
        return {"results": s.get("results", []) + new, "core_hours": float(runner.core_hours_used)}

    def n_critique(self, s: DiscoveryState) -> dict:
        nb = len(s.get("proposed", []))
        batch = [CandidateResult(**r) for r in s["results"][-nb:]] if nb else []
        passing, feedback = critic.review(batch, self.cfg, self.llm)
        for r in batch:
            errored = any(st.status == "error" for st in r.stages)
            if r.approved_by_critic:
                outcome = "pass"
            elif any(v == "fail" for v in r.specs.values()):
                outcome = "fail"
            elif errored and r.metrics.get("band_gap_ev") is None:
                outcome = "error"
            else:
                outcome = "screened" if r.metrics.get("_fidelity") == "low" else "unverified"
            reasons = [f"{k}={v}" for k, v in r.specs.items() if v != "pass"] + r.notes[:3]
            self.memory.record_episode(s["run_id"], s["iteration"], r.candidate.model_dump(), r.candidate.key,
                                       r.candidate.chem_key, outcome, reasons,
                                       {**{k: v for k, v in r.metrics.items() if k != "md"}, "_specs": r.specs})
        results = s["results"][:len(s["results"]) - len(batch)] + [r.model_dump() for r in batch]
        self.tracer(s["run_id"]).log("critique", feedback=feedback, approved=[r.candidate.key for r in passing])
        return {"results": jsonable(results), "approved": jsonable([r.model_dump() for r in passing]),
                "feedback": feedback,
                "status": "awaiting_engineer" if passing else "planning"}

    def n_gate(self, s: DiscoveryState) -> dict:
        package = {"run_id": s["run_id"], "iteration": s["iteration"],
                   "candidates": [{"key": Candidate(**r["candidate"]).key, "candidate": r["candidate"],
                                   "metrics": {k: v for k, v in r["metrics"].items() if k != "md"},
                                   "specs": r["specs"], "notes": r["notes"], "workdir": r["workdir"]}
                                  for r in s["approved"]],
                   "trace": str(self.run_dir(s["run_id"]) / "trace.jsonl"),
                   "instructions": "resume with {'decision': 'approve'|'reject', 'engineer': id, 'notes': text}"}
        decision = interrupt(package)
        if not isinstance(decision, dict) or decision.get("decision") not in ("approve", "reject") \
                or not decision.get("engineer"):
            raise ValueError("decision must be {'decision': 'approve'|'reject', 'engineer': <id>, 'notes': str}")
        self.memory.record_decision(s["run_id"], decision["engineer"], decision["decision"],
                                    decision.get("notes", ""), s["approved"], {"iteration": s["iteration"]})
        self.tracer(s["run_id"]).log("decision", **decision)
        if decision["decision"] == "approve":
            release = {"run_id": s["run_id"], "approved_by": decision["engineer"], "time": time.time(),
                       "notes": decision.get("notes", ""), "recipes": package["candidates"]}
            (self.run_dir(s["run_id"]) / "release.json").write_text(json.dumps(release, indent=2, default=float))
            return {"decision": decision, "status": "released"}
        return {"decision": decision, "approved": [], "status": "planning",
                "feedback": f"ENGINEER REJECTED ({decision['engineer']}): {decision.get('notes', '')}\n"
                            + s.get("feedback", "")}

    def n_report(self, s: DiscoveryState) -> dict:
        from .report import write_report
        write_report(self.run_dir(s["run_id"]), s, self.cfg)
        status = s.get("status")
        return {"status": status if status in ("released", "exhausted", "blocked_validation") else "exhausted"}

    # ------------------------------------------------------------ routing
    def after_retrieve(self, s) -> str:
        return "report" if s.get("status") == "blocked_validation" else "plan"

    def after_plan(self, s) -> str:
        return "simulate" if s.get("proposed") else "report"

    def after_critique(self, s) -> str:
        if s.get("approved"):
            return "fab_gate"
        return "plan" if s["iteration"] < s.get("max_iterations", self.cfg.max_iterations) else "report"

    def after_gate(self, s) -> str:
        if s.get("status") == "released":
            return "report"
        return "plan" if s["iteration"] < s.get("max_iterations", self.cfg.max_iterations) else "report"

    def _build(self) -> StateGraph:
        g = StateGraph(DiscoveryState)
        g.add_node("retrieve", self.n_retrieve)
        g.add_node("plan", self.n_plan)
        g.add_node("simulate", self.n_simulate)
        g.add_node("critique", self.n_critique)
        g.add_node("fab_gate", self.n_gate)
        g.add_node("report", self.n_report)
        g.set_entry_point("retrieve")
        g.add_conditional_edges("retrieve", self.after_retrieve, ["plan", "report"])
        g.add_conditional_edges("plan", self.after_plan, ["simulate", "report"])
        g.add_edge("simulate", "critique")
        g.add_conditional_edges("critique", self.after_critique, ["fab_gate", "plan", "report"])
        g.add_conditional_edges("fab_gate", self.after_gate, ["report", "plan"])
        g.add_edge("report", END)
        return g

    # ------------------------------------------------------------ public API
    def start(self, run_id: str | None = None) -> str:
        run_id = run_id or time.strftime("run-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        init: DiscoveryState = {"run_id": run_id, "iteration": 0, "max_iterations": int(self.cfg.max_iterations),
                                "results": [], "blocked": [], "approved": [], "feedback": "", "core_hours": 0.0}
        self.graph.invoke(init, self.config(run_id))
        return run_id

    def decide(self, run_id: str, decision: str, engineer: str, notes: str = "") -> None:
        self.graph.invoke(Command(resume={"decision": decision, "engineer": engineer, "notes": notes}),
                          self.config(run_id))

    def status(self, run_id: str) -> dict:
        snap = self.graph.get_state(self.config(run_id))
        vals = snap.values or {}
        pending = None
        for task in snap.tasks or []:
            for itr in getattr(task, "interrupts", []) or []:
                pending = itr.value
        return {"run_id": run_id, "next": list(snap.next or []), "status": vals.get("status"),
                "iteration": vals.get("iteration"), "core_hours": vals.get("core_hours"),
                "n_results": len(vals.get("results", [])), "awaiting_engineer": pending}
