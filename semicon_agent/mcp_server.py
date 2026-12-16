"""MCP server exposing the physics tools and the agent, so any MCP client (an IDE agent, a chat
client, another orchestrator) can call them with typed arguments.

Run:  semicon-agent mcp --config site.yaml         (stdio transport)
"""
from __future__ import annotations

from pathlib import Path

from .agent import Agent
from .config import load_config
from .guardrails import preflight
from .memory import Memory
from .schemas import Candidate
from .tools import structures
from .tools.lammps import LAMMPS
from .tools.qe import QE
from .tools.runner import Runner, Tracer

try:                                   # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                    # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server


def build_server(config_path: str | None = None):
    cfg = load_config(config_path)
    root = Path(cfg.workdir).resolve()
    memory = Memory(root / "memory.sqlite")
    tracer = Tracer(root / "mcp_trace.jsonl")
    server = _Server("semicon-physics")

    def _cand(**kw) -> Candidate:
        return Candidate(**kw)

    @server.tool()
    def check_guardrails(host: str, dopant: str = "none", dopant_fraction: float = 0.0, phase: str = "cubic",
                         precursors: list[str] | None = None, co_reactant: str = "H2O",
                         deposition_temp_k: float = 573.15) -> dict:
        """Pre-flight safety, thermal-budget and design-space checks for a proposed recipe."""
        c = _cand(host=host, dopant=dopant, dopant_fraction=dopant_fraction, phase=phase,
                  precursors=precursors or [], co_reactant=co_reactant, deposition_temp_k=deposition_temp_k,
                  anneal_temp_k=float(cfg.guardrails.thermal_budget_k))
        g = preflight(c, cfg)
        return {"ok": g.ok, "violations": g.violations, "warnings": g.warnings}

    @server.tool()
    def qe_gap_and_k(host: str, dopant: str = "none", dopant_fraction: float = 0.0, phase: str = "cubic",
                     workdir: str = "mcp/qe") -> dict:
        """Relax with pw.x, then PBE band gap and DFPT static dielectric constant (ph.x)."""
        c = _cand(host=host, dopant=dopant, dopant_fraction=dopant_fraction, phase=phase)
        atoms, _ = structures.dft_cell(c)
        qe = QE(cfg, Runner(cfg, tracer), memory)
        wdir = root / workdir / c.chem_key.replace("|", "_")
        relaxed, _ = qe.relax(atoms, wdir, tag="mcp")
        gap = qe.scf_gap(relaxed, wdir, tag="mcp")
        out = {"gap": {k: gap[k] for k in ("gap_pbe_ev", "gap_ev", "gap_method", "energy_per_atom_ev")}}
        if cfg.qe.dielectric:
            d = qe.dielectric(Path(gap["scf_dir"]), tag="mcp")
            out["dielectric"] = {k: d[k] for k in ("k", "k_electronic", "unstable_modes_cm1")}
        qe.cleanup(Path(gap["scf_dir"]))
        return out

    @server.tool()
    def lammps_oxygen_diffusion(host: str, dopant: str = "none", dopant_fraction: float = 0.0,
                                phase: str = "cubic", target_temp_k: float | None = None,
                                workdir: str = "mcp/md") -> dict:
        """Multi-temperature LAMMPS MD with the configured potential; Arrhenius fit of O diffusivity
        and extrapolation to target_temp_k (default: the thermal budget)."""
        c = _cand(host=host, dopant=dopant, dopant_fraction=dopant_fraction, phase=phase)
        atoms, info = structures.md_cell(c, cfg.md.supercell, float(cfg.md.vacancy_fraction))
        out = LAMMPS(cfg, Runner(cfg, tracer), memory).diffusion(
            atoms, root / workdir / c.chem_key.replace("|", "_"),
            float(target_temp_k or cfg.guardrails.thermal_budget_k))
        return {"arrhenius": out["arrhenius"], "runs": out["runs"], "md_cell": info}

    @server.tool()
    def start_discovery_run(run_id: str | None = None) -> dict:
        """Run the full agent until it finishes or pauses at the fab gate."""
        agent = Agent(cfg)
        rid = agent.start(run_id)
        return agent.status(rid)

    @server.tool()
    def run_status(run_id: str) -> dict:
        """Status of a discovery run, including the audit package if it awaits an engineer."""
        return Agent(cfg).status(run_id)

    return server


def main(config_path: str | None = None) -> None:
    build_server(config_path).run()
