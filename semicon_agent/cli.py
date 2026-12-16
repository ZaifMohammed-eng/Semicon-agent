"""Command line interface: semicon-agent <command> --config site.yaml"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .config import load_config


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=float))


def cmd_check_tools(cfg, args) -> int:
    from .tools.qe import all_elements, pseudo_table
    ok = True
    for name in ("pw", "ph", "dynmat", "pp", "lmp"):
        exe = cfg.executables[name].split()[0]
        found = shutil.which(exe)
        print(f"{name:7s} {exe:30s} {'OK ' + found if found else 'MISSING'}")
        ok &= bool(found)
    table = pseudo_table(cfg)
    for el in all_elements(cfg):
        rec = table.get(el)
        path = Path(cfg.qe.pseudo_dir) / rec["file"] if rec else None
        good = bool(path and path.exists())
        print(f"pseudo  {el:3s} {rec['file'] if rec else '-':45s} {'OK' if good else 'MISSING'}")
        ok &= good
    return 0 if ok else 1


def cmd_validate(cfg, args) -> int:
    from . import validation
    steps = args.only or ["known_materials", "calibration"]
    if "known_materials" in steps:
        _print({k: v for k, v in validation.known_materials(cfg).items() if k != "materials"}
               | {"materials": [{"material": m["material"], "checks": m.get("checks"), "error": m.get("error")}
                                for m in validation.load(cfg)["known_materials"]["materials"]]})
    if "calibration" in steps:
        rec = validation.calibration(cfg)
        _print({k: rec[k] for k in ("passed", "low_tier_error", "measured_cost_ratio_high_over_low",
                                    "potential_lattice_error", "core_hours")})
    _print(validation.gate_status(cfg))
    return 0


def cmd_oracle(cfg, args) -> int:
    from .benchmark import build_oracle
    data = build_oracle(cfg)
    print(f"oracle: {len(data['points'])} design points -> {Path(cfg.workdir) / 'oracle.json'}")
    return 0


def cmd_benchmark(cfg, args) -> int:
    from .benchmark import run_benchmark
    from .llm import LLMClient
    rec = run_benchmark(cfg, LLMClient(cfg))
    _print({k: rec[k] for k in ("passed", "n_points", "n_hits_in_space", "budget_cost_units", "summary")})
    return 0


def cmd_run(cfg, args) -> int:
    from .agent import Agent
    agent = Agent(cfg)
    rid = agent.start(args.run_id)
    _print(agent.status(rid))
    return 0


def cmd_status(cfg, args) -> int:
    from .agent import Agent
    _print(Agent(cfg).status(args.run_id))
    return 0


def cmd_decide(cfg, args) -> int:
    from .agent import Agent
    agent = Agent(cfg)
    st = agent.status(args.run_id)
    if not st["awaiting_engineer"]:
        print("run is not waiting for an engineer decision", file=sys.stderr)
        return 1
    agent.decide(args.run_id, args.decision, args.engineer, args.notes or "")
    _print(agent.status(args.run_id))
    return 0


def cmd_metrology(cfg, args) -> int:
    from .memory import Memory
    from .metrology import ingest
    rec = json.loads(Path(args.file).read_text())
    mem = Memory(Path(cfg.workdir).resolve() / "memory.sqlite")
    _print(ingest(mem, cfg, rec["wafer_id"], rec["candidate_key"], rec["measured"], rec["predicted"]))
    return 0


def cmd_export_dpo(cfg, args) -> int:
    from .memory import Memory
    from .metrology import export_dpo
    root = Path(cfg.workdir).resolve()
    n = export_dpo(Memory(root / "memory.sqlite"), root, Path(args.out))
    print(f"wrote {n} preference pairs to {args.out}")
    return 0


def cmd_mcp(cfg, args) -> int:
    from .mcp_server import main
    main(args.config)
    return 0


def cmd_api(cfg, args) -> int:
    import uvicorn
    from .api import create_app
    uvicorn.run(create_app(args.config), host=args.host, port=args.port)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="semicon-agent", description=__doc__)
    ap.add_argument("--config", "-c", default=None, help="site YAML merged over the packaged defaults")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-tools", help="verify executables and pseudopotentials")
    v = sub.add_parser("validate", help="known-material check + fidelity calibration (the run gate)")
    v.add_argument("--only", nargs="+", choices=["known_materials", "calibration"])
    sub.add_parser("oracle", help="compute every design point at both tiers (resumable)")
    sub.add_parser("benchmark", help="replay planners on the oracle")
    r = sub.add_parser("run", help="start a discovery run (stops at the fab gate)")
    r.add_argument("--run-id")
    s = sub.add_parser("status")
    s.add_argument("run_id")
    d = sub.add_parser("decide", help="engineer decision at the fab gate")
    d.add_argument("run_id")
    d.add_argument("decision", choices=["approve", "reject"])
    d.add_argument("--engineer", required=True)
    d.add_argument("--notes")
    m = sub.add_parser("metrology", help="ingest a wafer measurement JSON")
    m.add_argument("file")
    e = sub.add_parser("export-dpo", help="write DPO preference pairs")
    e.add_argument("--out", default="dpo_pairs.jsonl")
    sub.add_parser("mcp", help="serve the physics tools over MCP (stdio)")
    a = sub.add_parser("api", help="serve the HTTP control plane")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    fn = {"check-tools": cmd_check_tools, "validate": cmd_validate, "oracle": cmd_oracle,
          "benchmark": cmd_benchmark, "run": cmd_run, "status": cmd_status, "decide": cmd_decide,
          "metrology": cmd_metrology, "export-dpo": cmd_export_dpo, "mcp": cmd_mcp, "api": cmd_api}[args.cmd]
    return fn(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
