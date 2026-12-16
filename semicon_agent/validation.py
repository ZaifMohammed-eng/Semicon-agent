"""Validation before discovery: known-material check and fidelity calibration.

Results go to <workdir>/validation.json, stamped with the engine signature. A discovery run
refuses to start unless every item in validation.require passed for the CURRENT settings.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .memory import Memory
from .schemas import Candidate
from .tools import structures
from .tools.lammps import LAMMPS, PotentialMissing
from .tools.qe import QE, engine_signature
from .tools.runner import JobFailed, Runner, Tracer


def _path(cfg) -> Path:
    return Path(cfg.workdir).resolve() / "validation.json"


def load(cfg) -> dict:
    p = _path(cfg)
    return json.loads(p.read_text()) if p.exists() else {}


def save(cfg, key: str, value: dict) -> None:
    data = load(cfg)
    data[key] = value
    p = _path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, default=float))


def gate_status(cfg) -> dict:
    data = load(cfg)
    sig = engine_signature(cfg)
    missing = []
    for item in cfg.validation.require:
        rec = data.get(item)
        if not rec:
            missing.append(f"{item} not run (semicon-agent validate)")
        elif rec.get("engine") != sig:
            missing.append(f"{item} was run with different QE settings ({rec.get('engine')} != {sig})")
        elif not rec.get("passed"):
            missing.append(f"{item} did not pass")
    return {"ok": not missing, "missing": missing, "engine": sig}


def _qe_props(qe: QE, cand: Candidate, wdir: Path, tag: str) -> dict:
    atoms, _ = structures.dft_cell(cand)
    relaxed, info = qe.relax(atoms, wdir, tag=tag)
    gap = qe.scf_gap(relaxed, wdir, tag=tag)
    out = {"band_gap_pbe_ev": gap["gap_pbe_ev"], "band_gap_ev": gap["gap_ev"],
           "energy_per_atom_ev": gap["energy_per_atom_ev"],
           "volume_per_atom_a3": relaxed.get_volume() / len(relaxed),
           "core_hours": info.get("core_hours", 0.0) + gap["core_hours"]}
    if cand.phase == "cubic" and cand.dopant == "none":
        out["lattice_a"] = (out["volume_per_atom_a3"] * 12) ** (1 / 3)
    d = qe.dielectric(Path(gap["scf_dir"]), tag=tag, symbols=relaxed.get_chemical_symbols())
    metal = [s for s in d.get("zstar_by_element", {}) if s != "O"]
    out.update(k=d["k"], k_electronic=d["k_electronic"], unstable_modes_cm1=d["unstable_modes_cm1"],
               zstar_metal=float(np.mean([d["zstar_by_element"][m] for m in metal])) if metal else None,
               core_hours=out["core_hours"] + d["core_hours"])
    qe.cleanup(Path(gap["scf_dir"]))
    out["_relaxed"] = relaxed
    return out


def known_materials(cfg, log=print) -> dict:
    root = Path(cfg.workdir).resolve()
    runner = Runner(cfg, Tracer(root / "validation" / "trace.jsonl"))
    qe = QE(cfg, runner, Memory(root / "memory.sqlite"), "high")
    rows, passed = [], True
    for km in cfg.validation.known_materials:
        cand = Candidate(host=km["host"], phase=km["phase"])
        log(f"known-material check: {cand.chem_key}")
        try:
            props = _qe_props(qe, cand, root / "validation" / "known" / cand.chem_key.replace("|", "_"), "known")
        except JobFailed as err:
            rows.append({"material": cand.chem_key, "error": str(err)})
            passed = False
            continue
        props.pop("_relaxed")
        checks = {}
        for name, (lo, hi) in km["checks"].items():
            v = props.get(name)
            ok = bool(v is not None and lo <= v <= hi)
            checks[name] = {"value": v, "range": [lo, hi], "pass": ok}
            passed &= ok
        rows.append({"material": cand.chem_key, "checks": checks, "properties": props})
    rec = {"passed": passed, "engine": engine_signature(cfg), "time": time.time(), "materials": rows,
           "core_hours": runner.core_hours_used}
    save(cfg, "known_materials", rec)
    return rec


def calibration(cfg, log=print) -> dict:
    """Low vs high DFT tier on the calibration points, plus potential-vs-DFT lattice error."""
    root = Path(cfg.workdir).resolve()
    runner = Runner(cfg, Tracer(root / "validation" / "trace.jsonl"))
    mem = Memory(root / "memory.sqlite")
    rows = []
    for pt in cfg.validation.calibration_points:
        cand = Candidate(**pt)
        base = root / "validation" / "calibration" / cand.chem_key.replace("|", "_")
        log(f"calibration: {cand.chem_key}")
        row = {"point": cand.chem_key}
        try:
            hi = _qe_props(QE(cfg, runner, mem, "high"), cand, base / "high", "cal-high")
            lo = _qe_props(QE(cfg, runner, mem, "low"), cand, base / "low", "cal-low")
        except JobFailed as err:
            row["error"] = str(err)
            rows.append(row)
            continue
        relaxed = hi.pop("_relaxed")
        lo.pop("_relaxed")
        row.update(high={k: hi.get(k) for k in ("band_gap_ev", "k", "lattice_a", "core_hours")},
                   low={k: lo.get(k) for k in ("band_gap_ev", "k", "core_hours")},
                   err_gap_ev=abs(lo["band_gap_ev"] - hi["band_gap_ev"]),
                   err_k=abs(lo["k"] - hi["k"]) if lo["k"] is not None and hi["k"] is not None else None)
        try:
            lm = LAMMPS(cfg, runner, mem).relaxed_volume(relaxed, base / "potential")
            row["potential_lattice_error"] = (lm["volume_per_atom_a3"] / hi["volume_per_atom_a3"]) ** (1 / 3) - 1
        except PotentialMissing as err:
            row["potential_lattice_error"] = None
            row["potential_note"] = str(err)
        rows.append(row)
    good = [r for r in rows if "error" not in r]
    ks = [r["err_k"] for r in good if r.get("err_k") is not None]
    cost_hi = [r["high"]["core_hours"] for r in good]
    cost_lo = [r["low"]["core_hours"] for r in good]
    rec = {"passed": bool(good) and len(good) == len(rows), "engine": engine_signature(cfg), "time": time.time(),
           "points": rows,
           "low_tier_error": {"band_gap_ev": float(np.mean([r["err_gap_ev"] for r in good])) if good else None,
                              "k": float(np.mean(ks)) if ks else None},
           "measured_cost_ratio_high_over_low": float(np.sum(cost_hi) / max(np.sum(cost_lo), 1e-9)) if good else None,
           "potential_lattice_error": {r["point"]: r.get("potential_lattice_error") for r in good},
           "core_hours": runner.core_hours_used}
    save(cfg, "calibration", rec)
    return rec
