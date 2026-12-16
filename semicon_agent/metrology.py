"""Sim-to-real loop: compare wafer metrology with predictions, flag drift, export training data."""
from __future__ import annotations

import json
from pathlib import Path

from .memory import Memory


def ingest(memory: Memory, cfg, wafer_id: str, cand_key: str, measured: dict, predicted: dict,
           k_tol_pct: float = 12.0, gap_tol_ev: float = 0.35) -> dict:
    """measured/predicted: {'k': .., 'band_gap_ev': .., 'phase': ..}. Measured gaps (e.g. from
    REELS or ellipsometry) are compared with the corrected DFT gap."""
    errors, flags = {}, []
    if measured.get("k") is not None and predicted.get("k"):
        errors["k_pct"] = abs(measured["k"] - predicted["k"]) / predicted["k"] * 100
        if errors["k_pct"] > k_tol_pct:
            flags.append(f"k off by {errors['k_pct']:.1f}% (> {k_tol_pct}%)")
    if measured.get("band_gap_ev") is not None and predicted.get("band_gap_ev") is not None:
        errors["gap_ev"] = abs(measured["band_gap_ev"] - predicted["band_gap_ev"])
        if errors["gap_ev"] > gap_tol_ev:
            flags.append(f"gap off by {errors['gap_ev']:.2f} eV (> {gap_tol_ev} eV): recalibrate qe.scissor_ev")
    if measured.get("phase") and predicted.get("phase") and measured["phase"] != predicted["phase"]:
        flags.append(f"phase mismatch: measured {measured['phase']}, modeled {predicted['phase']}")
    verdict = "drift" if flags else "pass"
    memory.record_outcome(wafer_id, cand_key, measured, predicted, errors, verdict)
    out = {"wafer_id": wafer_id, "verdict": verdict, "errors": errors, "flags": flags}
    if measured.get("band_gap_ev") is not None and predicted.get("band_gap_pbe_ev") is not None:
        out["suggested_scissor_ev"] = round(measured["band_gap_ev"] - predicted["band_gap_pbe_ev"], 3)
    return out


def export_dpo(memory: Memory, root: Path, out_path: Path) -> int:
    """Preference pairs for DPO. chosen = recipes an engineer approved and metrology did not flag;
    rejected = recipes the critic or an engineer rejected in the same run (same prompt)."""
    drift = {o["cand_key"] for o in memory.outcomes() if o["verdict"] == "drift"}
    n = 0
    with open(out_path, "w") as fh:
        for dec in memory.decisions():
            if dec["decision"] != "approve":
                continue
            summary = Path(root) / "runs" / dec["run_id"] / "summary.json"
            if not summary.exists():
                continue
            data = json.loads(summary.read_text())
            approved_keys = set()
            chosen = []
            for r in dec["approved"]:
                c = r["candidate"]
                from .schemas import Candidate
                key = Candidate(**c).key
                if key not in drift:
                    chosen.append(c)
                    approved_keys.add(key)
            rejected = [r["candidate"] for r in data["results"] if not r.get("approved_by_critic")]
            rejected += [r["candidate"] for d in memory.decisions()
                         if d["run_id"] == dec["run_id"] and d["decision"] == "reject" for r in d["approved"]]
            prompt = ("Propose a high-k gate dielectric and ALD process meeting: "
                      + json.dumps(data.get("specs") or {}, default=float))
            for c in chosen:
                for rj in rejected:
                    fh.write(json.dumps({"prompt": prompt, "chosen": json.dumps(c), "rejected": json.dumps(rj)}) + "\n")
                    n += 1
    return n
