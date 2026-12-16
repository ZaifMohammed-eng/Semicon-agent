"""The simulation funnel for one candidate, cheapest stage first, stopping at the first hard failure.

build -> charge check -> screen (MACE or LAMMPS) -> QE relax -> QE gap -> DFPT k -> hull -> MD diffusion
[-> band offset if configured]. Every stage writes a StageRecord; computed properties are cached in
semantic memory under the engine signature, so a composition is never recomputed with the same settings.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ase.io import read, write

from . import guardrails
from .critic import evaluate_specs, low_errors
from .schemas import Candidate, CandidateResult, StageRecord
from .tools import hull as hull_mod
from .tools import mlip, structures
from .tools.lammps import LAMMPS, PotentialMissing
from .tools.qe import QE, engine_signature
from .tools.runner import BudgetExceeded, JobFailed, Runner, sha256


class Funnel:
    def __init__(self, cfg, runner: Runner, memory, run_dir: Path, run_id: str, tier: str = "high"):
        self.cfg = cfg
        self.runner = runner
        self.memory = memory
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.tier = tier
        self.qe = QE(cfg, runner, memory, tier)
        self.lmp = LAMMPS(cfg, runner, memory)
        self.engine = engine_signature(cfg, tier)

    # ------------------------------------------------------------ helpers
    def _stage(self, res: CandidateResult, name: str, fn):
        t0 = time.time()
        ch0 = self.runner.core_hours_used
        try:
            out = fn()
            status, detail = ("skipped", out.pop("_skipped")) if isinstance(out, dict) and "_skipped" in out \
                else ("ok", "")
            res.stages.append(StageRecord(stage=name, status=status, detail=detail,
                                          seconds=time.time() - t0,
                                          core_hours=self.runner.core_hours_used - ch0))
            return out
        except (PotentialMissing, structures.StructureError) as err:
            res.stages.append(StageRecord(stage=name, status="skipped", detail=str(err),
                                          seconds=time.time() - t0))
            return None
        except (JobFailed, ValueError, KeyError) as err:
            res.stages.append(StageRecord(stage=name, status="error", detail=str(err)[:500],
                                          seconds=time.time() - t0,
                                          core_hours=self.runner.core_hours_used - ch0))
            return None

    def _cached(self, chem_key: str, prop: str):
        f = self.memory.get_fact(chem_key, prop, self.engine)
        return f["payload"] if f else None

    def _fact(self, chem_key, prop, value, unit, method, payload):
        self.memory.add_fact(chem_key, prop, value, unit, method, self.engine, self.run_id, payload)

    # ------------------------------------------------------------ references for the hull
    def reference_energy(self, formula: str, phase: str, atoms_fn) -> float | None:
        key = f"ref:{formula}|{phase}"
        cached = self._cached(key, "energy_per_atom")
        if cached:
            return cached["energy_per_atom_ev"]
        atoms = atoms_fn()
        if atoms is None:
            return None
        wdir = self.run_dir / "references" / f"{formula}_{phase}"
        relaxed, _ = self.qe.relax(atoms, wdir, tag=f"ref-{formula}")
        scf = self.qe.scf_gap(relaxed, wdir, tag=f"ref-{formula}")
        self.qe.cleanup(Path(scf["scf_dir"]))
        e = scf["energy_per_atom_ev"]
        self._fact(key, "energy_per_atom", e, "eV/atom", "QE PBE relaxed", {"energy_per_atom_ev": e})
        return e

    def _references(self, cand: Candidate) -> list[tuple[dict, float]]:
        refs = []
        for m in sorted(set(cand.metals)):
            if m in structures.CUBIC_A:            # MO2 hosts: monoclinic ground state
                e = self.reference_energy(f"{m}O2", "monoclinic",
                                          lambda m=m: structures.host_cell(f"{m}O2", "monoclinic"))
                if e is not None:
                    refs.append(({m: 1 / 3, "O": 2 / 3}, e))
            else:                                    # dopant oxides need a CIF
                rdir = Path(self.cfg.references_dir) if self.cfg.references_dir else None
                cifs = sorted(rdir.glob(f"{m}*O*.cif")) if rdir and rdir.exists() else []
                if not cifs:
                    return []
                atoms = read(cifs[0])
                e = self.reference_energy(cifs[0].stem, "cif", lambda a=atoms: a)
                refs.append((hull_mod.fractions(atoms.get_chemical_symbols()), e))
        return refs

    # ------------------------------------------------------------ the funnel
    def evaluate(self, cand: Candidate) -> CandidateResult:
        res = CandidateResult(candidate=cand)
        res.metrics["_fidelity"] = self.tier
        cdir = (self.run_dir / "candidates" / self.tier /
                cand.chem_key.replace("|", "_").replace(".", "p"))
        cdir.mkdir(parents=True, exist_ok=True)
        res.workdir = str(cdir)
        specs = self.cfg.specs
        try:
            built = self._stage(res, "build", lambda: dict(zip(("atoms", "info"), structures.dft_cell(cand))))
            if not built:
                return self._finish(res)
            atoms = built["atoms"]
            write(cdir / "initial.cif", atoms)
            res.metrics["n_atoms_dft"] = len(atoms)
            check = guardrails.postflight_structure(atoms.get_chemical_symbols())
            if not check.ok:
                res.notes += check.violations
                return self._finish(res)

            # ---- screen
            screen = self._stage(res, "screen", lambda: self._screen(atoms, cdir))
            if screen and abs(screen.get("volume_change", 0.0)) > 0.15:
                res.notes.append(f"screen: volume changed {screen['volume_change']:+.0%}; structure unstable")
                res.metrics["screen"] = screen
                return self._finish(res)
            if screen:
                res.metrics["screen"] = {k: v for k, v in screen.items() if k != "atoms"}

            # ---- DFT relax + gap
            cached = self._cached(cand.chem_key, "band_gap")
            if cached and self.cfg.qe.dielectric and self._cached(cand.chem_key, "k") is None:
                cached = None                          # DFPT needs a live SCF: recompute both
            if cached:
                gap = cached
                relaxed = read(cdir / "relaxed.cif") if (cdir / "relaxed.cif").exists() else atoms
                res.stages.append(StageRecord(stage="dft_gap", status="ok", detail="cached"))
            else:
                rel = self._stage(res, "dft_relax", lambda: dict(zip(("atoms", "info"),
                                                                     self.qe.relax(atoms, cdir, tag="cand"))))
                if not rel:
                    return self._finish(res)
                relaxed = rel["atoms"]
                write(cdir / "relaxed.cif", relaxed)
                res.metrics["relax"] = {k: rel["info"].get(k) for k in ("volume_change", "pressure_kbar")}
                gap = self._stage(res, "dft_gap", lambda: self.qe.scf_gap(relaxed, cdir, tag="cand"))
                if not gap:
                    return self._finish(res)
                self._fact(cand.chem_key, "band_gap", gap["gap_ev"], "eV", gap["gap_method"], gap)
            res.metrics.update(band_gap_ev=gap["gap_ev"], band_gap_pbe_ev=gap["gap_pbe_ev"],
                               energy_per_atom_ev=gap["energy_per_atom_ev"])
            res.metrics["volume_per_atom_a3"] = relaxed.get_volume() / len(relaxed)
            if cand.phase == "cubic" and cand.dopant == "none":
                res.metrics["lattice_a_conv"] = (relaxed.get_volume() / len(relaxed) * 12) ** (1 / 3)
            if evaluate_specs(res.metrics, self.cfg, low_errors(self.cfg)).get("band_gap") == "fail":
                return self._finish(res)               # funnel: no DFPT or MD for a failed gap

            # ---- DFPT dielectric constant
            if self.cfg.qe.dielectric:
                diel = self._cached(cand.chem_key, "k")
                if diel is None and "scf_dir" in gap:
                    diel = self._stage(res, "dfpt_k", lambda: self.qe.dielectric(
                        Path(gap["scf_dir"]), tag="cand", symbols=relaxed.get_chemical_symbols()))
                    if diel:
                        self._fact(cand.chem_key, "k", diel["k"], "", "DFPT PBE", diel)
                if diel:
                    res.metrics.update(k=diel["k"], k_electronic=diel["k_electronic"],
                                       unstable_modes_cm1=diel["unstable_modes_cm1"],
                                       zstar_by_element=diel.get("zstar_by_element"))
                    if diel.get("warning"):
                        res.notes.append(diel["warning"])
                if evaluate_specs(res.metrics, self.cfg, low_errors(self.cfg)).get("k") == "fail":
                    return self._finish(res)
            if "scf_dir" in gap:
                self.qe.cleanup(Path(gap["scf_dir"]))
            if self.tier == "low":                      # cheap tier stops here: hull and MD only at high
                return self._finish(res)

            # ---- hull
            hull = self._stage(res, "hull", lambda: self._hull(cand, relaxed, gap["energy_per_atom_ev"]))
            if hull and hull.get("ok"):
                res.metrics["e_hull_ev"] = hull["e_hull_ev"]
            elif hull:
                res.notes.append(f"hull: {hull.get('reason')}")

            # ---- MD diffusion
            md = self._stage(res, "md_diffusion", lambda: self._md(cand, relaxed, cdir))
            if md:
                res.metrics["md"] = md
                fit = md.get("arrhenius", {})
                if fit.get("ok"):
                    res.metrics["diffusivity_cm2_s"] = fit["d_target_cm2_s"]
                    if "d_target_interval_cm2_s" in fit:
                        res.metrics["diffusivity_interval_cm2_s"] = fit["d_target_interval_cm2_s"]
                    self._fact(cand.chem_key, "D_O_anneal", fit["d_target_cm2_s"], "cm2/s",
                               f"LAMMPS {self.cfg.md.potential.style} Arrhenius", md)
                elif md.get("reason"):
                    res.notes.append(f"md: {md['reason']}")
        except BudgetExceeded as err:
            res.notes.append(str(err))
        return self._finish(res)

    def _finish(self, res: CandidateResult) -> CandidateResult:
        res.specs = evaluate_specs(res.metrics, self.cfg, low_errors(self.cfg))
        (Path(res.workdir) / "result.json").write_text(res.model_dump_json(indent=2))
        return res

    def _screen(self, atoms, cdir):
        use = self.cfg.mlip.enabled
        if use is True or (use == "auto" and mlip.mace_available()):
            out = mlip.mace_relax(atoms, self.cfg.mlip.model)
            out.pop("atoms", None)
            return out
        r = self.lmp.relaxed_volume(atoms, cdir / "screen")
        v0 = atoms.get_volume() / len(atoms)
        return {"engine": f"lammps-{self.cfg.md.potential.style}",
                "volume_change": r["volume_per_atom_a3"] / v0 - 1.0, "pe_per_atom_ev": r["pe_per_atom_ev"]}

    def _hull(self, cand, relaxed, e_per_atom):
        refs = self._references(cand)
        if not refs:
            return {"ok": False, "reason": "missing reference phases (add CIFs to references_dir)"}
        return hull_mod.e_above_hull(relaxed.get_chemical_symbols(), e_per_atom, refs)

    def _md(self, cand, relaxed, cdir):
        cached = self._cached(cand.chem_key, "D_O_anneal")
        if cached:
            return cached
        md_cfg = self.cfg.md
        # 1) the potential must reproduce the DFT volume before its MD is trusted
        check = self.lmp.relaxed_volume(relaxed, cdir / "md_validate")
        mismatch = (check["volume_per_atom_a3"] / (relaxed.get_volume() / len(relaxed))) ** (1 / 3) - 1
        if abs(mismatch) > float(md_cfg.lattice_tolerance):
            return {"arrhenius": {"ok": False}, "reason":
                    f"potential lattice off by {mismatch:+.1%} vs QE (tolerance {md_cfg.lattice_tolerance:.0%})",
                    "lattice_mismatch": mismatch}
        # 2) diffusion supercell at the DFT density, with extra O vacancies
        atoms, info = structures.md_cell(cand, md_cfg.supercell, float(md_cfg.vacancy_fraction))
        atoms = structures.scale_to(atoms, relaxed)
        out = self.lmp.diffusion(atoms, cdir / "md", float(cand.anneal_temp_k))
        out.update(lattice_mismatch=mismatch, md_cell=info)
        if not out["arrhenius"].get("ok"):
            out["reason"] = out["arrhenius"].get("reason")
        return out
