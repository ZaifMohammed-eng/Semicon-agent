"""LAMMPS driver: potential validation, high-temperature O diffusion with Arrhenius
extrapolation to the anneal temperature, and self-healing of common MD failures.

Why several high temperatures: D(673 K) for a good dielectric is far below what tens of ps of MD
can resolve (D_min ~ MSD_floor / 6t ~ 1e-9 cm^2/s for 20 ps). So the agent measures D where it is
resolvable, fits ln D = ln D0 - Ea / kT, and extrapolates, reporting a prediction interval.
"""
from __future__ import annotations

import math
import re
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers
from ase.io import write
from scipy import stats

from .runner import JobFailed, Runner

KB_EV = 8.617333262e-5
A2_PER_PS_TO_CM2_PER_S = 1e-4


class PotentialMissing(RuntimeError):
    pass


def arrhenius(temps_k, d_cm2s, t_target_k: float, conf: float = 0.95) -> dict:
    T = np.asarray(temps_k, float)
    D = np.asarray(d_cm2s, float)
    ok = D > 0
    T, D = T[ok], D[ok]
    if len(T) < 2:
        return {"ok": False, "reason": "fewer than two resolvable temperatures"}
    x, y = 1.0 / T, np.log(D)
    fit = stats.linregress(x, y)
    ea = -fit.slope * KB_EV
    x0 = 1.0 / t_target_k
    y0 = fit.intercept + fit.slope * x0
    out = {"ok": True, "ea_ev": float(ea), "d0_cm2_s": float(math.exp(fit.intercept)),
           "d_target_cm2_s": float(math.exp(y0)), "t_target_k": t_target_k, "n_points": int(len(T)),
           "r2": float(fit.rvalue ** 2)}
    if len(T) > 2:
        resid = y - (fit.intercept + fit.slope * x)
        s = math.sqrt(float(resid @ resid) / (len(T) - 2))
        sxx = float(((x - x.mean()) ** 2).sum())
        half = stats.t.ppf(0.5 + conf / 2, len(T) - 2) * s * math.sqrt(1 + 1 / len(T) + (x0 - x.mean()) ** 2 / sxx)
        out["d_target_interval_cm2_s"] = [float(math.exp(y0 - half)), float(math.exp(y0 + half))]
    return out


def parse_msd(path: Path, dt_ps: float) -> dict:
    rows = np.loadtxt(path, comments="#", ndmin=2)
    t = (rows[:, 0] - rows[0, 0]) * dt_ps
    return {"t_ps": t, "msd_o": rows[:, 1], "msd_m": rows[:, 2], "vol": rows[:, 3]}


def diffusivity(t_ps, msd, skip_frac: float = 0.2) -> float:
    """Slope of MSD(t) over the last (1 - skip_frac) of the run, D = slope / 6, in cm^2/s."""
    n0 = int(len(t_ps) * skip_frac)
    if len(t_ps) - n0 < 3:
        raise ValueError("too few MSD samples")
    slope = np.polyfit(t_ps[n0:], msd[n0:], 1)[0]
    return float(max(slope, 0.0) / 6.0 * A2_PER_PS_TO_CM2_PER_S)


LOG_ERRORS = {
    "lost_atoms": r"Lost atoms",
    "pppm_range": r"Out of range atoms - cannot compute PPPM",
    "neigh_overflow": r"Neighbor list overflow|neighbor page",
    "nan": r"\bnan\b|\binf\b",
}
FIX_LADDER = {
    "lost_atoms": [{"timestep_scale": 0.5, "pre_minimize": True}, {"timestep_scale": 0.25, "pre_minimize": True}],
    "pppm_range": [{"timestep_scale": 0.5, "pre_minimize": True}],
    "neigh_overflow": [{"neigh_one": 5000, "neigh_page": 100000}],
    "nan": [{"timestep_scale": 0.5, "pre_minimize": True}],
    "crash": [{"pre_minimize": True}],
}


class LAMMPS:
    def __init__(self, cfg, runner: Runner, memory=None):
        self.cfg = cfg
        self.runner = runner
        self.memory = memory
        self.pot = cfg.md.potential

    # ------------------------------------------------------------ potential
    def potential(self, elements: list[str]) -> tuple[str, list[str], dict]:
        style = self.pot.style
        if style == "buckingham":
            charges = self.pot.charges
            missing = [e for e in elements if e not in charges]
            if missing:
                raise PotentialMissing(f"no Buckingham charges for {missing}")
            lines = [f"pair_style buck/coul/long {self.pot.cutoff}"]
            pairs = {tuple(sorted(k.split("-"))): v for k, v in self.pot.pairs.items()}
            for i, j in combinations_with_replacement(range(len(elements)), 2):
                a, b = elements[i], elements[j]
                A, rho, C = pairs.get(tuple(sorted((a, b))), (0.0, 1.0, 0.0))
                if (a == "O") != (b == "O") and tuple(sorted((a, b))) not in pairs:
                    raise PotentialMissing(f"no short-range {a}-{b} Buckingham term")
                lines.append(f"pair_coeff {i + 1} {j + 1} {A} {rho} {C}")
            lines.append(f"kspace_style pppm {self.pot.kspace_accuracy}")
            return "charge", lines, {e: float(charges[e]) for e in elements}
        if style == "mace":
            if not self.pot.mace_model:
                raise PotentialMissing("md.potential.mace_model not set")
            return "atomic", ["pair_style mace no_domain_decomposition",
                              f"pair_coeff * * {self.pot.mace_model} {' '.join(elements)}"], {}
        lines = [ln.replace("{elements}", " ".join(elements)) for ln in self.pot.lines]
        if not lines:
            raise PotentialMissing("md.potential.lines is empty for style=custom")
        charges = dict(self.pot.get("charges") or {})
        return ("charge" if charges else "atomic"), lines, charges

    def _write_data(self, atoms: Atoms, path: Path, elements, atom_style, charges) -> None:
        a = atoms.copy()
        if atom_style == "charge":
            a.set_initial_charges([charges[s] for s in a.get_chemical_symbols()])
        write(path, a, format="lammps-data", specorder=elements, masses=True,
              atom_style=atom_style, units="metal")

    def _header(self, elements, atom_style, pair_lines, fixes) -> list[str]:
        lines = ["units metal", f"atom_style {atom_style}", "boundary p p p", "read_data structure.data"]
        lines += pair_lines
        lines += ["neighbor 2.0 bin",
                  f"neigh_modify every 1 delay 0 check yes one {fixes.get('neigh_one', 2000)} "
                  f"page {fixes.get('neigh_page', 100000)}",
                  "thermo 500", "thermo_style custom step temp pe etotal press vol", "thermo_modify flush yes"]
        return lines

    def _run(self, wdir: Path, script_fn, atoms: Atoms, tag: str) -> tuple[str, dict]:
        elements = sorted(set(atoms.get_chemical_symbols()), key=lambda s: (s == "O", s))
        atom_style, pair_lines, charges = self.potential(elements)
        wdir.mkdir(parents=True, exist_ok=True)
        self._write_data(atoms, wdir / "structure.data", elements, atom_style, charges)
        family = "-".join(sorted(elements))
        fixes: dict = {}
        if self.memory:
            for known in self.memory.known_fixes(family, f"lammps.{tag}"):
                fixes.update(known["fix"])
        info = {"attempts": [], "core_hours": 0.0, "seconds": 0.0}
        last = None
        tried: dict[str, int] = {}
        for attempt in range(int(self.cfg.compute.max_retries) + 1):
            body = script_fn(elements, fixes)
            inp = f"in.{tag}.{attempt}"
            (wdir / inp).write_text("\n".join(self._header(elements, atom_style, pair_lines, fixes) + body) + "\n")
            res = self.runner.run(self.cfg.executables.lmp, wdir, inp, f"stdout.{tag}.{attempt}", tag=f"lmp-{tag}")
            info["core_hours"] += res.core_hours
            info["seconds"] += res.seconds
            log = (wdir / "log.lammps").read_text(errors="replace") if (wdir / "log.lammps").exists() else res.text()
            errs = [k for k, pat in LOG_ERRORS.items() if re.search(pat, log)]
            if res.returncode == 0 and "Total wall time" in log and not errs:
                if last and self.memory:
                    self.memory.record_fix(family, f"lammps.{tag}", last[0], last[1], True)
                info["fixes"] = fixes
                return log, info
            if last and self.memory:
                self.memory.record_fix(family, f"lammps.{tag}", last[0], last[1], False)
            sig = errs[0] if errs else "crash"
            info["attempts"].append({"error": sig, "fixes": dict(fixes)})
            ladder = FIX_LADDER.get(sig, [])
            if tried.get(sig, 0) >= len(ladder):
                break
            fix = ladder[tried.get(sig, 0)]
            tried[sig] = tried.get(sig, 0) + 1
            fixes.update(fix)
            last = (sig, fix)
        raise JobFailed(f"LAMMPS {tag} failed: {info['attempts'][-1]} (see {wdir})")

    # ------------------------------------------------------------ tasks
    def relaxed_volume(self, atoms: Atoms, wdir: Path) -> dict:
        def body(elements, fixes):
            return ["variable v equal vol", "variable e equal pe",
                    "min_style cg", "fix br all box/relax iso 0.0 vmax 0.002",
                    "minimize 1e-12 1e-8 5000 50000", "unfix br", "minimize 1e-12 1e-8 5000 50000",
                    'print "RESULT vol=${v} pe=${e}"']
        log, info = self._run(Path(wdir), body, atoms, "relax")
        m = re.findall(r"RESULT vol=(\S+) pe=(\S+)", log)
        if not m:
            raise JobFailed("relax result not found in LAMMPS log")
        vol, pe = map(float, m[-1])
        return {"volume_a3": vol, "volume_per_atom_a3": vol / len(atoms), "pe_per_atom_ev": pe / len(atoms),
                "core_hours": info["core_hours"], "seconds": info["seconds"]}

    def anneal_md(self, atoms: Atoms, wdir: Path, temp_k: float) -> dict:
        md = self.cfg.md
        seed = int(md.seed)

        def body(elements, fixes):
            dt = float(md.timestep_ps) * fixes.get("timestep_scale", 1.0)
            neq = int(round(md.equil_ps / dt))
            nprod = int(round(md.prod_ps / dt))
            nev = max(1, int(round(0.1 / dt)))     # sample every 0.1 ps
            o_type = elements.index("O") + 1
            lines = [f"timestep {dt}"]
            if fixes.get("pre_minimize"):
                lines += ["min_style cg", "minimize 1e-8 1e-6 2000 20000", "reset_timestep 0"]
            lines += [f"velocity all create {temp_k} {seed} dist gaussian mom yes rot yes",
                      f"fix eq all npt temp {temp_k} {temp_k} {100 * dt} iso 0.0 0.0 {1000 * dt}",
                      f"run {neq}", "unfix eq", "reset_timestep 0",
                      f"group oxy type {o_type}", "group cat subtract all oxy",
                      "compute msdO oxy msd com yes", "compute msdM cat msd com yes",
                      "variable vol equal vol",
                      f"fix pr all npt temp {temp_k} {temp_k} {100 * dt} iso 0.0 0.0 {1000 * dt}",
                      f"fix av all ave/time {nev} 1 {nev} c_msdO[4] c_msdM[4] v_vol file msd.dat",
                      f"run {nprod}", "write_data final.data"]
            return lines

        tdir = Path(wdir) / f"T{int(temp_k)}"
        log, info = self._run(tdir, body, atoms, "md")
        dt = float(md.timestep_ps) * info["fixes"].get("timestep_scale", 1.0)
        msd = parse_msd(tdir / "msd.dat", dt)
        t_prod = float(msd["t_ps"][-1])
        d_o = diffusivity(msd["t_ps"], msd["msd_o"])
        d_m = diffusivity(msd["t_ps"], msd["msd_m"])
        floor = float(md.msd_floor_a2) / (6.0 * max(t_prod, 1e-9)) * A2_PER_PS_TO_CM2_PER_S
        melted = bool(msd["msd_m"][-1] > 2.0 and d_m > 0.1 * max(d_o, 1e-30))
        return {"temp_k": temp_k, "d_o_cm2_s": d_o, "d_cation_cm2_s": d_m, "resolution_floor_cm2_s": floor,
                "resolved": d_o > 3 * floor, "melted": melted, "t_prod_ps": t_prod,
                "final_msd_o_a2": float(msd["msd_o"][-1]), "mean_volume_a3": float(msd["vol"].mean()),
                "core_hours": info["core_hours"], "seconds": info["seconds"]}

    def diffusion(self, atoms: Atoms, wdir: Path, t_target_k: float) -> dict:
        runs = [self.anneal_md(atoms, wdir, float(T)) for T in self.cfg.md.diffusion_temps_k]
        usable = [r for r in runs if r["resolved"] and not r["melted"]]
        fit = arrhenius([r["temp_k"] for r in usable], [r["d_o_cm2_s"] for r in usable], t_target_k)
        return {"runs": runs, "arrhenius": fit,
                "core_hours": sum(r["core_hours"] for r in runs), "seconds": sum(r["seconds"] for r in runs)}


def masses_for(elements):
    return {e: float(atomic_masses[atomic_numbers[e]]) for e in elements}
