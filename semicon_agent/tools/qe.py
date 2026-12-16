"""Quantum ESPRESSO driver: relax, SCF band gap, DFPT dielectric constant, with self-healing.

All runs in one discovery use the same cutoff (the maximum over every element in the design
space) and the same pseudopotentials, so total energies are comparable for hull analysis.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

from .dielectric import parse_dyn_gamma, static_dielectric
from .runner import JobFailed, Runner, sha256

RY_TO_EV = 13.605693122994


# ---------------------------------------------------------------- pseudopotentials
def pseudo_table(cfg) -> dict[str, dict]:
    table = {el: dict(v) for el, v in cfg.qe.pseudo_map.items()}
    if cfg.qe.sssp_json:
        data = json.loads(Path(cfg.qe.sssp_json).read_text())
        for el, rec in data.items():
            wfc = float(rec["cutoff_wfc"])
            table[el] = {"file": rec["filename"], "ecutwfc": wfc, "dual": float(rec["cutoff_rho"]) / wfc}
    return table


def all_elements(cfg) -> list[str]:
    from ..schemas import host_metals
    els = {"O"}
    for h in cfg.design_space.hosts:
        els |= set(host_metals(h))
    els |= {d for d in cfg.design_space.dopants if d != "none"}
    return sorted(els)


def cutoffs(cfg, elements=None) -> tuple[float, float]:
    table = pseudo_table(cfg)
    els = elements or all_elements(cfg)
    missing = [e for e in els if e not in table]
    if missing:
        raise KeyError(f"no pseudopotential configured for {missing}")
    wfc = max(float(table[e]["ecutwfc"]) for e in els)
    rho = max(float(table[e]["ecutwfc"]) * float(table[e]["dual"]) for e in els)
    return wfc, max(rho, 4 * wfc)


def zvalence(upf: Path) -> float:
    head = upf.read_text(errors="replace")[:200000]
    m = re.search(r'z_valence\s*=\s*"\s*([-\d.Ee+]+)', head)
    if m:
        return float(m.group(1))
    m = re.search(r"([-\d.Ee+]+)\s+Z valence", head)
    if m:
        return float(m.group(1))
    raise ValueError(f"cannot read valence charge from {upf}")


def n_electrons(atoms: Atoms, cfg) -> float:
    table = pseudo_table(cfg)
    pdir = Path(cfg.qe.pseudo_dir)
    zv = {el: zvalence(pdir / table[el]["file"]) for el in set(atoms.get_chemical_symbols())}
    return sum(zv[s] for s in atoms.get_chemical_symbols())


def tier_settings(cfg, tier: str) -> tuple[float, float, float, str]:
    """(kspacing, ecutwfc, ecutrho, relax mode) for a fidelity tier."""
    wfc, rho = cutoffs(cfg)
    if tier == "low":
        lf = cfg.qe.low_fidelity
        s = float(lf.ecut_scale)
        return float(lf.kspacing), wfc * s, rho * s, lf.relax
    return float(cfg.qe.kspacing), wfc, rho, cfg.qe.relax


def engine_signature(cfg, tier: str = "high") -> str:
    table = pseudo_table(cfg)
    els = all_elements(cfg)
    k, wfc, rho, relax = tier_settings(cfg, tier)
    payload = {"functional": "PBE", "pseudos": {e: table[e]["file"] for e in els},
               "cutoffs": [wfc, rho], "kspacing": k, "relax": relax}
    return "qe:" + hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def kmesh(atoms: Atoms, kspacing: float) -> tuple[int, int, int]:
    rec = atoms.cell.reciprocal()      # rows, no 2*pi
    return tuple(max(1, math.ceil(2 * math.pi * np.linalg.norm(b) / kspacing)) for b in rec)


# ---------------------------------------------------------------- input / output
def _set(d: dict, dotted: str, value) -> None:
    sect, key = dotted.split(".", 1)
    d.setdefault(sect, {})[key] = value


def write_pw(atoms: Atoms, path: Path, cfg, calculation: str, overrides: dict | None = None,
             nbnd: int | None = None, tier: str = "high") -> None:
    table = pseudo_table(cfg)
    kspacing, wfc, rho, _ = tier_settings(cfg, tier)
    nat = len(atoms)
    data = {
        "control": {"calculation": calculation, "prefix": "pwscf", "outdir": "./tmp",
                    "pseudo_dir": str(Path(cfg.qe.pseudo_dir).resolve()), "tprnfor": True,
                    "tstress": True, "disk_io": "low"},
        "system": {"ecutwfc": wfc, "ecutrho": rho, "occupations": "fixed"},
        "electrons": {"conv_thr": float(cfg.qe.conv_thr_per_atom) * nat, "mixing_beta": 0.4},
    }
    if nbnd:
        data["system"]["nbnd"] = int(nbnd)
    if calculation in ("relax", "vc-relax"):
        data["control"].update({"forc_conv_thr": 1e-4, "etot_conv_thr": 1e-5 * nat, "nstep": 100})
        data["ions"] = {"ion_dynamics": "bfgs"}
    if calculation == "vc-relax":
        data["cell"] = {"cell_dynamics": "bfgs", "press_conv_thr": 0.5, "cell_dofree": "all"}
    for k, v in (overrides or {}).items():
        if not k.startswith("_"):
            _set(data, k, v)
    pseudos = {el: table[el]["file"] for el in set(atoms.get_chemical_symbols())}
    write(path, atoms, format="espresso-in", input_data=data, pseudopotentials=pseudos,
          kpts=kmesh(atoms, kspacing))
    text = path.read_text()
    # ASE writes every namelist; older pw.x versions reject unknown empty ones.
    for nl in ("FCP", "RISM") + (() if calculation in ("relax", "vc-relax") else ("IONS",)) + \
              (() if calculation == "vc-relax" else ("CELL",)):
        text = re.sub(rf"&{nl}\s*\n/\s*\n", "", text)
    path.write_text(text)


def parse_pw(text: str) -> dict:
    out: dict = {"job_done": "JOB DONE" in text, "errors": []}
    e = re.findall(r"!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", text)
    if e:
        out["energy_ev"] = float(e[-1]) * RY_TO_EV
    m = re.findall(r"highest occupied, lowest unoccupied level \(ev\):\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", text)
    if m:
        homo, lumo = map(float, m[-1])
        out.update(homo_ev=homo, lumo_ev=lumo, gap_ev=lumo - homo)
    m = re.findall(r"highest occupied level \(ev\):\s+(-?\d+\.\d+)", text)
    if m and "homo_ev" not in out:
        out["homo_ev"] = float(m[-1])
    m = re.search(r"number of electrons\s+=\s+(\d+\.\d+)", text)
    if m:
        out["n_electrons"] = float(m.group(1))
    p = re.findall(r"P=\s*(-?\d+\.\d+)", text)
    if p:
        out["pressure_kbar"] = float(p[-1])
    if "convergence NOT achieved" in text:
        out["errors"].append("scf_not_converged")
    if re.search(r"Error in routine c?[dr]iaghg|S matrix not positive definite|problems computing cholesky", text):
        out["errors"].append("cholesky")
    if "The maximum number of steps has been reached" in text:
        out["errors"].append("relax_not_converged")
    if re.search(r"bfgs failed|history already reset at previous step", text):
        out["errors"].append("bfgs_failed")
    if "TIMEOUT" in text:
        out["errors"].append("timeout")
    if not out["job_done"] and not out["errors"]:
        out["errors"].append("crash")
    return out


# ---------------------------------------------------------------- self-healing
FIX_LADDER = {
    "scf_not_converged": [{"electrons.mixing_beta": 0.2, "electrons.electron_maxstep": 300},
                          {"electrons.mixing_beta": 0.1, "electrons.mixing_mode": "local-TF",
                           "electrons.electron_maxstep": 500}],
    "cholesky": [{"electrons.diagonalization": "cg"}, {"electrons.diagonalization": "ppcg"}],
    "relax_not_converged": [{"_restart": True, "control.nstep": 200}],
    "bfgs_failed": [{"_restart": True, "ions.trust_radius_ini": 0.2, "control.nstep": 200}],
    "crash": [{"electrons.diagonalization": "cg"}],
    "timeout": [],
}


class QE:
    def __init__(self, cfg, runner: Runner, memory=None, tier: str = "high"):
        self.cfg = cfg
        self.runner = runner
        self.memory = memory
        self.tier = tier
        self.exe = cfg.executables

    def _family(self, atoms: Atoms) -> str:
        return "-".join(sorted(set(atoms.get_chemical_symbols())))

    def run_pw(self, atoms: Atoms, wdir: Path, calculation: str, nbnd: int | None = None,
               tag: str = "") -> tuple[dict, Atoms, dict]:
        """Run pw.x with retries. Returns (parsed output, final atoms, run info)."""
        wdir = Path(wdir)
        wdir.mkdir(parents=True, exist_ok=True)
        family = self._family(atoms)
        tool = f"pw.{calculation}"
        overrides: dict = {}
        if self.memory:
            for known in self.memory.known_fixes(family, tool):
                overrides.update(known["fix"])          # apply proven fixes up front
        info = {"attempts": [], "core_hours": 0.0, "seconds": 0.0}
        current = atoms
        tried: dict[str, int] = {}
        last_sig, last_fix = None, None
        for attempt in range(int(self.cfg.compute.max_retries) + 1):
            inp, outname = f"pw.{calculation}.{attempt}.in", f"pw.{calculation}.{attempt}.out"
            write_pw(current, wdir / inp, self.cfg, calculation, overrides, nbnd, self.tier)
            res = self.runner.run(self.exe.pw, wdir, inp, outname, tag=f"{tag}-{calculation}")
            info["core_hours"] += res.core_hours
            info["seconds"] += res.seconds
            parsed = parse_pw(res.text())
            info["attempts"].append({"overrides": dict(overrides), "errors": parsed["errors"],
                                     "rc": res.returncode})
            if res.returncode == 0 and parsed["job_done"] and not parsed["errors"]:
                if last_sig and self.memory:
                    self.memory.record_fix(family, tool, last_sig, last_fix, True)
                final = current
                if calculation in ("relax", "vc-relax"):
                    final = read(res.output, format="espresso-out", index=-1)
                info["output"] = str(res.output)
                info["output_sha256"] = sha256(res.output)
                return parsed, final, info
            if last_sig and self.memory:
                self.memory.record_fix(family, tool, last_sig, last_fix, False)
            sig = parsed["errors"][0] if parsed["errors"] else "crash"
            ladder = FIX_LADDER.get(sig, [])
            step = tried.get(sig, 0)
            if step >= len(ladder):
                break
            fix = dict(ladder[step])
            tried[sig] = step + 1
            if fix.pop("_restart", False) and calculation in ("relax", "vc-relax"):
                try:
                    current = read(res.output, format="espresso-out", index=-1)
                except Exception:
                    pass
            overrides.update(fix)
            last_sig, last_fix = sig, fix
        raise JobFailed(f"pw.x {calculation} failed after {len(info['attempts'])} attempts: "
                        f"{info['attempts'][-1]['errors']} (see {wdir})")

    # ------------------------------------------------------------ high-level tasks
    def relax(self, atoms: Atoms, wdir: Path, tag: str = "") -> tuple[Atoms, dict]:
        mode = tier_settings(self.cfg, self.tier)[3]
        if mode == "none":
            return atoms, {"skipped": True, "core_hours": 0.0, "seconds": 0.0}
        parsed, final, info = self.run_pw(atoms, Path(wdir) / "relax", mode, tag=tag)
        info.update({"energy_ev": parsed.get("energy_ev"), "pressure_kbar": parsed.get("pressure_kbar"),
                     "volume_change": final.get_volume() / atoms.get_volume() - 1.0})
        return final, info

    def scf_gap(self, atoms: Atoms, wdir: Path, tag: str = "") -> dict:
        nel = n_electrons(atoms, self.cfg)
        nocc = int(round(nel / 2))
        if abs(nel - 2 * nocc) > 1e-6:
            raise JobFailed("odd electron count: structure is not a closed-shell insulator")
        nbnd = nocc + int(self.cfg.qe.extra_bands)
        parsed, _, info = self.run_pw(atoms, Path(wdir) / "scf", "scf", nbnd=nbnd, tag=tag)
        gap = parsed.get("gap_ev")
        corrected = gap
        if gap is not None and self.cfg.qe.gap_correction == "scissor":
            corrected = gap + float(self.cfg.qe.scissor_ev)
        return {"energy_ev": parsed.get("energy_ev"), "energy_per_atom_ev": parsed["energy_ev"] / len(atoms),
                "gap_pbe_ev": gap, "gap_ev": corrected, "gap_method": f"PBE+{self.cfg.qe.gap_correction}",
                "homo_ev": parsed.get("homo_ev"), "lumo_ev": parsed.get("lumo_ev"), "n_electrons": nel,
                "core_hours": info["core_hours"], "seconds": info["seconds"], "scf_dir": str(Path(wdir) / "scf"),
                "output_sha256": info.get("output_sha256")}

    def dielectric(self, scf_dir: Path, tag: str = "", symbols: list[str] | None = None) -> dict:
        """DFPT at Gamma (ph.x epsil) on a finished SCF, then eps0 from Born charges + force constants."""
        scf_dir = Path(scf_dir)
        (scf_dir / "ph.in").write_text(
            "dielectric\n&inputph\n  prefix='pwscf', outdir='./tmp', fildyn='dyn.G',\n"
            "  tr2_ph=1.0d-14, epsil=.true.\n/\n0.0 0.0 0.0\n")
        res = self.runner.run(self.exe.ph, scf_dir, "ph.in", "ph.out", tag=f"{tag}-ph")
        text = res.text()
        if res.returncode != 0 or "JOB DONE" not in text or not (scf_dir / "dyn.G").exists():
            raise JobFailed(f"ph.x failed in {scf_dir}")
        result = static_dielectric(parse_dyn_gamma(scf_dir / "dyn.G"))
        result.update({"core_hours": res.core_hours, "seconds": res.seconds,
                       "dyn_sha256": sha256(scf_dir / "dyn.G")})
        if symbols:
            by_el: dict[str, list[float]] = {}
            for s, z in zip(symbols, result["zstar_trace"]):
                by_el.setdefault(s, []).append(z)
            result["zstar_by_element"] = {s: float(np.mean(v)) for s, v in by_el.items()}
        if result["unstable_modes_cm1"]:
            result["warning"] = ("imaginary Gamma modes: the structure is dynamically unstable in this "
                                 "phase, so eps0 is not physical")
        return result

    def electrostatic_cube(self, scf_dir: Path, tag: str = "") -> Path:
        """Bare + Hartree potential as a cube file (pp.x plot_num=11), for band-offset lineups."""
        scf_dir = Path(scf_dir)
        (scf_dir / "pp.in").write_text(
            "&inputpp\n  prefix='pwscf', outdir='./tmp', filplot='vbh', plot_num=11\n/\n"
            "&plot\n  iflag=3, output_format=6, fileout='vbh.cube'\n/\n")
        res = self.runner.run(self.exe.pp, scf_dir, "pp.in", "pp.out", use_stdin=True, tag=f"{tag}-pp")
        cube = scf_dir / "vbh.cube"
        if res.returncode != 0 or not cube.exists():
            raise JobFailed(f"pp.x failed in {scf_dir}")
        return cube

    def cleanup(self, scf_dir: Path) -> None:
        shutil.rmtree(Path(scf_dir) / "tmp", ignore_errors=True)
