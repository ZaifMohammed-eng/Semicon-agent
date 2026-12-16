"""Structure builders: fluorite and baddeleyite MO2 hosts, substitutional doping with
charge-compensating oxygen vacancies, and MD supercells."""
from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.spacegroup import crystal

from ..schemas import OXIDATION, Candidate, host_metals

# Starting lattice parameters only (the DFT stage relaxes them).
CUBIC_A = {"Hf": 5.08, "Zr": 5.12}
# Baddeleyite (P2_1/c) cell parameters and Wyckoff 4e positions, ZrO2-type.
MONO = {
    "Zr": dict(a=5.1505, b=5.2116, c=5.3173, beta=99.23),
    "Hf": dict(a=5.117, b=5.175, c=5.290, beta=99.2),
}
MONO_SITES = [(0.2754, 0.0395, 0.2083), (0.0700, 0.3317, 0.3447), (0.4496, 0.7569, 0.4792)]


class StructureError(ValueError):
    pass


def _avg(table: dict, metals: dict[str, float]):
    return sum(table[m] * w for m, w in metals.items())


def host_cell(host: str, phase: str, primitive_ok: bool = True) -> Atoms:
    metals = host_metals(host)
    for m in metals:
        if m not in CUBIC_A:
            raise StructureError(f"no prototype for host metal {m}")
    m0 = max(metals, key=metals.get)
    if phase == "cubic":
        a = _avg(CUBIC_A, metals)
        prim = primitive_ok and len(metals) == 1
        atoms = bulk(f"{m0}O2", "fluorite", a=a, cubic=not prim)
    elif phase == "monoclinic":
        p = {k: _avg({m: MONO[m][k] for m in metals}, metals) for k in ("a", "b", "c", "beta")}
        atoms = crystal([m0, "O", "O"], basis=MONO_SITES, spacegroup=14,
                        cellpar=[p["a"], p["b"], p["c"], 90, p["beta"], 90])
    else:
        raise StructureError(f"unsupported phase {phase}")
    if len(metals) > 1:
        _mix_host(atoms, metals)
    return atoms


def _metal_indices(atoms: Atoms) -> list[int]:
    return [i for i, s in enumerate(atoms.get_chemical_symbols()) if s != "O"]


def _spread(atoms: Atoms, candidates: list[int], n: int) -> list[int]:
    """Deterministic farthest-point selection of n sites (periodic distances)."""
    if n <= 0:
        return []
    if n > len(candidates):
        raise StructureError("not enough sites")
    chosen = [candidates[0]]
    while len(chosen) < n:
        rest = [c for c in candidates if c not in chosen]
        d = np.array([atoms.get_distances(c, chosen, mic=True).min() for c in rest])
        chosen.append(rest[int(np.argmax(d))])
    return chosen


def _mix_host(atoms: Atoms, metals: dict[str, float]) -> None:
    idx = _metal_indices(atoms)
    order = sorted(metals, key=metals.get, reverse=True)
    counts = {m: int(round(metals[m] * len(idx))) for m in order}
    counts[order[0]] = len(idx) - sum(counts[m] for m in order[1:])
    if any(abs(counts[m] / len(idx) - metals[m]) > 1e-6 for m in order):
        raise StructureError(f"cell with {len(idx)} metal sites cannot represent {metals}")
    remaining = list(idx)
    syms = atoms.get_chemical_symbols()
    for m in order[1:]:
        picked = _spread(atoms, remaining, counts[m])
        for i in picked:
            syms[i] = m
        remaining = [i for i in remaining if i not in picked]
    atoms.set_chemical_symbols(syms)


def dope(atoms: Atoms, dopant: str, fraction: float, extra_vacancy_fraction: float = 0.0) -> Atoms:
    atoms = atoms.copy()
    syms = atoms.get_chemical_symbols()
    metal_idx = _metal_indices(atoms)
    n_dop = int(round(fraction * len(metal_idx)))
    if dopant != "none" and n_dop > 0:
        if abs(n_dop / len(metal_idx) - fraction) > 1e-6:
            raise StructureError(f"{len(metal_idx)} metal sites cannot give fraction {fraction}")
        for i in _spread(atoms, metal_idx, n_dop):
            syms[i] = dopant
        atoms.set_chemical_symbols(syms)
    charge = sum(OXIDATION[s] for s in atoms.get_chemical_symbols())
    if charge > 0:
        raise StructureError("excess positive charge needs O interstitials (unsupported)")
    deficit = -charge
    if deficit % 2:
        raise StructureError("odd charge deficit: O vacancies cannot compensate")
    n_vac = int(deficit // 2)
    o_idx = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "O"]
    n_vac += int(round(extra_vacancy_fraction * len(o_idx)))
    if n_vac:
        start = len(o_idx) // 2   # start away from the first dopant
        vac = _spread(atoms, o_idx[start:] + o_idx[:start], n_vac)
        del atoms[sorted(vac, reverse=True)]
    return atoms


SUPERCELLS = [(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2), (3, 2, 2), (3, 3, 2), (3, 3, 3)]


def dft_cell(cand: Candidate) -> tuple[Atoms, dict]:
    """Smallest cell that represents the candidate composition exactly and stays charge neutral."""
    if cand.dopant == "none" or cand.dopant_fraction == 0.0:
        atoms = host_cell(cand.host, cand.phase, primitive_ok=True)
        return atoms, {"supercell": [1, 1, 1], "n_atoms": len(atoms)}
    base = host_cell(cand.host, cand.phase, primitive_ok=False)
    last_err = None
    for rep in SUPERCELLS:
        try:
            atoms = dope(base.repeat(rep), cand.dopant, cand.dopant_fraction)
            return atoms, {"supercell": list(rep), "n_atoms": len(atoms)}
        except StructureError as err:
            last_err = err
    raise StructureError(f"no supercell up to 3x3x3 fits {cand.chem_key}: {last_err}")


def md_cell(cand: Candidate, reps, extra_vacancy_fraction: float) -> tuple[Atoms, dict]:
    base = host_cell(cand.host, cand.phase, primitive_ok=False).repeat(tuple(reps))
    frac = 0.0 if cand.dopant == "none" else cand.dopant_fraction
    atoms = dope(base, cand.dopant, frac, extra_vacancy_fraction)
    q = sum(OXIDATION[s] for s in atoms.get_chemical_symbols())
    return atoms, {"n_atoms": len(atoms), "background_charge": q}


def scale_to(atoms: Atoms, reference: Atoms) -> Atoms:
    """Rescale atoms isotropically so its volume per formula matches a relaxed reference."""
    out = atoms.copy()
    v_ref = reference.get_volume() / len(reference)
    v_now = out.get_volume() / len(out)
    out.set_cell(out.cell * (v_ref / v_now) ** (1 / 3), scale_atoms=True)
    return out
