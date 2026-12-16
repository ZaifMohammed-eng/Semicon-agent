"""Fast pre-screen. Uses MACE through ASE when installed (pip install mace-torch); otherwise the
caller falls back to a LAMMPS cell relaxation with the configured classical potential."""
from __future__ import annotations

import time

from ase import Atoms


def mace_available() -> bool:
    try:
        import mace.calculators  # noqa: F401
        return True
    except Exception:
        return False


def mace_relax(atoms: Atoms, model: str = "medium", fmax: float = 0.05, steps: int = 300) -> dict:
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from mace.calculators import mace_mp

    t0 = time.time()
    a = atoms.copy()
    a.calc = mace_mp(model=model, default_dtype="float64")
    v0 = a.get_volume()
    opt = FIRE(FrechetCellFilter(a), logfile=None)
    converged = opt.run(fmax=fmax, steps=steps)
    return {"engine": f"mace-mp-{model}", "energy_per_atom_ev": a.get_potential_energy() / len(a),
            "volume_change": a.get_volume() / v0 - 1.0, "converged": bool(converged),
            "atoms": a, "seconds": time.time() - t0}
