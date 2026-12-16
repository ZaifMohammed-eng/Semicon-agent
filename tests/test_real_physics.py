"""Real pw.x / ph.x / lmp runs (minutes). Opt in with:
   SEMICON_TEST_CONFIG=site.yaml pytest -m slow tests/test_real_physics.py"""
import os
from pathlib import Path

import pytest

from semicon_agent.config import load_config
from semicon_agent.schemas import Candidate
from semicon_agent.tools import structures
from semicon_agent.tools.lammps import LAMMPS
from semicon_agent.tools.qe import QE
from semicon_agent.tools.runner import Runner

pytestmark = pytest.mark.slow
CONF = os.environ.get("SEMICON_TEST_CONFIG")


@pytest.fixture
def real_cfg(tmp_path):
    if not CONF:
        pytest.skip("set SEMICON_TEST_CONFIG to a site config with executables")
    return load_config(CONF, {"workdir": str(tmp_path / "w"),
                              "design_space": {"hosts": ["ZrO2"], "dopants": ["none"], "fractions": [0.0]}})


def test_cubic_zro2_gap_and_born_charge(real_cfg, tmp_path):
    qe = QE(real_cfg, Runner(real_cfg), None, "low")
    atoms, _ = structures.dft_cell(Candidate(host="ZrO2", phase="cubic"))
    gap = qe.scf_gap(atoms, tmp_path / "qe")
    assert 3.0 < gap["gap_pbe_ev"] < 4.0
    d = qe.dielectric(Path(gap["scf_dir"]), symbols=atoms.get_chemical_symbols())
    assert 5.3 < d["zstar_by_element"]["Zr"] < 6.2
    assert not d["unstable_modes_cm1"]


def test_buckingham_zro2_lattice(real_cfg, tmp_path):
    atoms = structures.host_cell("ZrO2", "cubic", primitive_ok=False).repeat((2, 2, 2))
    r = LAMMPS(real_cfg, Runner(real_cfg)).relaxed_volume(atoms, tmp_path / "lmp")
    a = (r["volume_a3"] / 8) ** (1 / 3)
    assert 5.0 < a < 5.2
