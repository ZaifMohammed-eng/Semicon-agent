"""Fast tests: no pw.x or lmp needed."""
from pathlib import Path

import numpy as np
import pytest

from semicon_agent import critic, guardrails
from semicon_agent.benchmark import replay
from semicon_agent.planner import MFPlanner, choose_process, design_points, point_key
from semicon_agent.schemas import Candidate
from semicon_agent.tools import structures
from semicon_agent.tools.dielectric import parse_dyn_gamma, static_dielectric
from semicon_agent.tools.hull import e_above_hull
from semicon_agent.tools.lammps import arrhenius, diffusivity
from semicon_agent.tools.lineup import conduction_band_offset, macroscopic_average
from semicon_agent.tools.qe import parse_pw

DATA = Path(__file__).parent / "data"


def cand(**kw):
    base = dict(host="ZrO2", precursors=["TEMAZr"], co_reactant="H2O", deposition_temp_k=523.15,
                anneal_temp_k=673.15)
    base.update(kw)
    return Candidate(**base)


# ---------------------------------------------------------------- guardrails
def test_banned_precursor_is_case_insensitive(cfg):
    g = guardrails.preflight(cand(precursors=["TEMAZr", "ash3"]), cfg)
    assert not g.ok and any("banned" in v for v in g.violations)


def test_pyrophoric_blocked_unless_site_allows(cfg):
    c = cand(host="HfO2", dopant="Al", dopant_fraction=0.125, precursors=["TEMAHf", "TMA"])
    assert any("pyrophoric" in v for v in guardrails.preflight(c, cfg).violations)
    cfg.guardrails.allow_pyrophoric = True
    assert guardrails.preflight(c, cfg).ok


def test_thermal_budget_and_missing_metal(cfg):
    g = guardrails.preflight(cand(deposition_temp_k=700.0), cfg)
    assert any("thermal budget" in v for v in g.violations)
    g = guardrails.preflight(cand(host="Hf0.5Zr0.5O2", precursors=["TEMAZr"]), cfg)
    assert any("no precursor supplies" in v for v in g.violations)


# ---------------------------------------------------------------- structures
@pytest.mark.parametrize("dopant,frac", [("none", 0.0), ("Y", 0.125), ("La", 0.25), ("Si", 0.25)])
def test_dft_cells_are_charge_neutral(dopant, frac):
    for phase in ("cubic", "monoclinic"):
        atoms, info = structures.dft_cell(Candidate(host="HfO2", dopant=dopant, dopant_fraction=frac, phase=phase))
        assert guardrails.postflight_structure(atoms.get_chemical_symbols()).ok
        n_metal = sum(s != "O" for s in atoms.get_chemical_symbols())
        n_dop = atoms.get_chemical_symbols().count(dopant) if dopant != "none" else 0
        assert n_dop == round(frac * n_metal)


def test_mixed_host():
    atoms, _ = structures.dft_cell(Candidate(host="Hf0.5Zr0.5O2", phase="monoclinic"))
    s = atoms.get_chemical_symbols()
    assert s.count("Hf") == s.count("Zr") == 2 and s.count("O") == 8


# ---------------------------------------------------------------- parsers and physics math
def test_pw_parser_on_real_output():
    p = parse_pw((DATA / "zro2_cubic.pw.out").read_text())
    assert p["job_done"] and not p["errors"]
    assert p["gap_ev"] == pytest.approx(15.2846 - 11.9757, abs=1e-4)


def test_dielectric_from_real_dyn_file():
    d = static_dielectric(parse_dyn_gamma(DATA / "zro2_cubic.dyn.G"))
    assert d["k_electronic"] == pytest.approx(5.821, abs=1e-3)
    tos = sorted(f for f in d["frequencies_cm1"] if f > 20)
    assert tos[0] == pytest.approx(213.73, abs=0.1)      # matches dynmat.x
    assert tos[-1] == pytest.approx(546.42, abs=0.1)
    assert d["zstar_trace"][0] == pytest.approx(5.749, abs=1e-3)
    assert d["k"] > d["k_electronic"] and not d["unstable_modes_cm1"]


def test_hull_linear_program():
    refs = [({"Zr": 1 / 3, "O": 2 / 3}, -10.0), ({"Hf": 1 / 3, "O": 2 / 3}, -11.0)]
    syms = ["Zr", "Hf"] + ["O"] * 4
    r = e_above_hull(syms, -10.45, refs)
    assert r["ok"] and r["e_hull_ev"] == pytest.approx(0.05)
    assert not e_above_hull(["La", "O", "O"], -9.0, refs)["ok"]


def test_arrhenius_recovers_parameters():
    ea, d0 = 0.9, 1e-2
    T = np.array([1600.0, 1900.0, 2200.0])
    D = d0 * np.exp(-ea / (8.617333262e-5 * T))
    fit = arrhenius(T, D, 673.15)
    assert fit["ea_ev"] == pytest.approx(ea, rel=1e-6)
    assert fit["d_target_cm2_s"] == pytest.approx(d0 * np.exp(-ea / (8.617333262e-5 * 673.15)), rel=1e-6)


def test_msd_slope_units():
    t = np.linspace(0, 10, 101)               # ps
    msd = 6 * 0.05 * t                         # D = 0.05 A^2/ps = 5e-6 cm^2/s
    assert diffusivity(t, msd) == pytest.approx(5e-6, rel=1e-6)


def test_lineup_math():
    prof = np.concatenate([np.zeros(50), np.ones(50)])
    assert macroscopic_average(prof, 1)[10] == 0.0
    assert conduction_band_offset(2.0, 5.8, 1.1) == pytest.approx(2.7)


# ---------------------------------------------------------------- critic
def test_low_tier_can_fail_but_never_pass(cfg):
    m = {"_fidelity": "low", "band_gap_ev": 6.0, "k": 30.0}
    assert set(critic.evaluate_specs(m, cfg).values()) == {"unverified"}
    m = {"_fidelity": "low", "band_gap_ev": 1.0, "k": 5.0}
    sp = critic.evaluate_specs(m, cfg)
    assert sp["band_gap"] == "fail" and sp["k"] == "fail"


def test_unverified_required_spec_blocks_approval(cfg):
    from semicon_agent.schemas import CandidateResult
    r = CandidateResult(candidate=cand(), metrics={"band_gap_ev": 5.5, "k": 25.0})
    r.specs = critic.evaluate_specs(r.metrics, cfg)
    assert r.specs["diffusivity"] == "unverified" and not critic.approved(r, cfg)
    r.metrics.update(diffusivity_cm2_s=1e-15)
    r.specs = critic.evaluate_specs(r.metrics, cfg)
    assert critic.approved(r, cfg)


def test_diffusivity_interval_straddling_spec_is_unverified(cfg):
    m = {"band_gap_ev": 6, "k": 25, "diffusivity_cm2_s": 5e-13, "diffusivity_interval_cm2_s": [1e-14, 1e-11]}
    assert critic.evaluate_specs(m, cfg)["diffusivity"] == "unverified"


# ---------------------------------------------------------------- planner
def test_design_space_size(cfg):
    assert len(design_points(cfg)) == 54


def test_mf_planner_starts_low_then_verifies_high(cfg):
    pl = MFPlanner(cfg)
    first = pl.propose([], 2)
    assert len(first) == 2 and all(t == "low" for _, t, _ in first)
    p = first[0][0]
    obs = [{"point": p, "tier": "low", "y": 2.5, "failed": False, "passed": False}]
    nxt = dict((point_key(q), t) for q, t, _ in pl.propose(obs, 54))
    assert nxt[point_key(p)] == "high"          # has a low result: next visit is verification


def test_failed_points_not_reproposed(cfg):
    pl = MFPlanner(cfg)
    p = design_points(cfg)[0]
    obs = [{"point": p, "tier": "low", "y": 0.2, "failed": True, "passed": False}]
    assert point_key(p) not in {point_key(q) for q, _, _ in pl.propose(obs, 54)}


def test_llm_priors_shift_ranking(cfg):
    pl = MFPlanner(cfg, multi_fidelity=False)
    target = design_points(cfg)[-1]
    top = pl.propose([], 1, priors={point_key(target): 0.5})[0][0]
    assert point_key(top) == point_key(target)


def test_choose_process_respects_policy(cfg):
    proc = choose_process({"host": "HfO2", "dopant": "Al", "dopant_fraction": 0.125, "phase": "cubic"}, cfg)
    assert "TMA" in proc["precursors"]                  # only Al source; guardrails will block it
    assert proc["anneal_temp_k"] == cfg.guardrails.thermal_budget_k


# ---------------------------------------------------------------- benchmark replay (synthetic oracle)
def test_benchmark_replay_on_synthetic_oracle(cfg):
    """Synthetic oracle (made-up numbers, for testing the harness only)."""
    rng = np.random.default_rng(0)
    pts = {}
    for p in design_points(cfg):
        k = float(rng.uniform(10, 40))
        gap = float(rng.uniform(3, 7))
        pts[point_key(p)] = {"point": p,
                             "high": {"band_gap_ev": gap, "k": k, "unstable_modes_cm1": [], "_fidelity": "high"},
                             "low": {"band_gap_ev": gap + rng.normal(0, 0.6), "k": k + rng.normal(0, 6),
                                     "unstable_modes_cm1": [], "_fidelity": "low"}}
    oracle = {"points": pts}
    for strat in ("random", "low_only", "bo", "mf_bo"):
        r = replay(cfg, oracle, strat, seed=1)
        assert r["spent"] <= cfg.validation.benchmark.budget_evals * cfg.planner.fidelity_cost.high
    assert replay(cfg, oracle, "mf_bo", 1)["false_approvals"] == 0
