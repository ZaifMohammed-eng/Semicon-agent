# semicon-agent

An agent that searches for high-k gate dielectrics with real open-source physics: Quantum ESPRESSO
(pw.x, ph.x) for structure, band gap and the DFPT dielectric constant, and LAMMPS for oxygen
diffusion during the anneal. It implements the revised architecture in the technical specification:

```
Validation before discovery   known-material check -> fidelity calibration -> oracle benchmark
Decision layer                multi-fidelity BO planner (LLM may only set priors) -> guardrails
Physics funnel                MLIP/LAMMPS screen -> QE gap -> DFPT k -> hull -> LAMMPS Arrhenius MD
Critic                        pass / fail / unverified per spec; LLM may only veto
Evidence                      fab gate (LangGraph interrupt) -> release record -> metrology -> DPO pairs
```

A run refuses to start until the validation items in `validation.require` have passed **for the current
QE settings** (the results are stamped with an engine signature: functional, pseudopotentials, cutoffs,
k-spacing).

## Install

Tested with QE 7.6, LAMMPS 22 Jul 2025 and OpenMPI 5 from conda-forge (Linux x86_64; the same packages
exist for macOS arm64).

```bash
mamba env create -f environment.yml
conda activate semicon
pip install -e ".[dev,api,mcp]"      # add ".[mlip]" for MACE screening, ".[pdf]" for PDF retrieval
```

Pseudopotentials: the defaults use the **SSSP efficiency** files. Either

- download SSSP efficiency (tarball + JSON) from Materials Cloud, unpack it, and set
  `qe.pseudo_dir` and `qe.sssp_json` (the JSON then supplies file names and cutoffs), or
- on Ubuntu/Debian, `apt install quantum-espresso-data-sssp` puts the files in
  `/usr/share/espresso/pseudo`, which matches the packaged `qe.pseudo_map`.

Do not use Ubuntu's own `quantum-espresso` 6.7 package: in testing it aborted at start-up
("buffer overflow detected") on every input. Use conda-forge QE.

## Quick start

```bash
cp examples/demo_zro2_hfo2.yaml site.yaml       # edit executables, mpi_prefix, pseudo_dir
semicon-agent -c site.yaml check-tools           # executables + pseudopotentials present?
semicon-agent -c site.yaml validate              # known-material check + calibration (the run gate)
semicon-agent -c site.yaml oracle                # optional: every design point at both tiers
semicon-agent -c site.yaml benchmark             # optional: planners replayed on the oracle
semicon-agent -c site.yaml run                   # runs until done or until the fab gate
semicon-agent -c site.yaml status <run_id>       # shows the audit package when waiting
semicon-agent -c site.yaml decide <run_id> approve --engineer eng-01 --notes "pilot lot"
semicon-agent -c site.yaml metrology wafer.json  # sim-to-real comparison
semicon-agent -c site.yaml export-dpo --out dpo_pairs.jsonl
```

Each run writes `<workdir>/runs/<run_id>/` with `report.md`, `summary.json`, `trace.jsonl` (every job with
input and output SHA-256), per-candidate folders, and `release.json` after approval. Long-term memory is
`<workdir>/memory.sqlite`; LangGraph checkpoints are `<workdir>/checkpoints.sqlite`, so a paused run
survives restarts.

## How each property is computed

| Property | Method | Notes |
| --- | --- | --- |
| Structure | ASE prototypes (fluorite, baddeleyite), substitutional dopants placed by farthest-point selection, O vacancies for charge balance | Smallest supercell that hits the dopant fraction exactly and is charge neutral |
| Lattice, energy | pw.x vc-relax, PBE, SSSP, one cutoff for the whole design space | Same settings everywhere so energies are comparable |
| Band gap | pw.x SCF with extra empty bands (HOMO/LUMO on the k-mesh) | PBE underestimates; optional calibrated scissor. Uncorrected PBE gaps only pass if they already clear the spec |
| k (static ε) | ph.x at Γ with `epsil=.true.`; ε0 = ε∞ + (4π/Ω) Σ_m p_m p_mᵀ / ω_m² from Born charges and force constants | Recent dynmat.x does not print ε0, so the agent computes it; frequencies match dynmat.x. Imaginary Γ modes make k "unverified" |
| E_hull | Linear program over reference phases computed with the same QE settings (monoclinic MO2 built in; dopant oxides from CIFs in `references_dir`) | Missing references leave E_hull unverified |
| O diffusivity | LAMMPS NPT at several high temperatures, per-species MSD, D = slope/6, Arrhenius fit, extrapolation to the anneal temperature with a 95% prediction interval | The MD potential is first checked against the QE lattice (`md.lattice_tolerance`). Melted runs and unresolved D (below the MSD floor) are excluded |
| Band offset | Macroscopic-average lineup (`tools/lineup.py`) from pp.x potentials | Needs an interface model you supply; off by default |

Self-healing: failed pw.x runs are retried with a ladder of fixes (mixing, diagonalization, restart from the
last geometry); LAMMPS runs with lost atoms or PPPM range errors get a smaller time step and a
pre-minimization. Fixes that work are stored in procedural memory and applied up front next time.

## Multi-fidelity planner

Two QE tiers: **low** (no relaxation, coarse k-mesh, 0.75x cutoff) and **high** (full settings). A Gaussian
process over (design point, tier) predicts the high-tier objective; UCB picks points; a point is run at the
low tier first while the GP is still unsure about it, then verified at the high tier. Low-tier results can
fail a spec (by more than the calibrated low-tier error) but can never pass one. With `llm.enabled`, an
OpenAI-compatible model (vLLM, Ollama, llama.cpp) returns bounded priors per design point; it never
chooses candidates.

## Interfaces

- `semicon-agent mcp` serves `check_guardrails`, `qe_gap_and_k`, `lammps_oxygen_diffusion`,
  `start_discovery_run`, `run_status` over MCP (stdio).
- `semicon-agent api` serves `POST /runs`, `GET /runs/{id}`, `POST /runs/{id}/decision`. Decisions need a
  bearer token listed under `api.engineers`; the engineer identity comes from the token.
- Slurm: set `compute.backend: slurm` and the `compute.slurm` block; jobs are submitted with sbatch and
  polled with sacct, and core-hours count against `guardrails.max_core_hours`.

## Tests

```bash
pytest -q                      # 30 fast tests: guardrails, structures, parsers on real QE output,
                               # dielectric math, hull, Arrhenius, critic, planner, benchmark harness,
                               # API auth, MCP tools, GRPO reward, and the full LangGraph loop (stubbed funnel)
SEMICON_TEST_CONFIG=site.yaml pytest -m slow   # 2 tests that run real pw.x/ph.x/lmp jobs
```

## Demo results (real runs, 2 CPU cores)

`examples/demo_results/` holds the outputs of `examples/demo_zro2_hfo2.yaml` (QE 7.6, LAMMPS 22 Jul 2025,
SSSP efficiency, PBE). Total 2.24 core-hours for the run plus 0.25 for validation.

| Step | Result |
| --- | --- |
| Known-material check, cubic ZrO2 | a = 5.114 A, PBE gap 3.32 eV, eps_inf = 5.81, Z*(Zr) = 5.75: all inside the sanity windows, gate opens |
| Fidelity calibration | low-tier error 0.010 eV (gap) and 3.2 (k); high tier costs 3.2x the low tier; Buckingham lattice -0.74% vs QE for ZrO2, none for HfO2 |
| Cubic ZrO2 (high tier) | k = 49.1 (pass), gap 3.32 eV PBE (unverified, no calibrated correction), E_hull 0.072 eV/atom over monoclinic (fail), D_O(673 K) = 1.6e-7 cm2/s from an Arrhenius fit at 1600-2200 K, Ea = 0.27 eV, 95% interval 6.5e-11 to 3.8e-4 (fail) |
| Cubic HfO2 (high tier) | k = 40.6 (pass), gap 3.79 eV PBE (unverified), E_hull 0.091 eV/atom (fail), diffusivity unverified (no Hf parameters in the shipped potential) |
| Outcome | both rejected; design space exhausted after 2 iterations; nothing reached the fab gate |

The rejections are the expected physics: cubic MO2 is metastable relative to monoclinic, and with 2% imposed
O vacancies the rigid-ion model gives vacancy-migration-limited transport (low Ea) that is far faster than the
spec. The low-tier pass in an earlier crashed run was reused from memory, so this run went straight to the
high tier. The cubic eps0 values are larger than LDA literature values because PBE softens the TO mode.
Monoclinic DFPT (12 atoms, 36 modes) took about 2 hours per tier on 2 cores, so the demo leaves monoclinic out
of the search space and uses it only as the hull reference.

## Known limits

- The classical Buckingham potential shipped for ZrO2 and Y–O has no Hf parameters; HfO2 candidates get
  "unverified" diffusivity unless you configure a MACE-enabled LAMMPS (`md.potential.style: mace`) or your
  own potential.
- O diffusivity depends on the vacancy concentration you impose (`md.vacancy_fraction`) for undoped hosts.
- The oracle and the benchmark leave hull and MD out to keep their cost bounded.
- Literature ranges for the known-material check are broad sanity windows; tighten them.
- ALD windows in the precursor table are approximate; replace them with your tool data.
