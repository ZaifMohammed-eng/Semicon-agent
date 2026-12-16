"""Static dielectric tensor from a Gamma-point QE dynamical-matrix file (ph.x, epsil=.true.).

eps0 = eps_inf + (4*pi/Omega) * sum_m  p_m p_m^T / omega_m^2       (Hartree atomic units)
p_m,a = sum_{s,b} Z*_{s,ab} U_m(s,b) / sqrt(M_s)

Recent dynmat.x versions print eps_inf and the mode frequencies but not eps0, so the agent
computes it here from the force constants and Born effective charges in the fildyn file.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

HA_TO_CM1 = 219474.6313705


def _floats(line: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+\.\d+(?:[EeDd][-+]?\d+)?", line.replace("D", "E"))]


def parse_dyn_gamma(path: str | Path) -> dict:
    lines = Path(path).read_text().splitlines()
    head = lines[2].split()
    ntyp, nat, ibrav = int(head[0]), int(head[1]), int(head[2])
    celldm = [float(x) for x in head[3:9]]
    i = 3
    if ibrav == 0:
        if not lines[i].strip().startswith("Basis"):
            raise ValueError("unexpected dyn header")
        basis = np.array([_floats(lines[i + k]) for k in (1, 2, 3)])
        i += 4
    else:
        raise ValueError("ibrav != 0 not supported: write pw.x inputs with ibrav=0")
    masses = {}
    for _ in range(ntyp):
        m = re.match(r"\s*(\d+)\s+'([^']+)'\s+(\S+)", lines[i])
        masses[int(m.group(1))] = float(m.group(3))
        i += 1
    types = []
    for _ in range(nat):
        types.append(int(lines[i].split()[1]))
        i += 1
    alat = celldm[0]
    omega = abs(np.linalg.det(basis)) * alat ** 3            # bohr^3
    # dynamical matrix block at q = 0
    while "Dynamical" not in lines[i]:
        i += 1
    while not re.match(r"\s*\d+\s+\d+\s*$", lines[i]):
        i += 1
    C = np.zeros((3 * nat, 3 * nat))
    for _ in range(nat * nat):
        a, b = (int(x) for x in lines[i].split())
        for r in range(3):
            vals = _floats(lines[i + 1 + r])
            C[3 * (a - 1) + r, 3 * (b - 1):3 * (b - 1) + 3] = vals[0::2]
        i += 4
    text = "\n".join(lines[i:])
    eps_m = re.search(r"Dielectric Tensor:\s*\n((?:.*\n){3})", text)
    if not eps_m:
        raise ValueError("no dielectric tensor in fildyn: was ph.x run with epsil=.true.?")
    eps_inf = np.array([_floats(l) for l in eps_m.group(1).strip().splitlines()])
    zblocks = re.findall(r"atom #\s+\d+\s*\n((?:.*\n){3})", text[text.find("Effective Charges E-U"):] + "\n")
    Z = np.array([[_floats(l) for l in blk.strip().splitlines()] for blk in zblocks[:nat]])
    return {"nat": nat, "omega_bohr3": omega, "C_ry": C, "masses_ry": [masses[t] for t in types],
            "eps_inf": eps_inf, "zstar": Z}


def static_dielectric(dyn: dict, acoustic_cut_cm1: float = 20.0) -> dict:
    nat = dyn["nat"]
    C = 0.5 * (dyn["C_ry"] + dyn["C_ry"].T) / 2.0               # Ry/bohr^2 -> Ha/bohr^2, symmetrized
    M = np.repeat(np.array(dyn["masses_ry"]) * 2.0, 3)            # Ry mass unit (2 m_e) -> m_e
    Z = dyn["zstar"]
    # acoustic sum rule on Z*: remove the mean
    Z = Z - Z.mean(axis=0, keepdims=True)
    D = C / np.sqrt(np.outer(M, M))
    w2, U = np.linalg.eigh(D)
    freqs = np.sign(w2) * np.sqrt(np.abs(w2)) * HA_TO_CM1
    zt = np.zeros((3, 3 * nat))
    for s in range(nat):
        zt[:, 3 * s:3 * s + 3] = Z[s]                             # rows: field direction a; cols: displacement b
    eps_ion = np.zeros((3, 3))
    modes = []
    for m in range(3 * nat):
        if freqs[m] < acoustic_cut_cm1:
            continue                                              # acoustic (or unstable) modes
        p = zt @ (U[:, m] / np.sqrt(M))
        contrib = np.outer(p, p) / w2[m]
        eps_ion += contrib
        modes.append({"freq_cm1": float(freqs[m]), "strength": float(np.trace(contrib) * 4 * np.pi
                                                                      / dyn["omega_bohr3"] / 3)})
    eps_ion *= 4 * np.pi / dyn["omega_bohr3"]
    eps0 = dyn["eps_inf"] + eps_ion
    unstable = [float(f) for f in freqs if f < -acoustic_cut_cm1]
    return {"eps_inf": dyn["eps_inf"].tolist(), "eps_ion": eps_ion.tolist(), "eps0": eps0.tolist(),
            "k": float(np.trace(eps0) / 3), "k_electronic": float(np.trace(dyn["eps_inf"]) / 3),
            "frequencies_cm1": [float(f) for f in freqs], "modes": modes,
            "zstar_trace": [float(np.trace(dyn["zstar"][s]) / 3) for s in range(nat)],
            "unstable_modes_cm1": unstable}
