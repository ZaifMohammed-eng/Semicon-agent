"""Band offsets by the macroscopic-average lineup method.

VBO = [E_VBM - <V>]_oxide - [E_VBM - <V>]_Si + (<V>_oxide - <V>_Si)_interface
CBO = VBO_with_sign_convention + gap_oxide - gap_Si   (gaps after the same correction)

Inputs: bulk SCF runs of each material (VBM from pw.x, <V> from the pp.x plot_num=11 cube)
and an interface supercell stacked along z with known region bounds (fractional z). Build
and relax the interface model yourself (termination and strain matter); this module only
does the lineup arithmetic.
"""
from __future__ import annotations

import numpy as np
from ase.io.cube import read_cube_data

HA_TO_EV = 27.211386245988
RY_TO_EV = HA_TO_EV / 2


def cube_potential_ev(path) -> tuple[np.ndarray, object]:
    data, atoms = read_cube_data(str(path))
    return data * RY_TO_EV, atoms          # pp.x plot_num=11 writes Ry


def planar_average(data: np.ndarray, axis: int = 2) -> np.ndarray:
    axes = tuple(i for i in range(3) if i != axis)
    return data.mean(axis=axes)


def macroscopic_average(profile: np.ndarray, window_points: int) -> np.ndarray:
    """Running average over one bulk period (periodic boundary)."""
    w = max(1, int(window_points))
    kernel = np.ones(w) / w
    padded = np.concatenate([profile[-w:], profile, profile[:w]])
    return np.convolve(padded, kernel, mode="same")[w:-w]


def region_mean(profile: np.ndarray, zfrac: tuple[float, float]) -> float:
    n = len(profile)
    lo, hi = int(zfrac[0] * n), int(zfrac[1] * n)
    return float(profile[lo:hi].mean())


def valence_band_offset(vbm_ox, vavg_ox, vbm_si, vavg_si, iface_profile_ev, period_points,
                        region_ox, region_si) -> float:
    """Positive VBO means the oxide VBM lies BELOW the Si VBM (usual convention for gate oxides)."""
    macro = macroscopic_average(iface_profile_ev, period_points)
    dv = region_mean(macro, region_ox) - region_mean(macro, region_si)
    ev_ox = vbm_ox - vavg_ox + dv
    ev_si = vbm_si - vavg_si
    return float(ev_si - ev_ox)


def conduction_band_offset(vbo: float, gap_ox: float, gap_si: float) -> float:
    return float(gap_ox - gap_si - vbo)
