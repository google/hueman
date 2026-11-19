# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Calibration of the skin model against measured human skin reflectance.

Data: NIST Reference Data Set of Human Skin Reflectance (Cooksey, Allen & Tsai, J. Res. NIST
122:26, 2017; https://doi.org/10.18434/M38597): inner right forearm of 100 subjects, measured as
an 8-degree / hemispherical reflectance factor (specular included). The 400-700 nm subset ships in
`skin_bssrdf/data/nist_skin_reflectance_400_700nm.csv`.

Measurement model (specular included, rough Torrance-Sparrow surface, see renderer):
    R_meas(lambda) = rho_dr(8 deg) + (1 - rho_dr(8 deg)) * (1 - rho_d) * R_d(lambda; Cm, Bm, Ch)

`calibrate_optics()` fits per-subject (Cm, Bm, Ch) together with the global constants
(epidermal Mie/Rayleigh amplitudes, dermis/epidermis scattering ratio, epidermis thickness) with a
nested optimization: inner per-subject least squares, outer differential evolution, with rho_s
fixed to 1 (a plain Fresnel surface). The epidermis thickness is constrained to keep the
multipole source inside the epidermis over the whole parameter domain (see
`optics.max_epidermis_source_depth`); the data push it onto that constraint.

The cost is nearly flat along the constraint: `calibrate_optics()` ("matched") converges to
a_mie = 80 and a_ray = 1e9 (both at their bounds) for a spectral cost only 0.7% lower than
`optics.CALIBRATED_OPTICS`, which keeps the previously fitted scattering constants and sets the
thickness 1% above the validity limit. Mean / max dE*ab over the 100 subjects (D65), all
reproducible with `fit_subjects`:
    paper constants, matched ........................................ 6.05 / 9.63
    paper constants, symmetric_matched .............................. 1.82 / 5.89
    calibrate_optics("symmetric_matched") ........................... 1.10 / 3.29
    calibrate_optics("matched") ..................................... 0.78 / 2.90
    CALIBRATED_OPTICS, matched ...................................... 0.77 / 2.90
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.sparse import lil_matrix

from .brdf import directional_hemispherical_reflectance, hemispherical_diffuse_reflectance
from .multipole import BoundaryMode, epidermis_hankel, kubelka_munk_combine, multipole_profile_hankel
from .optics import (
    CALIBRATED_OPTICS,
    OpticsConstants,
    SkinParameters,
    max_epidermis_source_depth,
    sigma_a_baseline,
    sigma_a_eumelanin,
    sigma_a_pheomelanin,
    sigma_sp_epidermis,
)
from .renderer import spectrum_to_xyz, xyz_to_lab
from .spectral_data import SIGMA_A_DEOXY_HB_MM_INV, SIGMA_A_OXY_HB_MM_INV, WAVELENGTHS_NM

NIST_DATA_PATH = Path(__file__).resolve().parent / "data" / "nist_skin_reflectance_400_700nm.csv"
# Fixed model parameters (index of refraction, blood oxygenation, surface roughness) are the
# SkinParameters defaults.
_DEFAULTS = SkinParameters()


def load_nist_skin_reflectance() -> np.ndarray:
    """Measured reflectance factors resampled to `WAVELENGTHS_NM`: array of shape (100, 151)."""
    data = np.loadtxt(NIST_DATA_PATH, delimiter=",", comments="#", skiprows=6)
    wl, refl = data[:, 0], data[:, 1:]
    return np.stack([np.interp(WAVELENGTHS_NM, wl, refl[:, k]) for k in range(refl.shape[1])])


def model_diffuse_reflectance(
    cm: np.ndarray,
    bm: np.ndarray,
    ch: np.ndarray,
    consts: OpticsConstants,
    boundary_mode: BoundaryMode = "matched",
) -> np.ndarray:
    """Vectorized two-layer R_d (Eqs. 3-8, Kubelka-Munk combination) for (n,) parameters -> (n, 151)."""
    cm, bm, ch = (np.atleast_1d(np.asarray(x, dtype=np.float64))[:, None] for x in (cm, bm, ch))
    lam = WAVELENGTHS_NM
    s_base = sigma_a_baseline(lam)
    gamma = _DEFAULTS.gamma
    blood = gamma * SIGMA_A_OXY_HB_MM_INV + (1.0 - gamma) * SIGMA_A_DEOXY_HB_MM_INV
    sa_epi = cm * (bm * sigma_a_eumelanin(lam) + (1.0 - bm) * sigma_a_pheomelanin(lam)) + (1.0 - cm) * s_base
    sa_derm = ch * blood + (1.0 - ch) * s_base
    ssp = sigma_sp_epidermis(lam, a_mie=consts.a_mie, a_ray=consts.a_ray)
    ssp_epi = np.broadcast_to(ssp, sa_epi.shape).ravel()
    ssp_derm = np.broadcast_to(consts.dermis_scattering_ratio * ssp, sa_derm.shape).ravel()
    n = sa_epi.shape[0]
    epi = epidermis_hankel(0.0, sa_epi.ravel(), ssp_epi, consts.d_epi, _DEFAULTS.eta, boundary_mode)
    R2, _ = multipole_profile_hankel(0.0, sa_derm.ravel(), ssp_derm, np.inf, 1.0, 1.0)
    return kubelka_munk_combine(*epi, R2).reshape(n, -1)


def model_measured_reflectance(
    cm: np.ndarray,
    bm: np.ndarray,
    ch: np.ndarray,
    consts: OpticsConstants,
    boundary_mode: BoundaryMode = "matched",
    incidence_deg: float = 8.0,
) -> np.ndarray:
    """Reflectance factor of a directional/hemispherical, specular-included measurement."""
    sigma, eta = _DEFAULTS.roughness, _DEFAULTS.eta
    r_dr = directional_hemispherical_reflectance(np.cos(np.radians(incidence_deg)), rho_s=consts.rho_s, sigma=sigma, eta=eta)
    r_d = hemispherical_diffuse_reflectance(rho_s=consts.rho_s, sigma=sigma, eta=eta)
    return r_dr + (1.0 - r_dr) * (1.0 - r_d) * model_diffuse_reflectance(cm, bm, ch, consts, boundary_mode)


@dataclass(frozen=True)
class SubjectFit:
    """Per-subject fit of (Cm, Bm, Ch) for fixed global optical constants."""

    cm: np.ndarray
    bm: np.ndarray
    ch: np.ndarray
    predicted: np.ndarray
    measured: np.ndarray
    cost: float

    @property
    def delta_e_ab(self) -> np.ndarray:
        """CIE 1976 color difference (D65) between fitted and measured reflectance, per subject."""
        return np.linalg.norm(xyz_to_lab(spectrum_to_xyz(self.predicted)) - xyz_to_lab(spectrum_to_xyz(self.measured)), axis=-1)


def fit_subjects(
    consts: OpticsConstants = CALIBRATED_OPTICS,
    boundary_mode: BoundaryMode = "matched",
    measured: np.ndarray | None = None,
) -> SubjectFit:
    """Least-squares fit of every subject's (Cm, Bm, Ch) to its measured 400-700 nm spectrum."""
    R = load_nist_skin_reflectance() if measured is None else measured
    n, nl = R.shape
    sparsity = lil_matrix((n * nl, 3 * n), dtype=int)
    for i in range(n):
        sparsity[i * nl:(i + 1) * nl, 3 * i:3 * i + 3] = 1

    # Warped unknowns: Cm = 0.5 u^2, Bm = v, Ch = 0.3 w^2
    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = x.reshape(n, 3)
        return 0.5 * p[:, 0] ** 2, p[:, 1], 0.3 * p[:, 2] ** 2

    def resid(x: np.ndarray) -> np.ndarray:
        return (model_measured_reflectance(*unpack(x), consts, boundary_mode) - R).ravel()

    x0 = np.tile([np.sqrt(0.02 / 0.5), 0.5, np.sqrt(0.01 / 0.3)], n)
    lo = np.tile([0.0, 0.0, np.sqrt(1e-4 / 0.3)], n)
    hi = np.ones(3 * n)
    r = least_squares(resid, x0, bounds=(lo, hi), jac_sparsity=sparsity, x_scale="jac", max_nfev=200)
    cm, bm, ch = unpack(r.x)
    return SubjectFit(cm=cm, bm=bm, ch=ch, predicted=R + r.fun.reshape(n, nl), measured=R, cost=float(r.cost))


def calibrate_optics(
    boundary_mode: BoundaryMode = "matched",
    rho_s: float = 1.0,
    min_depth_ratio: float = 1.01,
    maxiter: int = 25,
    seed: int = 1,
) -> tuple[OpticsConstants, SubjectFit]:
    """
    Re-derive `CALIBRATED_OPTICS` (slow: several minutes). Outer differential evolution over
    log10 of (a_mie, a_ray, dermis_scattering_ratio, d_epi / ell_max), followed by Nelder-Mead
    polishing; inner per-subject least squares (`fit_subjects`).

    `ell_max = optics.max_epidermis_source_depth(consts)` is the deepest multipole source in the
    epidermis over the whole parameter domain; parametrizing the thickness as
    `d_epi = ratio * ell_max` with `ratio >= min_depth_ratio > 1` keeps the model valid for every
    Cm in [0, 0.5] and Bm in [0, 1].
    """
    if min_depth_ratio <= 1.0:
        raise ValueError("min_depth_ratio must be > 1 (the multipole source must lie inside the epidermis)")
    R = load_nist_skin_reflectance()
    bounds = [
        (np.log10(3.0), np.log10(80.0)),
        (9.0, 12.0),
        (-1.0, np.log10(6.0)),
        (np.log10(min_depth_ratio), 1.0),
    ]

    def consts_of(z: np.ndarray) -> OpticsConstants:
        a_mie, a_ray, ratio, depth_ratio = 10.0 ** np.asarray(z)
        trial = OpticsConstants(float(a_mie), float(a_ray), float(ratio), 1.0, rho_s)
        d_epi = float(depth_ratio) * max_epidermis_source_depth(trial)
        return OpticsConstants(float(a_mie), float(a_ray), float(ratio), d_epi, rho_s)

    def objective(z: np.ndarray) -> float:
        z = np.clip(z, [b[0] for b in bounds], [b[1] for b in bounds])  # Nelder-Mead is unbounded
        return fit_subjects(consts_of(z), boundary_mode, R).cost

    de = differential_evolution(objective, bounds, maxiter=maxiter, popsize=6, tol=1e-5, seed=seed, polish=False)
    loc = minimize(objective, de.x, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=150))
    z = np.clip(loc.x, [b[0] for b in bounds], [b[1] for b in bounds]) if loc.fun < de.fun else de.x
    consts = consts_of(z)
    return consts, fit_subjects(consts, boundary_mode, R)
