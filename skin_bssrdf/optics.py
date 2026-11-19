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
Optical properties of human skin layers (Donner & Jensen 2006, Section 3.3 - 3.5).

Implements Equations (3)-(8) from "A Spectral BSSRDF for Shading Human Skin":
- Eq. (3): Eumelanin spectral absorption coefficient sigma_a^em(lambda) [mm^-1]
- Eq. (4): Pheomelanin spectral absorption coefficient sigma_a^pm(lambda) [mm^-1]
- Eq. (5): Baseline skin tissue absorption coefficient sigma_a^baseline(lambda) [mm^-1]
- Eq. (6): Total epidermis spectral absorption sigma_a^epi(lambda) [mm^-1]
- Eq. (7): Total dermis spectral absorption sigma_a^derm(lambda) [mm^-1]
- Eq. (8): Reduced scattering coefficient sigma_s'(lambda) [mm^-1] (scaled in the dermis)

Two sets of optical constants are available through `SkinParameters.optics_model`. Both use
Equations (3)-(8) unchanged in form; they differ only in the scattering amplitudes, the
dermis/epidermis scattering ratio, the epidermis thickness and the surface specular scale:

- `"calibrated"` (default): constants fitted to measured human skin, the NIST Reference Data Set
  of Human Skin Reflectance (Cooksey, Allen & Tsai 2017; 100 subjects), by jointly fitting
  per-subject (Cm, Bm, Ch) and the global constants to the measured 400-700 nm spectra with
  the physically consistent "matched" boundary and a plain Fresnel surface (rho_s = 1).
  Mean color error over the 100 subjects: 0.77 dE*ab (max 2.90) under D65.
  See `skin_bssrdf.calibration`.
- `"paper"`: the constants published in the paper (Eq. 8 amplitudes, 50% dermal scattering,
  0.25 mm epidermis, rho_s = 0.3).

The fit favors an epidermis as thin as the multipole model allows: its thickness is bounded
below by the depth of the multipole source, 1/sigma_t (`max_epidermis_source_depth`), which must
lie inside the slab for every Cm >= 0. The calibrated thickness (61.6 um) sits 1% above that
limit. Because of this thinner epidermis a given melanin optical depth needs a larger Cm than
with the paper constants (about 4x): the NIST subjects span Cm ~ 1% - 38%.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import numpy as np

from .spectral_data import (
    WAVELENGTHS_NM,
    SIGMA_A_OXY_HB_MM_INV,
    SIGMA_A_DEOXY_HB_MM_INV,
)

OpticsModel = Literal["calibrated", "paper"]


@dataclass(frozen=True)
class OpticsConstants:
    """
    Global optical constants of the two-layer skin model.

    Attributes:
        a_mie: Mie amplitude of the epidermal reduced scattering, sigma_s' = a_mie * lambda^-0.22 + ...
        a_ray: Rayleigh amplitude of the epidermal reduced scattering, ... + a_ray * lambda^-4.
        dermis_scattering_ratio: sigma_s'^derm / sigma_s'^epi.
        d_epi: Epidermis thickness [mm].
        rho_s: Surface specular scale of the Torrance-Sparrow term (1.0 = plain Fresnel).
    """

    a_mie: float
    a_ray: float
    dermis_scattering_ratio: float
    d_epi: float
    rho_s: float


# Constants published in Donner & Jensen (2006), Eq. (8) and Sections 3.1 / 3.5.
PAPER_OPTICS = OpticsConstants(a_mie=14.74, a_ray=2.2e11, dermis_scattering_ratio=0.5, d_epi=0.25, rho_s=0.3)

# Constants calibrated against the NIST Reference Data Set of Human Skin Reflectance
# (see `skin_bssrdf.calibration.calibrate_optics`).
CALIBRATED_OPTICS = OpticsConstants(a_mie=69.0, a_ray=9.643e9, dermis_scattering_ratio=0.6804, d_epi=0.0616, rho_s=1.0)

OPTICS_CONSTANTS: dict[str, OpticsConstants] = {"calibrated": CALIBRATED_OPTICS, "paper": PAPER_OPTICS}


@dataclass(frozen=True)
class SkinParameters:
    """
    Parameters controlling the spectral BSSRDF skin model (Table 1 of Donner & Jensen 2006).

    Attributes:
        Cm: Melanin volume fraction in the epidermis (range: 0.0 - 0.5).
        Bm: Melanin type blend between eumelanin (1.0) and pheomelanin (0.0) (range: 0.0 - 1.0).
        Ch: Hemoglobin volume fraction in the dermis (typical range: 0.001 - 0.2).
        rho_s: Surface specular scale of the Torrance-Sparrow term ("oiliness"). `None` selects
            the value of the optics model (calibrated: 1.0, i.e. plain Fresnel; paper: 0.3).
        gamma: Blood oxygenation ratio in the dermis (fixed at 0.75 in Section 3.4).
        d_epi: Thickness of the epidermis in mm. `None` selects the value of the optics model
            (calibrated: 0.0616 mm; paper: 0.25 mm).
        eta: Index of refraction of skin (fixed at 1.4 in Section 3.5).
        roughness: Beckmann microfacet RMS slope sigma (fixed at 0.35 in Section 3.1).
        optics_model: `"calibrated"` (default) or `"paper"` constants; see module docstring.

    Note: `rho_s` and `d_epi` are resolved at construction, so `dataclasses.replace(p,
    optics_model="paper")` keeps the previous model's values; pass `rho_s=None, d_epi=None`
    as well to re-resolve them for the new model.
    """

    Cm: float = 0.03
    Bm: float = 0.7
    Ch: float = 0.03
    rho_s: float | None = None
    gamma: float = 0.75
    d_epi: float | None = None
    eta: float = 1.4
    roughness: float = 0.35
    optics_model: OpticsModel = "calibrated"

    def __post_init__(self) -> None:
        if self.optics_model not in OPTICS_CONSTANTS:
            raise ValueError(f"Unknown optics_model: {self.optics_model!r}")
        consts = OPTICS_CONSTANTS[self.optics_model]
        if self.rho_s is None:
            object.__setattr__(self, "rho_s", consts.rho_s)
        if self.d_epi is None:
            object.__setattr__(self, "d_epi", consts.d_epi)

    @property
    def constants(self) -> OpticsConstants:
        return OPTICS_CONSTANTS[self.optics_model]


@dataclass(frozen=True)
class LayerOptics:
    """Computed spectral optical properties for the epidermis and dermis."""

    wavelengths_nm: np.ndarray
    sigma_a_epi: np.ndarray
    sigma_sp_epi: np.ndarray
    sigma_a_derm: np.ndarray
    sigma_sp_derm: np.ndarray


def sigma_a_eumelanin(wavelengths_nm: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """
    Equation (3): Spectral absorption coefficient of eumelanin [mm^-1].
        sigma_a^em(lambda) = 6.6e10 * lambda^-3.33
    """
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    return 6.6e10 * np.power(lam, -3.33)


def sigma_a_pheomelanin(wavelengths_nm: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """
    Equation (4): Spectral absorption coefficient of pheomelanin [mm^-1].
        sigma_a^pm(lambda) = 2.9e14 * lambda^-4.75
    """
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    return 2.9e14 * np.power(lam, -4.75)


def sigma_a_baseline(wavelengths_nm: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
    """
    Equation (5): Baseline skin absorption from small-scale tissues [mm^-1].
        sigma_a^baseline(lambda) = 0.0244 + 8.53 * exp(-(lambda - 154) / 66.2)
    """
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    return 0.0244 + 8.53 * np.exp(-(lam - 154.0) / 66.2)


def sigma_a_epidermis(
    Cm: float,
    Bm: float,
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> np.ndarray:
    """
    Equation (6): Total spectral absorption coefficient of the epidermis [mm^-1].
        sigma_a^epi(lambda) = Cm * (Bm * sigma_a^em + (1 - Bm) * sigma_a^pm)
                              + (1 - Cm) * sigma_a^baseline
    """
    s_em = sigma_a_eumelanin(wavelengths_nm)
    s_pm = sigma_a_pheomelanin(wavelengths_nm)
    s_base = sigma_a_baseline(wavelengths_nm)
    return Cm * (Bm * s_em + (1.0 - Bm) * s_pm) + (1.0 - Cm) * s_base


def sigma_a_dermis(
    Ch: float,
    gamma: float = 0.75,
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> np.ndarray:
    """
    Equation (7): Total spectral absorption coefficient of the dermis [mm^-1].
        sigma_a^derm(lambda) = Ch * (gamma * sigma_a^oxy + (1 - gamma) * sigma_a^deoxy)
                               + (1 - Ch) * sigma_a^baseline
    """
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    if np.array_equal(lam, WAVELENGTHS_NM):
        s_oxy = SIGMA_A_OXY_HB_MM_INV
        s_deoxy = SIGMA_A_DEOXY_HB_MM_INV
    else:
        if lam.min() < WAVELENGTHS_NM[0] or lam.max() > WAVELENGTHS_NM[-1]:
            raise ValueError("sigma_a_dermis: tabulated hemoglobin data cover 400-700 nm only")
        s_oxy = np.interp(lam, WAVELENGTHS_NM, SIGMA_A_OXY_HB_MM_INV)
        s_deoxy = np.interp(lam, WAVELENGTHS_NM, SIGMA_A_DEOXY_HB_MM_INV)
    s_base = sigma_a_baseline(lam)
    return Ch * (gamma * s_oxy + (1.0 - gamma) * s_deoxy) + (1.0 - Ch) * s_base


def sigma_sp_epidermis(
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
    *,
    a_mie: float = PAPER_OPTICS.a_mie,
    a_ray: float = PAPER_OPTICS.a_ray,
) -> np.ndarray:
    """
    Equation (8): Spectral reduced scattering coefficient of the epidermis [mm^-1].
        sigma_s'(lambda) = a_mie * lambda^-0.22 + a_ray * lambda^-4
    with the paper's amplitudes a_mie = 14.74 and a_ray = 2.2e11 by default (the default skin
    model uses `CALIBRATED_OPTICS` instead, see `compute_layer_optics`).
    """
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    return a_mie * np.power(lam, -0.22) + a_ray * np.power(lam, -4.0)


def sigma_sp_dermis(
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
    *,
    ratio: float = PAPER_OPTICS.dermis_scattering_ratio,
    a_mie: float = PAPER_OPTICS.a_mie,
    a_ray: float = PAPER_OPTICS.a_ray,
) -> np.ndarray:
    """
    Section 3.5: Reduced scattering coefficient in the dermis, `ratio` times the epidermal
    value of Equation (8). Defaults are the paper's constants (50%, Eq. 8 amplitudes); the
    default skin model uses `CALIBRATED_OPTICS` instead (see `compute_layer_optics`).
    """
    return ratio * sigma_sp_epidermis(wavelengths_nm, a_mie=a_mie, a_ray=a_ray)


def max_epidermis_source_depth(
    consts: OpticsConstants,
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> float:
    """
    Largest depth of the multipole real source in the epidermis, max over lambda of
    1 / sigma_t^epi(lambda), for Cm in [0, 0.5] and any Bm. Melanin absorbs more than the
    baseline at every wavelength, so the maximum is reached at Cm = 0.

    The multipole model of a finite slab is only valid when this depth is smaller than the slab
    thickness (the source must lie inside the slab), so `consts.d_epi` must exceed it.
    """
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    sigma_t = sigma_a_baseline(lam) + sigma_sp_epidermis(lam, a_mie=consts.a_mie, a_ray=consts.a_ray)
    return float(np.max(1.0 / sigma_t))


def compute_layer_optics(
    params: SkinParameters,
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> LayerOptics:
    """
    Compute all spectral absorption and reduced scattering coefficients for both skin layers
    (Equations 3-8 with the constants of `params.optics_model`).
    """
    lam = np.asarray(wavelengths_nm, dtype=np.float64)
    consts = params.constants
    return LayerOptics(
        wavelengths_nm=lam,
        sigma_a_epi=sigma_a_epidermis(params.Cm, params.Bm, lam),
        sigma_sp_epi=sigma_sp_epidermis(lam, a_mie=consts.a_mie, a_ray=consts.a_ray),
        sigma_a_derm=sigma_a_dermis(params.Ch, params.gamma, lam),
        sigma_sp_derm=sigma_sp_dermis(lam, ratio=consts.dermis_scattering_ratio, a_mie=consts.a_mie, a_ray=consts.a_ray),
    )
