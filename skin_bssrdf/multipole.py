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
Two-layer multipole diffusion model and frequency-space Kubelka-Munk convolution
(Donner & Jensen 2005 [DJ05], Sections 2.1 - 2.3; Donner & Jensen 2006, Section 3.2 & 3.6).

Implements:
- Single-layer multipole spatial reflectance R(r) and transmittance T(r) (Eqs. 12, 13, 16 of [DJ05]).
- Exact 2D Fourier / zero-order Hankel transform of the multipole profiles via Sommerfeld's identity.
- Two-layer frequency-space Kubelka-Munk convolution R_12(s) (Eq. 22 of [DJ05]).
- Inverse Hankel transform to recover spatially resolved two-layer reflectance R_12(r, lambda).
- Total diffuse reflectance R_d(lambda) = 2*pi * integral_0^infty R_12(r, lambda) r dr (Eq. 9 of [DJ06]).
"""

from __future__ import annotations
from typing import Literal
import warnings
import numpy as np
from scipy.special import j0

from .brdf import diffuse_fresnel_reflectance
from .optics import SkinParameters, compute_layer_optics
from .spectral_data import WAVELENGTHS_NM

BoundaryMode = Literal["matched", "symmetric_matched"]


def _check_source_inside_slab(ell: np.ndarray, d_mm: float) -> None:
    """The multipole model of a finite slab requires its real source (depth 1/sigma_t) inside it."""
    ell_max = float(np.max(ell))
    if ell_max >= d_mm:
        raise ValueError(
            f"multipole source depth 1/sigma_t = {ell_max:.4g} mm is not inside the slab of thickness "
            f"{d_mm:.4g} mm: the diffusion model is invalid for these parameters (layer too thin or "
            "scattering too low)."
        )


def single_layer_spatial_profile(
    r_mm: np.ndarray | float,
    sigma_a: np.ndarray | float,
    sigma_sp: np.ndarray | float,
    d_mm: float,
    eta_top: float = 1.4,
    eta_bot: float = 1.0,
    n_dipoles: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate the spatial multipole reflectance R(r) and transmittance T(r) [mm^-2]
    of a single homogeneous slab of thickness `d_mm` (Donner & Jensen 2005, Eqs. 12, 13, 16).

    Returns:
        (R, T), each of shape `(len(r_mm), len(sigma_a))` (always 2D).
    """
    r = np.atleast_1d(np.asarray(r_mm, dtype=np.float64))[:, None]       # (N_r, 1)
    sa = np.atleast_1d(np.asarray(sigma_a, dtype=np.float64))[None, :]   # (1, N_lam)
    ssp = np.atleast_1d(np.asarray(sigma_sp, dtype=np.float64))[None, :] # (1, N_lam)

    sigma_t = sa + ssp
    alpha_p = ssp / sigma_t
    sigma_tr = np.sqrt(3.0 * sa * sigma_t)
    D = 1.0 / (3.0 * sigma_t)
    ell = 1.0 / sigma_t

    f_dr_0 = diffuse_fresnel_reflectance(eta_top)
    A_0 = (1.0 + f_dr_0) / (1.0 - f_dr_0)
    zb_0 = 2.0 * A_0 * D

    if np.isinf(d_mm):
        zr = ell
        zv = -ell - 2.0 * zb_0
        dr = np.sqrt(r * r + zr * zr)
        dv = np.sqrt(r * r + zv * zv)
        R = (alpha_p / (4.0 * np.pi)) * (
            zr * (1.0 + sigma_tr * dr) * np.exp(-sigma_tr * dr) / (dr ** 3)
            - zv * (1.0 + sigma_tr * dv) * np.exp(-sigma_tr * dv) / (dv ** 3)
        )
        T = np.zeros_like(R)
        return R, T

    _check_source_inside_slab(ell, d_mm)
    f_dr_d = diffuse_fresnel_reflectance(eta_bot)
    A_d = (1.0 + f_dr_d) / (1.0 - f_dr_d)
    zb_d = 2.0 * A_d * D

    R = np.zeros((r.shape[0], sa.shape[1]), dtype=np.float64)
    T = np.zeros((r.shape[0], sa.shape[1]), dtype=np.float64)

    slab_period = d_mm + zb_0 + zb_d
    for i in range(-n_dipoles, n_dipoles + 1):
        zr = 2.0 * i * slab_period + ell
        zv = 2.0 * i * slab_period - ell - 2.0 * zb_0

        dr = np.sqrt(r * r + zr * zr)
        dv = np.sqrt(r * r + zv * zv)
        R += (alpha_p / (4.0 * np.pi)) * (
            zr * (1.0 + sigma_tr * dr) * np.exp(-sigma_tr * dr) / (dr ** 3)
            - zv * (1.0 + sigma_tr * dv) * np.exp(-sigma_tr * dv) / (dv ** 3)
        )

        dzr = d_mm - zr
        dzv = d_mm - zv
        dr_t = np.sqrt(r * r + dzr * dzr)
        dv_t = np.sqrt(r * r + dzv * dzv)
        T += (alpha_p / (4.0 * np.pi)) * (
            dzr * (1.0 + sigma_tr * dr_t) * np.exp(-sigma_tr * dr_t) / (dr_t ** 3)
            - dzv * (1.0 + sigma_tr * dv_t) * np.exp(-sigma_tr * dv_t) / (dv_t ** 3)
        )

    return R, T


def multipole_profile_hankel(
    s_rad_mm: np.ndarray | float,
    sigma_a: np.ndarray | float,
    sigma_sp: np.ndarray | float,
    d_mm: float,
    eta_top: float = 1.4,
    eta_bot: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate the 2D Fourier / zero-order Hankel transform of the multipole reflectance
    and transmittance profiles at angular spatial frequencies `s_rad_mm` [rad/mm]:

        R_tilde(s) = 2 * pi * integral_0^infty R(r) J_0(s * r) r dr

    By Sommerfeld's identity:
        2 * pi * integral_0^infty [alpha' * z_0 * (1 + sigma_tr * d_0) * exp(-sigma_tr * d_0) / (4*pi*d_0^3)] J_0(s*r) r dr
        = 0.5 * alpha' * sgn(z_0) * exp(-|z_0| * sqrt(sigma_tr^2 + s^2))

    Returns:
        (R_tilde, T_tilde) with shape `(len(s_rad_mm), len(sigma_a))` (or 1D if `s_rad_mm` is scalar).
    """
    scalar_s = np.ndim(s_rad_mm) == 0
    s = np.atleast_1d(np.asarray(s_rad_mm, dtype=np.float64))[:, None]   # (N_s, 1)
    sa = np.atleast_1d(np.asarray(sigma_a, dtype=np.float64))[None, :]   # (1, N_lam)
    ssp = np.atleast_1d(np.asarray(sigma_sp, dtype=np.float64))[None, :] # (1, N_lam)

    sigma_t = sa + ssp
    alpha_p = ssp / sigma_t
    sigma_tr2 = 3.0 * sa * sigma_t
    eff_atten = np.sqrt(sigma_tr2 + s * s)  # (N_s, N_lam)

    D = 1.0 / (3.0 * sigma_t)
    ell = 1.0 / sigma_t

    f_dr_0 = diffuse_fresnel_reflectance(eta_top)
    A_0 = (1.0 + f_dr_0) / (1.0 - f_dr_0)
    zb_0 = 2.0 * A_0 * D

    if np.isinf(d_mm):
        zr = ell
        zv = -ell - 2.0 * zb_0
        R_tilde = 0.5 * alpha_p * (
            np.sign(zr) * np.exp(-np.abs(zr) * eff_atten)
            - np.sign(zv) * np.exp(-np.abs(zv) * eff_atten)
        )
        T_tilde = np.zeros_like(R_tilde)
        if scalar_s:
            return R_tilde[0], T_tilde[0]
        return R_tilde, T_tilde

    _check_source_inside_slab(ell, d_mm)
    f_dr_d = diffuse_fresnel_reflectance(eta_bot)
    A_d = (1.0 + f_dr_d) / (1.0 - f_dr_d)
    zb_d = 2.0 * A_d * D

    R_tilde = np.zeros((s.shape[0], sa.shape[1]), dtype=np.float64)
    T_tilde = np.zeros((s.shape[0], sa.shape[1]), dtype=np.float64)

    # Infinite series of dipoles i in Z ([DJ05] Eq. 12-13), at depths shifted by i * period.
    # Dipoles |i| <= 1 are summed directly. For i >= 2 (and for i <= -2) every source and
    # observation distance has a fixed sign and grows by `period` per step, so their transforms
    # form a geometric series of ratio q = exp(-period * eff_atten), summed in closed form.
    period = 2.0 * (d_mm + zb_0 + zb_d)
    tail = 1.0 / np.maximum(1.0 - np.exp(-period * eff_atten), 1e-15)
    for i in (-2, -1, 0, 1, 2):
        weight = tail if abs(i) == 2 else 1.0
        zr = i * period + ell
        zv = i * period - ell - 2.0 * zb_0
        R_tilde += weight * 0.5 * alpha_p * (
            np.sign(zr) * np.exp(-np.abs(zr) * eff_atten)
            - np.sign(zv) * np.exp(-np.abs(zv) * eff_atten)
        )
        dzr = d_mm - zr
        dzv = d_mm - zv
        T_tilde += weight * 0.5 * alpha_p * (
            np.sign(dzr) * np.exp(-np.abs(dzr) * eff_atten)
            - np.sign(dzv) * np.exp(-np.abs(dzv) * eff_atten)
        )

    if scalar_s:
        return R_tilde[0], T_tilde[0]
    return R_tilde, T_tilde


def two_layer_reflectance_hankel(
    s_rad_mm: np.ndarray | float,
    params: SkinParameters,
    boundary_mode: BoundaryMode = "matched",
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> np.ndarray:
    """
    Compute the frequency-space two-layer skin reflectance profile R_12(s, lambda)
    by convolving the epidermis and dermis multipole responses via Kubelka-Munk theory
    (Donner & Jensen 2005, Equation 22):

        R_12(s) = R_1^+(s) + [T_1^+(s) * R_2(s) * T_1^-(s)] / [1 - R_2(s) * R_1^-(s)]

    Args:
        s_rad_mm: Spatial frequency in rad/mm (scalar or 1D array).
        params: SkinParameters instance.
        boundary_mode:
            - "matched" (default): The epidermis-dermis interface is index-matched (the paper
              assumes a constant index of 1.4 throughout the skin), while the top air-epidermis
              interface has eta = params.eta. Downward (R_1^+, T_1^+) and upward (R_1^-, T_1^-)
              transport through the epidermis use their own entry/exit boundary conditions,
              which is the physically consistent treatment of this asymmetric slab.
            - "symmetric_matched": Literal [DJ05] Eq. (22) with R_1^- = R_1^+ and T_1^- = T_1^+,
              i.e. upward transport reuses the downward boundary conditions. This is an
              approximation for an asymmetric slab; it fits the NIST measured skin spectra
              worse than "matched" (see skin_bssrdf.calibration).
        wavelengths_nm: Wavelength array in nm.
    """
    optics = compute_layer_optics(params, wavelengths_nm=wavelengths_nm)
    R1_pos, T1_pos, R1_neg, T1_neg = epidermis_hankel(
        s_rad_mm,
        optics.sigma_a_epi,
        optics.sigma_sp_epi,
        d_mm=params.d_epi,
        eta=params.eta,
        boundary_mode=boundary_mode,
    )
    # Dermis: semi-infinite, top interface index-matched with the epidermis.
    R2, _ = multipole_profile_hankel(
        s_rad_mm, optics.sigma_a_derm, optics.sigma_sp_derm, d_mm=np.inf, eta_top=1.0, eta_bot=1.0
    )
    return kubelka_munk_combine(R1_pos, T1_pos, R1_neg, T1_neg, R2)


def epidermis_hankel(
    s_rad_mm: np.ndarray | float,
    sigma_a: np.ndarray,
    sigma_sp: np.ndarray,
    d_mm: float,
    eta: float = 1.4,
    boundary_mode: BoundaryMode = "matched",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Hankel-space downward (R_1^+, T_1^+) and upward (R_1^-, T_1^-) multipole profiles of the
    epidermis slab: air/epidermis interface of index `eta` at the top, index-matched
    epidermis/dermis interface at the bottom (see `two_layer_reflectance_hankel`).
    """
    if boundary_mode not in ("matched", "symmetric_matched"):
        raise ValueError(f"Unknown boundary_mode: {boundary_mode!r}")
    R1_pos, T1_pos = multipole_profile_hankel(
        s_rad_mm, sigma_a, sigma_sp, d_mm=d_mm, eta_top=eta, eta_bot=1.0
    )
    if boundary_mode == "symmetric_matched":
        return R1_pos, T1_pos, R1_pos, T1_pos
    # Upward transport: light enters through the matched bottom interface and exits through the
    # top one, i.e. the same slab flipped upside down.
    R1_neg, T1_neg = multipole_profile_hankel(
        s_rad_mm, sigma_a, sigma_sp, d_mm=d_mm, eta_top=1.0, eta_bot=eta
    )
    return R1_pos, T1_pos, R1_neg, T1_neg


def kubelka_munk_combine(
    R1_pos: np.ndarray,
    T1_pos: np.ndarray,
    R1_neg: np.ndarray,
    T1_neg: np.ndarray,
    R2: np.ndarray,
) -> np.ndarray:
    """[DJ05] Eq. (22): R_12 = R_1^+ + T_1^+ R_2 T_1^- / (1 - R_2 R_1^-)."""
    return R1_pos + (T1_pos * R2 * T1_neg) / np.maximum(1.0 - R2 * R1_neg, 1e-12)


def two_layer_total_diffuse_reflectance(
    params: SkinParameters,
    boundary_mode: BoundaryMode = "matched",
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> np.ndarray:
    """
    Equation (9) of Donner & Jensen (2006): Total diffuse reflectance spectrum R_d(lambda).

        R_d(lambda) = 2 * pi * integral_0^infty R_12(r, lambda) r dr = R_12_tilde(s = 0, lambda)
    """
    return two_layer_reflectance_hankel(
        0.0,
        params=params,
        boundary_mode=boundary_mode,
        wavelengths_nm=wavelengths_nm,
    )


def two_layer_spatial_profile(
    r_mm: np.ndarray | float,
    params: SkinParameters,
    boundary_mode: BoundaryMode = "matched",
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
    s_max: float | None = None,
    nodes_per_panel: int = 8,
    s_tol: float = 1e-9,
) -> np.ndarray:
    """
    Reconstruct the spatially resolved two-layer reflectance profile R_12(r, lambda) [mm^-2]
    by combining the exact analytical spatial epidermis reflectance R_1^+(r, lambda) with the
    inverse zero-order Hankel transform of the smooth dermis transmission term:

        R_12(r, lambda) = R_1^+(r, lambda)
                        + (1 / (2 * pi)) * integral_0^infty [R_12_tilde(s) - R_1^+_tilde(s)] J_0(s * r) s ds

    Subtracting R_1^+_tilde(s) in frequency space removes the slowly decaying high-frequency
    epidermis component (which is evaluated analytically in spatial domain), leaving only the
    rapidly decaying dermis transmission term T_1^+ * R_2 * T_1^- / (1 - R_2 * R_1^-).

    Quadrature: composite Gauss-Legendre over [0, s_max] with panels of width
    `min(1, pi / max(r))` rad/mm (at most half a period of J_0(s * max(r))), so the result is
    free of aliasing for every requested radius. When `s_max` is None it is chosen so that the
    integrand |dermis_term(s) * s| has decayed below `s_tol` times its maximum.

    Returns:
        Array of shape `(len(r_mm), len(wavelengths_nm))` (or 1D if `r_mm` is scalar).
    """
    scalar_r = np.ndim(r_mm) == 0
    r = np.atleast_1d(np.asarray(r_mm, dtype=np.float64))  # (N_r,)
    if np.any(r < 0.0):
        raise ValueError("r_mm must be non-negative")

    optics = compute_layer_optics(params, wavelengths_nm=wavelengths_nm)

    # Exact analytical spatial profile for the top layer R_1^+(r, lambda)
    R1_spatial, _ = single_layer_spatial_profile(
        r,
        optics.sigma_a_epi,
        optics.sigma_sp_epi,
        d_mm=params.d_epi,
        eta_top=params.eta,
        eta_bot=1.0,
    )

    def dermis_term(s: np.ndarray) -> np.ndarray:
        """R_12_tilde(s) - R_1^+_tilde(s) = T_1^+ R_2 T_1^- / (1 - R_2 R_1^-), shape (N_s, N_lam)."""
        _, T1_pos, R1_neg, T1_neg = epidermis_hankel(
            s, optics.sigma_a_epi, optics.sigma_sp_epi, d_mm=params.d_epi, eta=params.eta, boundary_mode=boundary_mode
        )
        R2, _ = multipole_profile_hankel(s, optics.sigma_a_derm, optics.sigma_sp_derm, d_mm=np.inf, eta_top=1.0, eta_bot=1.0)
        return T1_pos * R2 * T1_neg / np.maximum(1.0 - R2 * R1_neg, 1e-12)

    if s_max is None:
        # Locate where the integrand has decayed to s_tol of its peak (all wavelengths).
        s_probe = np.concatenate([[0.0], np.geomspace(1e-2, 2000.0, 512)])
        g = np.abs(dermis_term(s_probe) * s_probe[:, None])
        g_max = float(np.max(g))
        if g_max <= 0.0:
            s_max = 1.0
        else:
            significant = np.where(np.any(g >= s_tol * g_max, axis=1))[0]
            last = min(int(significant.max()) + 1, len(s_probe) - 1)
            s_max = float(s_probe[last])
            if last == len(s_probe) - 1:
                warnings.warn(
                    "two_layer_spatial_profile: dermis term has not decayed by s = 2000 rad/mm; "
                    "the profile near r = 0 may be inaccurate.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    r_max = float(np.max(r))
    panel_width = min(1.0, np.pi / r_max) if r_max > 0.0 else 1.0
    n_panels = max(1, int(np.ceil(s_max / panel_width)))
    edges = np.linspace(0.0, s_max, n_panels + 1)
    gl_x, gl_w = np.polynomial.legendre.leggauss(nodes_per_panel)
    half = 0.5 * (edges[1:] - edges[:-1])
    mid = 0.5 * (edges[1:] + edges[:-1])
    s = (mid[:, None] + half[:, None] * gl_x[None, :]).ravel()   # (N_s,)
    ds = (half[:, None] * gl_w[None, :]).ravel()                 # (N_s,)

    # (1 / (2 * pi)) * sum_s J_0(r * s) * dermis_term(s) * s * ds, in chunks of s to bound memory
    # (the kernel J_0(r * s) has N_r x N_s entries).
    R_spatial = R1_spatial.copy()  # (N_r, N_lam)
    chunk = max(1, (1 << 22) // len(r))
    for k in range(0, len(s), chunk):
        s_k, ds_k = s[k:k + chunk], ds[k:k + chunk]
        kernel = j0(r[:, None] * s_k[None, :]) * (s_k * ds_k / (2.0 * np.pi))[None, :]  # (N_r, N_chunk)
        R_spatial += kernel @ dermis_term(s_k)

    # No clamping: the diffusion multipole can legitimately produce tiny negative lobes (observed
    # ~1e-5 of the peak for very high Ch), and clamping would break 2*pi*int R_12 r dr == R_d.
    # Callers that need a non-negative PDF (e.g. Monte Carlo sampling) must clamp themselves.
    if scalar_r:
        return R_spatial[0]
    return R_spatial
