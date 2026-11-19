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
Surface reflection model using the Torrance-Sparrow microfacet BRDF
(Donner & Jensen 2006, Section 3.1; Donner & Jensen 2005, Section 2.4).

Implements:
- Equation (1): Torrance-Sparrow BRDF with Beckmann distribution D, Cook-Torrance
  geometric attenuation G, and exact unpolarized dielectric Fresnel term F.
- Equation (2): Directional-hemispherical reflectance rho_dr(omega_i) via numerical
  integration over the outgoing hemisphere.
- Diffuse Fresnel reflectance F_dr(eta) polynomial approximation (Egan et al. 1973,
  Donner & Jensen 2005 Eq. 8) and rough-surface diffuse reflectance rho_d.
"""

from __future__ import annotations
from functools import lru_cache
import numpy as np


def fresnel_dielectric(cos_theta_i: np.ndarray | float, eta: float = 1.4) -> np.ndarray:
    """
    Exact unpolarized Fresnel reflectance F for a dielectric interface with relative
    index of refraction `eta = eta_t / eta_i`.
    """
    c = np.clip(np.asarray(cos_theta_i, dtype=np.float64), 0.0, 1.0)
    g2 = eta * eta - 1.0 + c * c
    # Handle total internal reflection if eta < 1 and g2 <= 0
    tir = g2 <= 0.0
    g = np.sqrt(np.maximum(g2, 1e-12))
    term1 = (g - c) / (g + c)
    term2 = (c * (g + c) - 1.0) / (c * (g - c) + 1.0)
    F = 0.5 * (term1 * term1) * (1.0 + term2 * term2)
    return np.where(tir, 1.0, F)


def diffuse_fresnel_reflectance(eta: float = 1.4) -> float:
    """
    Diffuse Fresnel reflectance F_dr approximated by Egan et al. (1973) polynomial
    expansions (Donner & Jensen 2005, Equation 8).
    """
    if np.isclose(eta, 1.0):
        return 0.0
    if eta < 1.0:
        return (
            -0.4399
            + 0.7099 / eta
            - 0.3319 / (eta * eta)
            + 0.0636 / (eta * eta * eta)
        )
    return (
        -1.4399 / (eta * eta)
        + 0.7099 / eta
        + 0.6681
        + 0.0636 * eta
    )


def beckmann_ndf(cos_theta_h: np.ndarray | float, sigma: float = 0.35) -> np.ndarray:
    """
    Beckmann microfacet normal distribution function D(h, sigma) [Cook & Torrance 1982].
        D = exp(-tan^2(theta_h) / sigma^2) / (pi * sigma^2 * cos^4(theta_h))
    """
    ch = np.clip(np.asarray(cos_theta_h, dtype=np.float64), 1e-7, 1.0)
    ch2 = ch * ch
    ch4 = ch2 * ch2
    tan2 = (1.0 - ch2) / ch2
    return np.exp(-tan2 / (sigma * sigma)) / (np.pi * sigma * sigma * ch4)


def cook_torrance_geometry(
    n_dot_i: np.ndarray,
    n_dot_o: np.ndarray,
    n_dot_h: np.ndarray,
    o_dot_h: np.ndarray,
) -> np.ndarray:
    """
    Cook-Torrance V-cavity geometric shadowing/masking function G(omega_o, omega_i).
        G = min(1, 2(n.h)(n.o)/(o.h), 2(n.h)(n.i)/(o.h))
    """
    denom = np.maximum(o_dot_h, 1e-7)
    g1 = 2.0 * n_dot_h * n_dot_o / denom
    g2 = 2.0 * n_dot_h * n_dot_i / denom
    return np.minimum(1.0, np.minimum(g1, g2))


def torrance_sparrow_brdf(
    cos_theta_i: np.ndarray | float,
    cos_theta_o: np.ndarray | float,
    delta_phi: np.ndarray | float,
    *,
    rho_s: float,
    sigma: float = 0.35,
    eta: float = 1.4,
) -> np.ndarray:
    """
    Equation (1): Torrance-Sparrow microfacet BRDF evaluated for incident polar cosine
    `cos_theta_i`, exitant polar cosine `cos_theta_o`, and relative azimuth `delta_phi`.

        f_r,TS = rho_s * F * D * G / (4 * (omega_i . n) * (omega_o . n))
    """
    if rho_s <= 0.0:
        return np.zeros_like(np.broadcast_arrays(cos_theta_i, cos_theta_o, delta_phi)[0], dtype=np.float64)

    mu_i = np.clip(np.asarray(cos_theta_i, dtype=np.float64), 1e-6, 1.0)
    mu_o = np.clip(np.asarray(cos_theta_o, dtype=np.float64), 1e-6, 1.0)
    dphi = np.asarray(delta_phi, dtype=np.float64)

    sin_i = np.sqrt(np.maximum(0.0, 1.0 - mu_i * mu_i))
    sin_o = np.sqrt(np.maximum(0.0, 1.0 - mu_o * mu_o))

    # Dot product between omega_i and omega_o:
    # omega_i = (sin_i cos(dphi), sin_i sin(dphi), mu_i)
    # omega_o = (sin_o, 0, mu_o)
    i_dot_o = sin_i * sin_o * np.cos(dphi) + mu_i * mu_o

    # Half vector length ||omega_i + omega_o|| = sqrt(2 + 2 * (omega_i . omega_o))
    h_norm = np.sqrt(np.maximum(1e-12, 2.0 + 2.0 * i_dot_o))
    n_dot_h = (mu_i + mu_o) / h_norm
    o_dot_h = 0.5 * h_norm  # since (omega_o . (omega_i + omega_o)) / h_norm = (1 + i_dot_o) / h_norm = h_norm / 2

    F = fresnel_dielectric(o_dot_h, eta=eta)
    D = beckmann_ndf(n_dot_h, sigma=sigma)
    G = cook_torrance_geometry(mu_i, mu_o, n_dot_h, o_dot_h)

    return rho_s * (F * D * G) / (4.0 * mu_i * mu_o)


@lru_cache(maxsize=256)
def _unit_directional_hemispherical_reflectance(
    cos_theta_i_rounded: float,
    sigma: float = 0.35,
    eta: float = 1.4,
    n_quad: int = 48,
) -> float:
    """
    Compute the unscaled (rho_s = 1.0) directional-hemispherical integral of the
    Torrance-Sparrow BRDF using 2D Gauss-Legendre quadrature over the hemisphere:
        integral_{2pi} f_{r,TS}(rho_s=1) * (omega_o . n) d_omega_o
        = 2 * integral_{0}^{pi} d_phi integral_{0}^{1} f_{r,TS} * mu_o d_mu_o
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    # Map [-1, 1] -> [0, 1] for mu_o
    mu_o = 0.5 * (nodes + 1.0)
    w_mu = 0.5 * weights
    # Map [-1, 1] -> [0, pi] for phi
    phi = 0.5 * np.pi * (nodes + 1.0)
    w_phi = 0.5 * np.pi * weights

    mu_grid, phi_grid = np.meshgrid(mu_o, phi, indexing="ij")
    brdf_vals = torrance_sparrow_brdf(
        cos_theta_i=cos_theta_i_rounded,
        cos_theta_o=mu_grid,
        delta_phi=phi_grid,
        rho_s=1.0,
        sigma=sigma,
        eta=eta,
    )
    integrand = brdf_vals * mu_grid
    # Multiply by 2 for symmetry across [0, pi] and [pi, 2*pi]
    integral = 2.0 * float(np.sum(integrand * w_mu[:, None] * w_phi[None, :]))
    return integral


def directional_hemispherical_reflectance(
    cos_theta: float = 1.0,
    *,
    rho_s: float,
    sigma: float = 0.35,
    eta: float = 1.4,
) -> float:
    """
    Equation (2): Average diffuse reflectance rho_dr(x, omega) obtained by integrating
    the Torrance-Sparrow BRDF over the hemisphere.
    """
    if rho_s <= 0.0:
        return 0.0
    mu = float(np.clip(cos_theta, 1e-5, 1.0))
    unit_val = _unit_directional_hemispherical_reflectance(round(mu, 5), round(sigma, 5), round(eta, 5))
    return float(np.clip(rho_s * unit_val, 0.0, 1.0))


@lru_cache(maxsize=64)
def _unit_hemispherical_diffuse_reflectance(
    sigma: float = 0.35,
    eta: float = 1.4,
    n_quad: int = 24,
) -> float:
    """Unscaled (rho_s = 1.0) hemispherical-hemispherical diffuse reflectance integral."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    mu_i = 0.5 * (nodes + 1.0)
    w_mu = 0.5 * weights
    vals = np.array([
        directional_hemispherical_reflectance(float(m), rho_s=1.0, sigma=sigma, eta=eta)
        for m in mu_i
    ])
    return float(2.0 * np.sum(vals * mu_i * w_mu))


def hemispherical_diffuse_reflectance(
    *,
    rho_s: float,
    sigma: float = 0.35,
    eta: float = 1.4,
    n_quad: int = 24,
) -> float:
    """
    Hemispherical-hemispherical diffuse reflectance rho_d for a rough surface
    (Donner & Jensen 2005, Section 2.4):
        rho_d = (1 / pi) * integral_{2pi} rho_dr(omega_i) (omega_i . n) d_omega_i
              = 2 * integral_{0}^{1} rho_dr(mu_i) * mu_i d_mu_i
    """
    if rho_s <= 0.0:
        return 0.0
    unit_rho_d = _unit_hemispherical_diffuse_reflectance(round(sigma, 5), round(eta, 5), n_quad)
    return float(np.clip(rho_s * unit_rho_d, 0.0, 1.0))

