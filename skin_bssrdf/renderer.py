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
Spectral-to-sRGB colorimetry and 2D white-furnace skin patch renderer
(Donner & Jensen 2006, Section 3.1, 3.6, and 4).

Supports:
1. CIE 1931 2-degree XYZ integration under CIE Standard Illuminant D65 and conversion
   to standard sRGB (IEC 61966-2-1).
2. Configurable white-furnace surface specular modes (`attenuate_only`, `full_furnace`,
   `curved_patch`) to inspect both pure subsurface skin tones and oiliness desaturation.
3. Full 2D spatial BSSRDF rendering via 2D frequency-space / radial convolution and
   Monte Carlo radial profile sampling (demonstrating subsurface red color bleeding).
"""

from __future__ import annotations
from typing import Literal
import warnings
import numpy as np

from .brdf import (
    beckmann_ndf,
    cook_torrance_geometry,
    directional_hemispherical_reflectance,
    fresnel_dielectric,
    hemispherical_diffuse_reflectance,
)
from .multipole import (
    BoundaryMode,
    two_layer_reflectance_hankel,
    two_layer_spatial_profile,
    two_layer_total_diffuse_reflectance,
)
from .optics import SkinParameters
from .spectral_data import (
    CIE_D65_SPD,
    CIE_X_BAR,
    CIE_Y_BAR,
    CIE_Z_BAR,
    D65_WHITE_XYZ,
    WAVELENGTHS_NM,
    XYZ_TO_SRGB_MATRIX,
)

FurnaceSpecularMode = Literal["attenuate_only", "full_furnace", "curved_patch"]

# Display exposure used ONLY by the paper-comparison figures (which reproduce the paper with its
# own constants: optics_model="paper", boundary_mode="symmetric_matched"). The paper's renderings
# have an unknown exposure, so this is the least-squares linear-RGB scale that best matches the
# mean swatch colors of the paper's Figures 3, 4, 5 and 7 (D65, attenuate_only).
# Re-derive with `skin_bssrdf.compare.fit_paper_figure_exposure()` after any model change.
PAPER_FIGURE_EXPOSURE: float = 1.20

# 2D display look applied by `colorfulness` (0 = physically accurate, 1 = full look). Hand-designed
# (not fitted) in OKLab/OKLCH so that flat UI swatches read well: physically accurate skin colors
# are muted and span a narrow lightness range. With weight w = smoothstep(LOOK_L_DARK, LOOK_L_LIGHT, L):
#   chroma gain   1 + c * ((LOOK_CHROMA_DARK - 1) + (LOOK_CHROMA_LIGHT - LOOK_CHROMA_DARK) * w)
#   hue rotation  c * (LOOK_HUE_DARK_DEG + (LOOK_HUE_LIGHT_DEG - LOOK_HUE_DARK_DEG) * w)   (toward red)
#   lightness     L + c * (LOOK_CONTRAST * d - LOOK_DARK_CURVE * min(d, 0)^2),  d = L - LOOK_L_PIVOT
# i.e. light tones gain chroma and a slightly pinker hue, dark tones keep their chroma, and the
# lightness range is expanded with extra contrast (darkening) at the dark end.
LOOK_CHROMA_DARK: float = 1.0
LOOK_CHROMA_LIGHT: float = 1.45
LOOK_HUE_DARK_DEG: float = -4.0
LOOK_HUE_LIGHT_DEG: float = -12.0
LOOK_L_DARK: float = 0.45
LOOK_L_LIGHT: float = 0.80
LOOK_L_PIVOT: float = 0.58
LOOK_CONTRAST: float = 0.35
LOOK_DARK_CURVE: float = 1.6

# OKLab (Ottosson 2020) matrices for linear sRGB <-> LMS and LMS^(1/3) <-> Lab.
_OKLAB_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_OKLAB_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])
_OKLAB_M1_INV = np.linalg.inv(_OKLAB_M1)
_OKLAB_M2_INV = np.linalg.inv(_OKLAB_M2)


def spectrum_to_xyz(
    reflectance: np.ndarray,
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> np.ndarray:
    """
    Convert spectral reflectance R(lambda) (shape `(..., N_lam)`) to CIE 1931 2-degree
    XYZ tristimulus values under CIE Standard Illuminant D65 (Section 4 of Donner & Jensen
    2006: "standard CIE 2 degree color matching functions, with the D65 illuminant").

    Each channel is normalized so that R(lambda) = 1 maps to
    `D65_WHITE_XYZ = (0.95047, 1.00000, 1.08883)`, i.e. sRGB (1, 1, 1); this compensates for
    truncating the integrals to 400-700 nm. `wavelengths_nm` must lie within 400-700 nm.
    """
    spec = np.asarray(reflectance, dtype=np.float64)
    lam = np.asarray(wavelengths_nm, dtype=np.float64)

    if np.array_equal(lam, WAVELENGTHS_NM):
        x_bar, y_bar, z_bar, d65 = CIE_X_BAR, CIE_Y_BAR, CIE_Z_BAR, CIE_D65_SPD
    else:
        if lam.min() < WAVELENGTHS_NM[0] or lam.max() > WAVELENGTHS_NM[-1]:
            raise ValueError("spectrum_to_xyz: wavelengths must lie within 400-700 nm")
        x_bar = np.interp(lam, WAVELENGTHS_NM, CIE_X_BAR)
        y_bar = np.interp(lam, WAVELENGTHS_NM, CIE_Y_BAR)
        z_bar = np.interp(lam, WAVELENGTHS_NM, CIE_Z_BAR)
        d65 = np.interp(lam, WAVELENGTHS_NM, CIE_D65_SPD)

    weights = np.stack([d65 * x_bar, d65 * y_bar, d65 * z_bar])  # (3, N_lam)
    raw = np.stack([np.trapezoid(spec * w, lam, axis=-1) for w in weights], axis=-1)
    white = np.array([np.trapezoid(w, lam) for w in weights])
    return raw * (D65_WHITE_XYZ / white)


def xyz_to_linear_srgb(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ (D65) to linear sRGB using the IEC 61966-2-1 matrix."""
    arr = np.asarray(xyz, dtype=np.float64)
    return arr @ XYZ_TO_SRGB_MATRIX.T


def linear_to_srgb(rgb_linear: np.ndarray, clip: bool = True) -> np.ndarray:
    """Apply the standard sRGB opto-electronic transfer function (gamma encoding)."""
    lin = np.asarray(rgb_linear, dtype=np.float64)
    if clip:
        lin = np.clip(lin, 0.0, 1.0)
    else:
        lin = np.maximum(lin, 0.0)
    srgb = np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(np.maximum(lin, 1e-12), 1.0 / 2.4) - 0.055,
    )
    if clip:
        srgb = np.clip(srgb, 0.0, 1.0)
    return srgb


def linear_srgb_to_oklab(rgb_linear: np.ndarray) -> np.ndarray:
    """Linear sRGB (..., 3) -> OKLab (..., 3)."""
    lms = np.asarray(rgb_linear, dtype=np.float64) @ _OKLAB_M1.T
    return np.cbrt(lms) @ _OKLAB_M2.T


def oklab_to_linear_srgb(lab: np.ndarray) -> np.ndarray:
    """OKLab (..., 3) -> linear sRGB (..., 3)."""
    lms_ = np.asarray(lab, dtype=np.float64) @ _OKLAB_M2_INV.T
    return (lms_ ** 3) @ _OKLAB_M1_INV.T


def apply_colorfulness(rgb_linear: np.ndarray, colorfulness: float) -> np.ndarray:
    """
    2D display look (see the LOOK_* constants): `colorfulness` in [0, 1] blends from physically
    accurate color (0) to the full display look (1). Applied in OKLab to linear sRGB (..., 3);
    out-of-gamut components are clamped to 0. This is the exact formula evaluated by the
    standalone hueman-* implementations.
    """
    c = float(np.clip(colorfulness, 0.0, 1.0))
    rgb = np.maximum(np.asarray(rgb_linear, dtype=np.float64), 0.0)
    if c == 0.0:
        return rgb
    lab = linear_srgb_to_oklab(rgb)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    t = np.clip((L - LOOK_L_DARK) / (LOOK_L_LIGHT - LOOK_L_DARK), 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    g = 1.0 + c * ((LOOK_CHROMA_DARK - 1.0) + (LOOK_CHROMA_LIGHT - LOOK_CHROMA_DARK) * w)
    h = c * np.radians(LOOK_HUE_DARK_DEG + (LOOK_HUE_LIGHT_DEG - LOOK_HUE_DARK_DEG) * w)
    cs, sn = np.cos(h), np.sin(h)
    A2 = g * (A * cs - B * sn)
    B2 = g * (A * sn + B * cs)
    d = L - LOOK_L_PIVOT
    dn = np.minimum(d, 0.0)
    L2 = np.maximum(L + c * (LOOK_CONTRAST * d - LOOK_DARK_CURVE * dn * dn), 0.0)
    return np.maximum(oklab_to_linear_srgb(np.stack([L2, A2, B2], axis=-1)), 0.0)


def xyz_to_lab(xyz: np.ndarray) -> np.ndarray:
    """CIE XYZ (D65, Y_white = 1) -> CIELAB (..., 3)."""
    t = np.asarray(xyz, dtype=np.float64) / D65_WHITE_XYZ
    d = 6.0 / 29.0
    f = np.where(t > d ** 3, np.cbrt(np.maximum(t, 0.0)), t / (3.0 * d * d) + 4.0 / 29.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def xyz_to_srgb(
    xyz: np.ndarray,
    exposure: float = 1.0,
    clip: bool = True,
    colorfulness: float = 0.0,
) -> np.ndarray:
    """Convert CIE XYZ (D65) to gamma-encoded sRGB in [0, 1] (see `apply_colorfulness`, 0 = accurate)."""
    rgb_lin = apply_colorfulness(xyz_to_linear_srgb(xyz) * exposure, colorfulness)
    return linear_to_srgb(rgb_lin, clip=clip)


def spectrum_to_srgb(
    reflectance: np.ndarray,
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
    exposure: float = 1.0,
    clip: bool = True,
    colorfulness: float = 0.0,
) -> np.ndarray:
    """Convert a spectral reflectance distribution directly to sRGB in [0, 1]."""
    xyz = spectrum_to_xyz(reflectance, wavelengths_nm=wavelengths_nm)
    return xyz_to_srgb(xyz, exposure=exposure, clip=clip, colorfulness=colorfulness)


def compute_skin_patch_spectrum(
    params: SkinParameters,
    furnace_specular: FurnaceSpecularMode = "attenuate_only",
    boundary_mode: BoundaryMode = "matched",
    cos_theta_o: float = 1.0,
    wavelengths_nm: np.ndarray = WAVELENGTHS_NM,
) -> np.ndarray:
    """
    Compute the effective spectral reflectance of a flat skin patch under a white furnace.

    In Donner & Jensen (2005 Eq. 25, 2006 Section 3.1):
    - Entry and exit transmission through the rough oily surface are modulated by
      (1 - rho_dr(omega_i)) and (1 - rho_dr(omega_o)).
    - Under a white furnace, the average entry transmittance over the hemisphere is
      (1 - rho_d), and the exit transmittance along viewing direction omega_o is
      (1 - rho_dr(omega_o)).
    - When `furnace_specular == "full_furnace"`, direct specular reflection of the
      entire 2*pi white furnace (`+ rho_dr(omega_o)`) is also added.
    """
    if furnace_specular not in ("attenuate_only", "full_furnace"):
        raise ValueError(f"compute_skin_patch_spectrum: unsupported furnace_specular mode {furnace_specular!r}")
    rho_dr_o = directional_hemispherical_reflectance(
        cos_theta=cos_theta_o,
        rho_s=params.rho_s,
        sigma=params.roughness,
        eta=params.eta,
    )
    rho_d = hemispherical_diffuse_reflectance(
        rho_s=params.rho_s,
        sigma=params.roughness,
        eta=params.eta,
    )

    R_d = two_layer_total_diffuse_reflectance(
        params=params,
        boundary_mode=boundary_mode,
        wavelengths_nm=wavelengths_nm,
    )

    subsurface = (1.0 - rho_dr_o) * (1.0 - rho_d) * R_d
    if furnace_specular == "full_furnace":
        return subsurface + rho_dr_o
    return subsurface


def compute_skin_patch_color(
    params: SkinParameters,
    furnace_specular: FurnaceSpecularMode = "attenuate_only",
    boundary_mode: BoundaryMode = "matched",
    cos_theta_o: float = 1.0,
    exposure: float = 1.0,
    colorfulness: float = 0.0,
) -> np.ndarray:
    """
    Compute the sRGB color (3-vector in [0, 1]) of a skin patch under a white furnace.
    `colorfulness` in [0, 1] applies the 2D display look (0 = physically accurate, 1 = full look)
    to the subsurface color only, after `exposure`; the white specular veil of `"full_furnace"`
    is added afterwards, unaffected by the look.
    """
    if furnace_specular not in ("attenuate_only", "full_furnace"):
        raise ValueError(f"compute_skin_patch_color: unsupported furnace_specular mode {furnace_specular!r}")
    subsurface = compute_skin_patch_spectrum(
        params=params,
        furnace_specular="attenuate_only",
        boundary_mode=boundary_mode,
        cos_theta_o=cos_theta_o,
    )
    lin = apply_colorfulness(xyz_to_linear_srgb(spectrum_to_xyz(subsurface)) * exposure, colorfulness)
    if furnace_specular == "full_furnace":
        rho_dr_o = directional_hemispherical_reflectance(
            cos_theta=cos_theta_o, rho_s=params.rho_s, sigma=params.roughness, eta=params.eta
        )
        lin = lin + rho_dr_o * exposure * _white_linear_srgb()
    return linear_to_srgb(lin, clip=True)


def _white_linear_srgb() -> np.ndarray:
    """Linear sRGB of the perfect white reflector R(lambda) = 1 (~(1, 1, 1) under D65)."""
    return xyz_to_linear_srgb(spectrum_to_xyz(np.ones_like(WAVELENGTHS_NM)))


def render_uniform_patch(
    params: SkinParameters,
    width: int = 128,
    height: int = 128,
    furnace_specular: FurnaceSpecularMode = "attenuate_only",
    boundary_mode: BoundaryMode = "matched",
    exposure: float = 1.0,
    colorfulness: float = 0.0,
) -> np.ndarray:
    """
    Render a 2D skin patch of shape `(height, width, 3)` in sRGB [0, 1].
    `colorfulness` in [0, 1] applies the 2D display look to the subsurface color.

    Modes:
    - `"attenuate_only"`: Flat 2D patch under white furnace with (1 - rho_dr) subsurface
      transmission scaling and no uniform white specular veil.
    - `"full_furnace"`: Flat 2D patch under white furnace including the uniform 2*pi
      direct specular reflection `+ rho_dr`.
    - `"curved_patch"`: Gently curved 2D surface patch (simulating the cheek patch geometry
      in Figures 3-6 of the paper) where surface normal varies smoothly across the patch
      and reflects a soft upper-hemisphere studio/furnace dome, producing realistic
      oiliness highlights for rho_s > 0 without washing out the entire patch.
    """
    if furnace_specular in ("attenuate_only", "full_furnace"):
        rgb = compute_skin_patch_color(
            params=params,
            furnace_specular=furnace_specular,
            boundary_mode=boundary_mode,
            exposure=exposure,
            colorfulness=colorfulness,
        )
        return np.broadcast_to(rgb, (height, width, 3)).copy()

    if furnace_specular == "curved_patch":
        # Subsurface term under the furnace: (1 - rho_dr(normal incidence)) (1 - rho_d) R_d.
        subsurface_spec = compute_skin_patch_spectrum(params, "attenuate_only", boundary_mode)

        # Create a gently curved surface normal field (like a cheek patch on a cylinder/ellipsoid)
        y = np.linspace(-1.0, 1.0, height)
        x = np.linspace(-1.0, 1.0, width)
        xx, yy = np.meshgrid(x, y)
        nx = 0.38 * xx
        ny = 0.28 * yy
        nz = np.sqrt(np.maximum(0.05, 1.0 - nx * nx - ny * ny))

        # Viewing direction along +z: (0, 0, 1), so mu_o = nz
        mu_o = nz

        # Soft key-dome direction within the furnace to reveal oiliness (rho_s) sheen
        # while maintaining energy-conserving subsurface scattering from the full furnace
        lx, ly = -0.22, -0.25
        lz = float(np.sqrt(1.0 - lx * lx - ly * ly))  # unit vector
        mu_i = np.clip(nx * lx + ny * ly + nz * lz, 1e-4, 1.0)

        # Azimuthal difference between view (0, 0, 1) and light in local normal frame
        # Note: in world space v = (0, 0, 1) and l = (lx, ly, lz), so v . l = lz
        v_dot_l = lz
        h_norm = np.sqrt(2.0 + 2.0 * v_dot_l)
        hx, hy, hz = lx / h_norm, ly / h_norm, (1.0 + lz) / h_norm
        n_dot_h = np.clip(nx * hx + ny * hy + nz * hz, 1e-5, 1.0)
        o_dot_h = 0.5 * h_norm

        F = fresnel_dielectric(o_dot_h, eta=params.eta)
        D = beckmann_ndf(n_dot_h, sigma=params.roughness)
        G = cook_torrance_geometry(mu_i, mu_o, n_dot_h, np.full_like(mu_o, o_dot_h))
        # Specular lobe reflection from a finite key-light dome of solid angle 0.22 * pi sr
        # (~0.69 sr), treated as a small source along (lx, ly, lz).
        spec_lobe = params.rho_s * (F * D * G) / (4.0 * mu_i * mu_o) * mu_i * (np.pi * 0.22)

        # Combine the spectral subsurface color (constant, with the display look applied after
        # exposure) and the achromatic specular highlight, by linearity of XYZ / linear RGB.
        shading = (0.88 + 0.12 * mu_i)[:, :, None]
        sub_lin = apply_colorfulness(xyz_to_linear_srgb(spectrum_to_xyz(subsurface_spec)) * exposure, colorfulness)
        patch_lin = shading * sub_lin[None, None, :] + (spec_lobe * exposure)[:, :, None] * _white_linear_srgb()[None, None, :]
        return linear_to_srgb(patch_lin, clip=True)

    raise ValueError(f"Unknown furnace_specular mode: {furnace_specular!r}")


def render_spatial_bssrdf_patch(
    params: SkinParameters,
    width: int = 160,
    height: int = 160,
    patch_size_mm: float = 16.0,
    mode: Literal["illumination_edge", "checkerboard_albedo", "monte_carlo_aperture"] = "illumination_edge",
    boundary_mode: BoundaryMode = "matched",
    n_mc_samples: int = 2048,
    seed: int = 42,
    exposure: float = 1.0,
    colorfulness: float = 0.0,
) -> dict[str, np.ndarray]:
    """
    Render a 2D skin patch that explicitly evaluates the spatial BSSRDF R_12(||x_i - x_o||, lambda)
    across the 2D plane under white-furnace illumination, demonstrating subsurface softening
    and red hemoglobin color bleeding.

    Modes:
    - `"illumination_edge"`: White furnace illuminates the left half (or central bar) of the 2D
      patch while the right half is masked. Performed via 2D FFT convolution with the exact
      Hankel-space kernel R_12_tilde(s, lambda). Returns the sharp un-scattered reference,
      the BSSRDF-scattered 2D patch, and a 1D horizontal RGB profile showing red color bleeding.
    - `"checkerboard_albedo"`: Section 3.6 texturing modulation where a high-contrast 2D albedo
      pattern is convolved with the spectral diffusion profile R_12(r, lambda).
    - `"monte_carlo_aperture"`: Section 4 Monte Carlo importance sampling of the radial diffusion
      profile R_12(r, lambda) over a 2D patch illuminated in a central square aperture.

    `exposure` and `colorfulness` (display look, 0 = physically accurate) are applied to every
    returned sRGB image, as in `render_uniform_patch`.
    """

    def to_srgb(spec: np.ndarray) -> np.ndarray:
        return spectrum_to_srgb(spec, exposure=exposure, colorfulness=colorfulness)

    rho_dr_o = directional_hemispherical_reflectance(
        cos_theta=1.0,
        rho_s=params.rho_s,
        sigma=params.roughness,
        eta=params.eta,
    )
    rho_d = hemispherical_diffuse_reflectance(
        rho_s=params.rho_s,
        sigma=params.roughness,
        eta=params.eta,
    )
    surface_transmission = (1.0 - rho_dr_o) * (1.0 - rho_d)

    # Construct 2D spatial frequency grid s = 2 * pi * sqrt(fx^2 + fy^2) [rad/mm]
    dx = patch_size_mm / width
    dy = patch_size_mm / height
    fx = np.fft.fftfreq(width, d=dx)
    fy = np.fft.fftfreq(height, d=dy)
    fxx, fyy = np.meshgrid(fx, fy)
    s_grid = 2.0 * np.pi * np.sqrt(fxx * fxx + fyy * fyy)  # (H, W) in rad/mm

    # Evaluate R_12_tilde(s, lambda) on the unique radial frequencies for speed
    s_flat = s_grid.ravel()
    s_unique, inverse_idx = np.unique(np.round(s_flat, 5), return_inverse=True)
    R12_unique = two_layer_reflectance_hankel(
        s_unique,
        params=params,
        boundary_mode=boundary_mode,
    )  # (N_unique, N_lam)
    R12_freq = R12_unique[inverse_idx].reshape(height, width, -1)  # (H, W, N_lam)

    if mode == "illumination_edge":
        # Central illuminated band (white furnace on central 50% of patch, shadow on sides)
        mask = np.zeros((height, width), dtype=np.float64)
        q1, q2 = width // 4, (3 * width) // 4
        mask[:, q1:q2] = 1.0

        mask_fft = np.fft.fft2(mask)[:, :, None]  # (H, W, 1)
        scattered_spec = np.real(np.fft.ifft2(mask_fft * R12_freq, axes=(0, 1)))
        scattered_spec = np.maximum(0.0, scattered_spec) * surface_transmission

        sharp_spec = mask[:, :, None] * R12_freq[0, 0, None, None, :] * surface_transmission

        img_scattered = to_srgb(scattered_spec)
        img_sharp = to_srgb(sharp_spec)
        x_mm = (np.arange(width) - width / 2.0) * dx
        return {
            "scattered_srgb": img_scattered,
            "sharp_srgb": img_sharp,
            "x_mm": x_mm,
            "scanline_scattered_linear": xyz_to_linear_srgb(spectrum_to_xyz(scattered_spec[height // 2])),
        }

    if mode == "checkerboard_albedo":
        # Section 3.6: Albedo texture modulation convolved with diffusion profile
        y_idx, x_idx = np.indices((height, width))
        tile = max(1, width // 8)
        checker = ((x_idx // tile + y_idx // tile) % 2).astype(np.float64)
        albedo_map = 0.65 + 0.35 * checker  # Fine-scale pigmentation variation

        albedo_fft = np.fft.fft2(albedo_map)[:, :, None]
        scattered_spec = np.real(np.fft.ifft2(albedo_fft * R12_freq, axes=(0, 1)))
        scattered_spec = np.maximum(0.0, scattered_spec) * surface_transmission
        sharp_spec = albedo_map[:, :, None] * R12_freq[0, 0, None, None, :] * surface_transmission

        return {
            "scattered_srgb": to_srgb(scattered_spec),
            "sharp_srgb": to_srgb(sharp_spec),
        }

    if mode == "monte_carlo_aperture":
        # Section 4: Monte Carlo sampling of the radial diffusion profile R_12(r, lambda).
        # For each sampled wavelength, offsets r are drawn from p(r) ~ r * R_12(r, lambda), so the
        # estimator of int mask(x + r) R_12(r) dA is R_d(lambda) * E_p[mask], which integrates to
        # exactly R_d(lambda) under a uniform furnace.
        rng = np.random.default_rng(seed)
        # Offsets up to 1.5x the patch size cover every pixel-to-aperture distance. The grid is
        # quadratically graded so the sharply peaked epidermal term near r = 0 is resolved.
        r_max = 1.5 * patch_size_mm
        r_grid = r_max * np.linspace(0.0, 1.0, 1024) ** 2
        R_spatial = two_layer_spatial_profile(r_grid, params=params, boundary_mode=boundary_mode)  # (N_r, N_lam)
        R_d = two_layer_total_diffuse_reflectance(params=params, boundary_mode=boundary_mode)

        # Cumulative trapezoid of 2*pi*r*R_12(r, lambda): shape (N_r, N_lam). The multipole profile
        # can have tiny negative lobes, so it is clamped to obtain a valid (monotone) CDF.
        f_r = 2.0 * np.pi * r_grid[:, None] * np.maximum(R_spatial, 0.0)
        cum = np.concatenate(
            [np.zeros((1, f_r.shape[1])), np.cumsum(0.5 * (f_r[1:] + f_r[:-1]) * np.diff(r_grid)[:, None], axis=0)]
        )
        captured = cum[-1] / R_d
        if np.min(captured) < 0.99:
            warnings.warn(
                f"monte_carlo_aperture: radial grid up to {r_max:.1f} mm captures only "
                f"{100.0 * float(np.min(captured)):.1f}% of R_d at some wavelength; "
                "the sampled profile is truncated.",
                RuntimeWarning,
                stacklevel=2,
            )

        y_coords = (np.arange(height) - height / 2.0) * dy
        x_coords = (np.arange(width) - width / 2.0) * dx
        xx, yy = np.meshgrid(x_coords, y_coords)

        half_ap = 0.28 * patch_size_mm
        n_lam = len(WAVELENGTHS_NM)
        mc_spec = np.zeros((height, width, n_lam), dtype=np.float64)

        # Stratified radial samples and shared random azimuths
        u_theta = rng.uniform(0.0, 2.0 * np.pi, size=n_mc_samples)
        u_base = (np.arange(n_mc_samples) + rng.uniform(0.0, 1.0, size=n_mc_samples)) / n_mc_samples
        cos_t = np.cos(u_theta)
        sin_t = np.sin(u_theta)

        # Approximation (for speed): the hit probability is estimated with the radial profile of
        # every 5th wavelength (10 nm) and reused for the following 4 wavelengths, each of which
        # keeps its own R_d(lambda).
        lam_stride = 5
        for lam_idx in range(0, n_lam, lam_stride):
            c_lam = cum[:, lam_idx]
            if c_lam[-1] <= 0:
                continue
            c_lam = c_lam / c_lam[-1]
            r_lam = np.interp(u_base, c_lam, r_grid)
            off_x = r_lam * cos_t
            off_y = r_lam * sin_t
            hit_prob = np.empty((height, width), dtype=np.float64)
            # Process rows in blocks to bound memory (~rows * width * n_mc_samples elements).
            rows = max(1, (1 << 22) // max(1, width * n_mc_samples))
            for r0 in range(0, height, rows):
                xi_x = xx[r0:r0 + rows, :, None] + off_x
                xi_y = yy[r0:r0 + rows, :, None] + off_y
                hit_prob[r0:r0 + rows] = np.mean((np.abs(xi_x) <= half_ap) & (np.abs(xi_y) <= half_ap), axis=-1)
            for k in range(lam_idx, min(lam_idx + lam_stride, n_lam)):
                mc_spec[:, :, k] = hit_prob * R_d[k] * surface_transmission

        return {
            "scattered_srgb": to_srgb(mc_spec),
        }

    raise ValueError(f"Unknown spatial BSSRDF mode: {mode!r}")

