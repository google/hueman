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

"""Unit and validation tests for the Donner & Jensen (2006) spectral skin BSSRDF."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import sys
import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from skin_bssrdf.brdf import (
    diffuse_fresnel_reflectance,
    directional_hemispherical_reflectance,
    hemispherical_diffuse_reflectance,
    torrance_sparrow_brdf,
)
from skin_bssrdf.multipole import (
    multipole_profile_hankel,
    single_layer_spatial_profile,
    two_layer_spatial_profile,
    two_layer_total_diffuse_reflectance,
)
from skin_bssrdf.optics import (
    SkinParameters,
    compute_layer_optics,
    sigma_a_baseline,
    sigma_a_dermis,
    sigma_a_epidermis,
    sigma_a_eumelanin,
    sigma_a_pheomelanin,
    sigma_sp_dermis,
    sigma_sp_epidermis,
)
from skin_bssrdf.renderer import (
    compute_skin_patch_color,
    compute_skin_patch_spectrum,
    render_spatial_bssrdf_patch,
    render_uniform_patch,
    spectrum_to_srgb,
    spectrum_to_xyz,
)
from skin_bssrdf.spectral_data import (
    SIGMA_A_DEOXY_HB_MM_INV,
    SIGMA_A_OXY_HB_MM_INV,
    WAVELENGTHS_NM,
)
from skin_bssrdf.viewer import evaluate_viewer_state, run_matplotlib_viewer


def test_figure1_optical_coefficients():
    """Verify chromophore absorption and reduced scattering against Figure 1 landmarks."""
    wl = np.array([400.0, 500.0, 542.0, 560.0, 576.0, 700.0])

    # Eumelanin Eq. (3): 6.6e10 * lambda^-3.33 mm^-1
    em = sigma_a_eumelanin(wl)
    assert np.isclose(em[0], 6.6e10 * (400.0**-3.33), rtol=1e-6)
    assert np.isclose(em[0], 143.17, rtol=1e-2)
    assert np.isclose(em[-1], 22.15, rtol=1e-2)

    # Pheomelanin Eq. (4): 2.9e14 * lambda^-4.75 mm^-1
    pm = sigma_a_pheomelanin(wl)
    assert np.isclose(pm[0], 2.9e14 * (400.0**-4.75), rtol=1e-6)
    assert np.isclose(pm[0], 125.75, rtol=1e-2)
    assert np.isclose(pm[-1], 8.84, rtol=1e-2)

    # Baseline Eq. (5): 0.0244 + 8.53 * exp(-(lambda - 154) / 66.2) mm^-1
    base = sigma_a_baseline(wl)
    assert np.isclose(base[0], 0.2315, rtol=1e-2)
    assert np.isclose(base[-1], 0.0266, rtol=1e-2)

    # Hemoglobin (OMLC Prahl data converted to mm^-1 at 150 g/L)
    oxy = np.interp(wl, WAVELENGTHS_NM, SIGMA_A_OXY_HB_MM_INV)
    deoxy = np.interp(wl, WAVELENGTHS_NM, SIGMA_A_DEOXY_HB_MM_INV)
    # Soret band near 400 nm > 100 mm^-1
    assert np.isclose(oxy[0], 142.6, rtol=1e-2)
    assert np.isclose(deoxy[0], 119.6, rtol=1e-2)
    # Oxy-Hb double peak at 542 nm and 576 nm with local trough at 560 nm
    assert oxy[2] > oxy[3] and oxy[4] > oxy[3]
    # Deoxy-Hb single peak near 556-560 nm > oxy-Hb at 560 nm
    assert deoxy[3] > oxy[3]
    # Red region (700 nm): deoxy-Hb absorption > oxy-Hb absorption
    assert deoxy[-1] > oxy[-1]

    # Reduced scattering Eq. (8)
    sp_epi = sigma_sp_epidermis(wl)
    sp_derm = sigma_sp_dermis(wl)
    assert np.allclose(sp_derm, 0.5 * sp_epi, rtol=1e-12)
    assert np.isclose(sp_epi[0], 12.54, rtol=1e-2)
    assert np.isclose(sp_epi[-1], 4.40, rtol=1e-2)

    # Verify epidermis Eq. (6) and dermis Eq. (7)
    sa_epi = sigma_a_epidermis(Cm=0.01, Bm=0.5, wavelengths_nm=wl)
    sa_derm = sigma_a_dermis(Ch=0.01, gamma=0.75, wavelengths_nm=wl)
    assert np.all(sa_epi > 0.0) and np.all(sa_derm > 0.0)


def test_fresnel_and_torrance_sparrow_brdf():
    """Verify diffuse Fresnel moments and Torrance-Sparrow hemispherical integration."""
    # Egan et al. (1973) polynomial values used in [DJ05]
    assert np.isclose(diffuse_fresnel_reflectance(1.4), 0.5301, atol=1e-3)
    assert np.isclose(diffuse_fresnel_reflectance(1.3), 0.4448, atol=1e-3)
    assert np.isclose(diffuse_fresnel_reflectance(1.0), 0.0, atol=1e-6)

    # BRDF reciprocity: f_r(theta_i, theta_o, dphi) == f_r(theta_o, theta_i, dphi)
    val_12 = torrance_sparrow_brdf(0.8, 0.5, 0.7, rho_s=0.05, sigma=0.35, eta=1.4)
    val_21 = torrance_sparrow_brdf(0.5, 0.8, 0.7, rho_s=0.05, sigma=0.35, eta=1.4)
    assert np.isclose(val_12, val_21, rtol=1e-10)

    # Zero oiliness -> zero specular reflectance
    assert directional_hemispherical_reflectance(1.0, rho_s=0.0) == 0.0
    assert hemispherical_diffuse_reflectance(rho_s=0.0) == 0.0

    # Directional-hemispherical reflectance scales linearly with rho_s and stays bounded
    rho_dr_1 = directional_hemispherical_reflectance(1.0, rho_s=0.05, sigma=0.35, eta=1.4)
    rho_dr_2 = directional_hemispherical_reflectance(1.0, rho_s=0.10, sigma=0.35, eta=1.4)
    assert np.isclose(rho_dr_2, 2.0 * rho_dr_1, rtol=1e-10)
    assert 0.0 < rho_dr_1 < 0.05

    rho_d = hemispherical_diffuse_reflectance(rho_s=0.05, sigma=0.35, eta=1.4)
    assert 0.0 < rho_d < 0.05


def test_single_layer_spatial_integral_matches_hankel_dc():
    """Verify 2*pi * int_0^inf R(r)*r dr == R_tilde(0) and 2*pi * int_0^inf T(r)*r dr == T_tilde(0)."""
    params = SkinParameters(Cm=0.0135, Bm=0.25, Ch=0.005)
    optics = compute_layer_optics(params, wavelengths_nm=np.array([550.0]))

    # Composite quadrature over r in [0, 15] mm (dense near r = 0: with the calibrated thin
    # epidermis the transmittance profile is sharply peaked)
    u_nodes, u_weights = np.polynomial.legendre.leggauss(200)
    r_parts, w_parts = [], []
    for a, b in ((0.0, 0.5), (0.5, 15.0)):
        r_parts.append(a + 0.5 * (u_nodes + 1.0) * (b - a))
        w_parts.append(0.5 * (b - a) * u_weights)
    r = np.concatenate(r_parts)
    w = np.concatenate(w_parts)

    R_r, T_r = single_layer_spatial_profile(
        r, optics.sigma_a_epi, optics.sigma_sp_epi, d_mm=params.d_epi, eta_top=params.eta, eta_bot=1.0
    )
    R_int = float(2.0 * np.pi * np.sum(R_r[:, 0] * r * w))
    T_int = float(2.0 * np.pi * np.sum(T_r[:, 0] * r * w))

    R_dc, T_dc = multipole_profile_hankel(
        0.0, optics.sigma_a_epi, optics.sigma_sp_epi, d_mm=params.d_epi, eta_top=params.eta, eta_bot=1.0
    )

    assert np.isclose(R_int, float(R_dc[0]), rtol=1e-4)
    assert np.isclose(T_int, float(T_dc[0]), rtol=1e-4)


def test_figure9_spectral_reflectance_curves():
    """Figure 9 parameters with the paper constants: valid reflectances, hemoglobin W shape, melanin ordering."""
    ncsu_curves = [
        (0.012, 0.0, 0.015),  # #117 Light Caucasian
        (0.030, 0.0, 0.040),  # #95 Dark Caucasian
        (0.053, 0.0, 0.040),  # #82 Asian
        (0.130, 1.0, 0.010),  # #110 African-American
    ]
    idx_542, idx_560, idx_576 = (542 - 400) // 2, (560 - 400) // 2, (576 - 400) // 2
    spectra = []
    for cm, bm, ch in ncsu_curves:
        params = SkinParameters(Cm=cm, Bm=bm, Ch=ch, rho_s=0.0, optics_model="paper")
        rd = two_layer_total_diffuse_reflectance(params, boundary_mode="symmetric_matched")
        assert np.all((rd > 0.0) & (rd < 1.0))
        spectra.append(rd)
    for rd in spectra[:2]:
        # Oxy-hemoglobin absorption peaks at 542 / 576 nm around the 560 nm local maximum
        assert rd[idx_560] > rd[idx_542] and rd[idx_560] > rd[idx_576]
    # More melanin -> lower reflectance everywhere; reflectance rises toward the red
    assert np.all(spectra[3] < spectra[0])
    assert all(rd[-1] > rd[0] for rd in spectra)


def test_calibrated_model_fits_nist_measured_skin():
    """The default (calibrated) constants reproduce the NIST measured skin spectra (D65 color)."""
    from skin_bssrdf.calibration import fit_subjects, load_nist_skin_reflectance
    from skin_bssrdf.optics import CALIBRATED_OPTICS, PAPER_OPTICS

    measured = load_nist_skin_reflectance()
    assert measured.shape == (100, len(WAVELENGTHS_NM))
    fit = fit_subjects(CALIBRATED_OPTICS, "matched", measured)
    de = fit.delta_e_ab
    assert de.mean() < 0.85 and de.max() < 3.0
    # The paper constants fit measured skin much worse
    assert fit_subjects(PAPER_OPTICS, "matched", measured).delta_e_ab.mean() > 4.0
    # Fitted subjects span the expected parameter ranges
    assert 0.005 < fit.cm.min() and fit.cm.max() < 0.5
    assert 0.01 < fit.ch.min() and fit.ch.max() < 0.2


def test_display_colorfulness():
    """colorfulness blends from accurate color (0) to the 2D display look (1) as designed."""
    from skin_bssrdf.approx import approx_skin_linear_rgb
    from skin_bssrdf.renderer import apply_colorfulness, linear_srgb_to_oklab

    light = approx_skin_linear_rgb(0.02, 0.7, 0.3, colorfulness=0.0)
    dark = approx_skin_linear_rgb(0.96, 0.7, 0.3, colorfulness=0.0)
    assert np.array_equal(apply_colorfulness(light, 0.0), light)
    assert np.allclose(apply_colorfulness(light, 1.7), apply_colorfulness(light, 1.0))  # clamped to [0, 1]

    def lch(lin):
        lab = linear_srgb_to_oklab(lin)
        return lab[0], np.hypot(lab[1], lab[2]), np.degrees(np.arctan2(lab[2], lab[1]))

    (Ll0, Cl0, hl0), (Ll1, Cl1, hl1) = lch(light), lch(apply_colorfulness(light, 1.0))
    (Ld0, Cd0, hd0), (Ld1, Cd1, hd1) = lch(dark), lch(apply_colorfulness(dark, 1.0))
    # Light tones: lighter, more chroma, hue rotated toward red
    assert Ll1 > Ll0 and Cl1 > 1.3 * Cl0 and hl1 < hl0 - 8.0
    # Dark tones: darker (extra dark-end contrast), chroma not boosted
    assert Ld1 < Ld0 - 0.05 and np.isclose(Cd1, Cd0, rtol=1e-6)
    # Monotone in strength
    assert lch(apply_colorfulness(light, 0.5))[1] < Cl1
    # Approximation scalar/vector paths agree with colorfulness
    v = approx_skin_linear_rgb(np.array([0.06]), np.array([0.7]), np.array([0.3]), colorfulness=0.7)[0]
    assert np.allclose(v, approx_skin_linear_rgb(0.06, 0.7, 0.3, colorfulness=0.7), atol=1e-14)
    # Exact pipeline honors colorfulness
    p = SkinParameters()
    assert not np.allclose(compute_skin_patch_color(p, colorfulness=1.0), compute_skin_patch_color(p))


def test_parameter_sweeps_color_trends():
    """Verify physical color trends for melanin, hemoglobin, oiliness, and furnace modes."""
    # 1. Increasing melanin decreases luminance
    xyz_light = spectrum_to_xyz(compute_skin_patch_spectrum(SkinParameters(Cm=0.005, Ch=0.01)))
    xyz_dark = spectrum_to_xyz(compute_skin_patch_spectrum(SkinParameters(Cm=0.20, Ch=0.01)))
    assert xyz_light[1] > xyz_dark[1]

    # 2. Increasing hemoglobin decreases green reflectance and increases redness (R - G)
    srgb_low_hb = compute_skin_patch_color(SkinParameters(Cm=0.005, Ch=0.002))
    srgb_high_hb = compute_skin_patch_color(SkinParameters(Cm=0.005, Ch=0.05))
    redness_low = srgb_low_hb[0] - srgb_low_hb[1]
    redness_high = srgb_high_hb[0] - srgb_high_hb[1]
    assert redness_high > redness_low
    assert srgb_high_hb[1] < srgb_low_hb[1]

    # 3. Furnace specular mode comparison at high oiliness on dark skin
    p_oily_dark = SkinParameters(Cm=0.25, Bm=0.25, Ch=0.02, rho_s=0.5)
    xyz_atten = spectrum_to_xyz(
        compute_skin_patch_spectrum(p_oily_dark, furnace_specular="attenuate_only")
    )
    xyz_full = spectrum_to_xyz(
        compute_skin_patch_spectrum(p_oily_dark, furnace_specular="full_furnace")
    )
    p_dry_dark = SkinParameters(Cm=0.25, Bm=0.25, Ch=0.02, rho_s=0.0)
    xyz_dry = spectrum_to_xyz(
        compute_skin_patch_spectrum(p_dry_dark, furnace_specular="attenuate_only")
    )
    # attenuate_only has lower luminance than rho_s=0, whereas full_furnace adds a white veil
    assert xyz_atten[1] < xyz_dry[1]
    assert xyz_full[1] > xyz_dry[1]


def test_2d_patch_renderers_and_red_subsurface_bleeding():
    """Verify uniform and spatial 2D patch renderers and red subsurface bleeding across an edge."""
    params = SkinParameters(Cm=0.01, Bm=0.25, Ch=0.02, rho_s=0.05)

    # Uniform patch
    img_u = render_uniform_patch(params, width=32, height=24, furnace_specular="attenuate_only")
    assert img_u.shape == (24, 32, 3)
    assert img_u.dtype == np.float64
    assert np.all((img_u >= 0.0) & (img_u <= 1.0))

    # Curved patch: relative to a dry surface (rho_s = 0), the oily surface's specular lobe peaks
    # at the mirror direction of the key light, (row, col) ~ (6, 11) on this grid
    img_c = render_uniform_patch(params, width=32, height=24, furnace_specular="curved_patch")
    assert img_c.shape == (24, 32, 3)
    oily = render_uniform_patch(replace(params, rho_s=1.0), width=32, height=24, furnace_specular="curved_patch")
    dry = render_uniform_patch(replace(params, rho_s=0.0), width=32, height=24, furnace_specular="curved_patch")
    sheen = (oily - dry).mean(axis=-1)
    row, col = np.unravel_index(np.argmax(sheen), sheen.shape)
    assert abs(row - 6) <= 1 and abs(col - 11) <= 1
    assert sheen.max() - sheen.min() > 0.005

    # Spatial BSSRDF illumination_edge patch: verify subsurface red bleeding into the unlit side
    res = render_spatial_bssrdf_patch(
        params,
        width=64,
        height=32,
        patch_size_mm=16.0,
        mode="illumination_edge",
    )
    img_s = res["scattered_srgb"]
    assert img_s.shape == (32, 64, 3)
    # Central band is columns [16, 48). Just outside the illuminated band (e.g. column 13),
    # light has bled into the shadow while sharp_srgb is zero there.
    assert np.allclose(res["sharp_srgb"][16, 13], 0.0)
    shadow_near = res["scanline_scattered_linear"][13]
    lit_center = res["scanline_scattered_linear"][32]
    assert shadow_near[0] > 0.01
    # Because red light has a much longer diffusion mean free path in the dermis than green/blue,
    # the ratio of (R / G) just inside the shadow edge is strictly greater than at the lit center
    ratio_rg_shadow = shadow_near[0] / max(shadow_near[1], 1e-8)
    ratio_rg_lit = lit_center[0] / max(lit_center[1], 1e-8)
    assert ratio_rg_shadow > ratio_rg_lit * 1.2


def test_interactive_viewer_state_and_screenshot(tmp_path):
    """The viewer state evaluator returns consistent outputs, and the viewer renders headlessly."""
    res = evaluate_viewer_state(
        cm_pct=4.5,
        bm=0.0,
        ch_pct=1.0,
        rho_s=0.3,
        furnace_specular="curved_patch",
        boundary_mode="matched",
        exposure=1.0,
        patch_size=64,
        colorfulness=1.0,
    )
    assert res["patch_img"].shape == (64, 64, 3)
    assert len(res["main_255"]) == 3
    assert res["main_hex"].startswith("#") and len(res["main_hex"]) == 7
    assert res["R_d"].shape == WAVELENGTHS_NM.shape

    out_png = tmp_path / "viewer_test.png"
    run_matplotlib_viewer(save_screenshot=out_png)
    assert out_png.exists() and out_png.stat().st_size > 10000


def test_public_package_exports():
    """The documented public API is exported, and every symbol in skin_bssrdf.__all__ exists."""
    import skin_bssrdf

    expected = {
        "SkinParameters", "CALIBRATED_OPTICS", "PAPER_OPTICS", "max_epidermis_source_depth",
        "two_layer_total_diffuse_reflectance", "two_layer_spatial_profile",
        "compute_skin_patch_spectrum", "compute_skin_patch_color", "render_uniform_patch",
        "render_spatial_bssrdf_patch", "spectrum_to_xyz", "xyz_to_linear_srgb", "linear_to_srgb",
        "spectrum_to_srgb", "apply_colorfulness", "approx_skin_linear_rgb", "approx_skin_srgb",
        "generate_shader_code", "write_standalone_implementations",
    }
    assert expected <= set(skin_bssrdf.__all__)
    for name in skin_bssrdf.__all__:
        assert hasattr(skin_bssrdf, name), f"Missing exported attribute: {name!r}"


def test_unified_cli_approx_and_render(tmp_path, capsys):
    """Verify unified main.py CLI subcommands (approx emit, approx point eval, render)."""
    from main import main as cli_main
    from skin_bssrdf.compare import plot_figure1_absorption, plot_figure3_melanin_sweep

    cli_main(["approx", "--emit", "glsl", "--preset", "balanced"])
    out_glsl = capsys.readouterr().out
    assert "vec3 skinToneLinearRgb(" in out_glsl
    assert "vec3 skinTone(" in out_glsl

    cli_main(["approx", "--cm", "0.04", "--bm", "0.75", "--ch", "0.05"])
    out_eval = capsys.readouterr().out
    assert "sRGB Error" in out_eval

    patch_path = tmp_path / "cli_patch.png"
    cli_main(["render", "--width", "32", "--height", "32", "--output", str(patch_path)])
    _ = capsys.readouterr()
    assert patch_path.exists() and patch_path.stat().st_size > 50

    fig1 = plot_figure1_absorption(tmp_path)
    fig3 = plot_figure3_melanin_sweep(tmp_path)
    assert fig1.exists() and fig3.exists()


def test_closed_form_skin_approximation_accuracy_and_codegen():
    """The closed-form approximation stays within its documented 0.75/255 max sRGB error (colorfulness 0)
    at domain corners, interior points and near-zero melanin, remaps [0, 1] inputs accurately and
    clamps out-of-range inputs, and code generation emits every language."""
    from skin_bssrdf.approx import (
        approx_skin_linear_rgb,
        approx_skin_srgb,
        ch_to_physical,
        cm_to_physical,
        generate_shader_code,
        warp_skin_coordinates,
    )
    from skin_bssrdf.renderer import linear_to_srgb, xyz_to_linear_srgb

    # Endpoints of normalized [0, 1]^3 map to [-1, 1]^3 exactly
    assert np.allclose(warp_skin_coordinates(0.0, 0.0, 0.0), (-1.0, -1.0, -1.0), atol=1e-12)
    assert np.allclose(warp_skin_coordinates(1.0, 1.0, 1.0), (1.0, 1.0, 1.0), atol=1e-12)

    # Sample corners, interior, and near-zero melanin transition points in normalized [0, 1]^3
    cm_pts = np.array([0.0, 0.004, 0.016, 0.028, 0.06, 0.16, 0.30, 0.60, 1.0])
    bm_pts = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    ch_pts = np.array([0.0, 0.04, 0.14, 0.40, 1.0])
    cm_g, bm_g, ch_g = np.meshgrid(cm_pts, bm_pts, ch_pts, indexing="ij")

    exact_lin = np.empty(cm_g.shape + (3,), dtype=np.float64)
    for idx in np.ndindex(cm_g.shape):
        p = SkinParameters(
            Cm=float(cm_to_physical(cm_g[idx])),
            Bm=float(bm_g[idx]),
            Ch=float(ch_to_physical(ch_g[idx])),
        )
        spec = compute_skin_patch_spectrum(
            p, furnace_specular="attenuate_only", boundary_mode="matched"
        )
        exact_lin[idx] = np.maximum(xyz_to_linear_srgb(spectrum_to_xyz(spec)), 0.0)
    exact_srgb = linear_to_srgb(exact_lin, clip=True)

    for preset in ("compact", "balanced", "high"):
        bound = 0.75
        pred_lin = approx_skin_linear_rgb(cm_g, bm_g, ch_g, preset=preset, colorfulness=0.0)  # type: ignore[arg-type]
        pred_srgb = approx_skin_srgb(cm_g, bm_g, ch_g, preset=preset, colorfulness=0.0)  # type: ignore[arg-type]
        assert pred_lin.shape == exact_lin.shape
        err_255 = np.max(np.abs(pred_srgb - exact_srgb)) * 255.0
        assert err_255 <= bound, f"Preset {preset} exceeded bound {bound}/255: {err_255:.3f}/255"

        # Scalar and array inputs agree
        s_lin = approx_skin_linear_rgb(0.09, 0.25, 0.14, preset=preset)  # type: ignore[arg-type]
        v_lin = approx_skin_linear_rgb(
            np.array([0.09]), np.array([0.25]), np.array([0.14]), preset=preset  # type: ignore[arg-type]
        )[0]
        assert np.allclose(s_lin, v_lin, atol=1e-14)

        # Out-of-range inputs clamp to [0, 1]
        assert np.allclose(
            approx_skin_linear_rgb(-0.2, -0.5, -0.1, preset=preset),  # type: ignore[arg-type]
            approx_skin_linear_rgb(0.0, 0.0, 0.0, preset=preset),  # type: ignore[arg-type]
            atol=1e-14,
        )
        assert np.allclose(
            approx_skin_linear_rgb(1.4, 1.8, 1.3, preset=preset),  # type: ignore[arg-type]
            approx_skin_linear_rgb(1.0, 1.0, 1.0, preset=preset),  # type: ignore[arg-type]
            atol=1e-14,
        )

    for lang in ("cpp", "glsl", "kotlin", "js"):
        code_std = generate_shader_code(preset="balanced", language=lang, fast=False)  # type: ignore[arg-type]
        code_fast = generate_shader_code(preset="balanced", language=lang, fast=True)  # type: ignore[arg-type]
        assert "Copyright 2026 Google LLC" in code_std
        assert "Licensed under the Apache License, Version 2.0" in code_std
        assert "skinToneLinearRgb(" in code_std and "skinTone(" in code_std
        if lang == "glsl":
            # GLSL fast path uses plain multiply-add so it compiles under GLSL ES 3.00 / WebGL2
            assert "fma(" not in code_fast and len(code_fast) > 200
        else:
            assert "fma" in code_fast and len(code_fast) > 200


_CROSS_LANGUAGE_POINTS = [
    (0.00, 0.00, 0.00),
    (0.01, 0.70, 0.04),
    (0.09, 0.30, 0.14),
    (0.50, 0.50, 0.40),
    (1.00, 0.90, 0.90),
    (1.00, 1.00, 1.00),
    (-0.20, 1.50, 1.25),
]


def _python_reference() -> np.ndarray:
    """Per point: linear and sRGB at the default colorfulness (1.0), then at colorfulness 0.8: (N, 12)."""
    from skin_bssrdf.approx import approx_skin_linear_rgb, approx_skin_srgb

    return np.array([
        np.concatenate([
            approx_skin_linear_rgb(cm, bm, ch),
            approx_skin_srgb(cm, bm, ch),
            approx_skin_linear_rgb(cm, bm, ch, colorfulness=0.8),
            approx_skin_srgb(cm, bm, ch, colorfulness=0.8),
        ])
        for cm, bm, ch in _CROSS_LANGUAGE_POINTS
    ])


def _tool_missing(name: str) -> None:
    """Skip locally when a toolchain is not installed; fail on CI, where every check must run."""
    if os.environ.get("CI"):
        pytest.fail(f"{name} is required on CI")
    pytest.skip(f"{name} not installed")


def _parse_rows(output: str) -> np.ndarray:
    return np.array([[float(x) for x in line.split()] for line in output.strip().splitlines()])


@pytest.fixture(scope="module")
def generated_libraries(tmp_path_factory) -> Path:
    """Root directory of a fresh `main.py generate` output."""
    from main import main as cli_main

    root = tmp_path_factory.mktemp("generated")
    cli_main(["generate", "--output-dir", str(root)])
    return root


def test_generate_subcommand_outputs(generated_libraries):
    """`main.py generate` writes all 4 standalone implementations with the expected API."""
    import json

    root = generated_libraries
    files = {
        "cpp": root / "hueman-cpp" / "hueman.hpp",
        "glsl": root / "hueman-glsl" / "hueman.glsl",
        "kotlin": root / "hueman-kotlin" / "Hueman.kt",
        "js": root / "hueman-js" / "hueman.js",
    }
    for lang, path in files.items():
        assert path.exists(), f"Missing generated file for {lang}: {path}"
        text = path.read_text(encoding="utf-8")
        assert "Copyright 2026 Google LLC" in text
        assert "skinToneLinearRgb(" in text and "skinTone(" in text
        assert "exposure" not in text
    assert "package com.google.android.hueman" in files["kotlin"].read_text(encoding="utf-8")
    assert "namespace hueman {" in files["cpp"].read_text(encoding="utf-8")
    assert (root / "hueman-cpp" / "CMakeLists.txt").exists()
    assert (root / "hueman-js" / "hueman.d.ts").exists()
    pkg_json = json.loads((root / "hueman-js" / "package.json").read_text(encoding="utf-8"))
    assert pkg_json["type"] == "module" and pkg_json["types"] == "./hueman.d.ts"
    glsl_text = files["glsl"].read_text(encoding="utf-8")
    for signature in (
        "vec3 skinToneLinearRgb(float cm, float bm, float ch, float colorfulness)",
        "vec3 skinToneLinearRgb(float cm, float bm, float ch)",
        "vec3 skinTone(float cm, float bm, float ch)",
        "vec3 skinTone(float cm, float bm, float ch, float colorfulness)",
    ):
        assert signature in glsl_text


def test_generated_cpp_matches_python(generated_libraries, tmp_path):
    """The generated C++ library matches the Python reference (default and explicit colorfulness)."""
    import shutil
    import subprocess

    clangxx = shutil.which("clang++")
    if clangxx is None:
        _tool_missing("clang++")
    pts_cpp = ", ".join(f"{{{cm}f, {bm}f, {ch}f}}" for cm, bm, ch in _CROSS_LANGUAGE_POINTS)
    cpp_main = tmp_path / "verify_hueman.cpp"
    cpp_main.write_text(
        '#include <cstdio>\n#include "hueman-cpp/hueman.hpp"\n'
        "int main() {\n"
        f"    const float pts[][3] = {{{pts_cpp}}};\n"
        "    for (const auto& p : pts) {\n"
        "        auto l = hueman::skinToneLinearRgb(p[0], p[1], p[2]);\n"
        "        auto s = hueman::skinTone(p[0], p[1], p[2]);\n"
        "        auto ll = hueman::skinToneLinearRgb(p[0], p[1], p[2], 0.8f);\n"
        "        auto sl = hueman::skinTone(p[0], p[1], p[2], 0.8f);\n"
        '        std::printf("%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\\n",\n'
        "            l[0], l[1], l[2], s[0], s[1], s[2], ll[0], ll[1], ll[2], sl[0], sl[1], sl[2]);\n"
        "    }\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    bin_path = tmp_path / "verify_hueman"
    subprocess.run(
        [clangxx, "-std=c++17", "-O2", f"-I{generated_libraries}", str(cpp_main), "-o", str(bin_path)], check=True
    )
    assert np.allclose(_parse_rows(subprocess.check_output([str(bin_path)], text=True)), _python_reference(), atol=1e-5)


def test_generated_kotlin_matches_python(generated_libraries, tmp_path):
    """The generated Kotlin library matches the Python reference (default, and colorfulness + out)."""
    import shutil
    import subprocess

    kotlinc, java = shutil.which("kotlinc"), shutil.which("java")
    if kotlinc is None or java is None:
        _tool_missing("kotlinc/java")
    pts_kt = ", ".join(f"floatArrayOf({cm}f, {bm}f, {ch}f)" for cm, bm, ch in _CROSS_LANGUAGE_POINTS)
    kt_main = tmp_path / "VerifyHueman.kt"
    kt_main.write_text(
        "import com.google.android.hueman.skinTone\n"
        "import com.google.android.hueman.skinToneLinearRgb\n"
        "fun main() {\n"
        f"    val pts = arrayOf({pts_kt})\n"
        "    val bufLin = FloatArray(3)\n"
        "    val bufSrgb = FloatArray(3)\n"
        "    for (p in pts) {\n"
        "        val l = skinToneLinearRgb(p[0], p[1], p[2])\n"
        "        val s = skinTone(p[0], p[1], p[2])\n"
        "        skinToneLinearRgb(p[0], p[1], p[2], 0.8f, bufLin)\n"
        "        skinTone(p[0], p[1], p[2], 0.8f, bufSrgb)\n"
        '        println("${l[0]} ${l[1]} ${l[2]} ${s[0]} ${s[1]} ${s[2]} ${bufLin[0]} ${bufLin[1]} ${bufLin[2]} ${bufSrgb[0]} ${bufSrgb[1]} ${bufSrgb[2]}")\n'
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    jar_path = tmp_path / "verify_hueman.jar"
    kotlin_src = generated_libraries / "hueman-kotlin" / "Hueman.kt"
    subprocess.run([kotlinc, str(kotlin_src), str(kt_main), "-include-runtime", "-d", str(jar_path)], check=True)
    out = subprocess.check_output([java, "-jar", str(jar_path)], text=True)
    assert np.allclose(_parse_rows(out), _python_reference(), atol=1e-5)


def test_generated_js_matches_python(generated_libraries):
    """The generated JavaScript module matches the Python reference (Node or macOS JavaScriptCore)."""
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    js_path = (generated_libraries / "hueman-js" / "hueman.js").as_posix()
    body = (
        "const bufLin = new Float32Array(3); const bufSrgb = new Float32Array(3);"
        f"for (const [cm, bm, ch] of {json.dumps(_CROSS_LANGUAGE_POINTS)}) {{"
        "skinToneLinearRgb(cm, bm, ch, 0.8, bufLin); skinTone(cm, bm, ch, 0.8, bufSrgb);"
        "{print}([...skinToneLinearRgb(cm, bm, ch), ...skinTone(cm, bm, ch), ...bufLin, ...bufSrgb].join(' '));}"
    )
    if node is not None:
        script = f"import {{ skinToneLinearRgb, skinTone }} from 'file://{js_path}';" + body.replace("{print}", "console.log")
        out = subprocess.check_output([node, "--input-type=module", "-e", script], text=True)
    elif jsc.exists():
        script = f"import {{ skinToneLinearRgb, skinTone }} from '{js_path}';" + body.replace("{print}", "print")
        out = subprocess.check_output([str(jsc), "-m", "-e", script], text=True)
    else:
        _tool_missing("node or jsc")
    assert np.allclose(_parse_rows(out), _python_reference(), atol=1e-5)


def test_generated_glsl_compiles(generated_libraries, tmp_path):
    """The generated GLSL compiles under GLSL ES 3.00 and GLSL 4.50 (glslangValidator)."""
    import shutil
    import subprocess

    glslang = shutil.which("glslangValidator")
    if glslang is None:
        _tool_missing("glslangValidator")
    glsl_text = (generated_libraries / "hueman-glsl" / "hueman.glsl").read_text(encoding="utf-8")
    for version_header, fname in (
        ("#version 300 es\nprecision highp float;\n", "verify_es300.frag"),
        ("#version 450\n", "verify_450.frag"),
    ):
        frag_path = tmp_path / fname
        frag_path.write_text(
            version_header
            + glsl_text
            + "\nout vec4 fragColor;\n"
            + "void main() {\n"
            + "    vec3 c1 = skinTone(0.09, 0.30, 0.14);\n"
            + "    vec3 c2 = skinToneLinearRgb(0.09, 0.30, 0.14, 0.5);\n"
            + "    vec3 c3 = skinTone(0.09, 0.30, 0.14, 1.0);\n"
            + "    fragColor = vec4(c1 + c2 + c3, 1.0);\n"
            + "}\n",
            encoding="utf-8",
        )
        subprocess.run([glslang, str(frag_path)], check=True)


def test_figure7_approx_comparison_grids(tmp_path):
    """Verify Figure 7 approximation comparison grids generate cleanly."""
    from skin_bssrdf.compare import plot_figure7_approx_comparison

    paths = plot_figure7_approx_comparison(tmp_path)
    assert len(paths) == 4
    expected_names = {
        "fig7_approx_compact.png",
        "fig7_approx_balanced.png",
        "fig7_approx_high.png",
        "fig7_approx_all.png",
    }
    assert {p.name for p in paths} == expected_names
    for p in paths:
        assert p.exists() and p.stat().st_size > 10000


def test_website_assets_and_integrity():
    """Verify docs/ GitHub Pages website files exist, stay synced with hueman.js, and have valid ARIA/ID refs."""
    from html.parser import HTMLParser

    root = Path(_REPO_ROOT)
    index_html = root / "docs" / "index.html"
    styles_css = root / "docs" / "css" / "styles.css"
    app_js = root / "docs" / "js" / "app.js"
    docs_hueman_js = root / "docs" / "js" / "hueman.js"
    root_hueman_js = root / "hueman-js" / "hueman.js"

    for p in (index_html, styles_css, app_js, docs_hueman_js):
        assert p.exists(), f"Missing website asset: {p}"

    assert docs_hueman_js.read_text(encoding="utf-8") == root_hueman_js.read_text(encoding="utf-8")

    class _IdChecker(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.ids: set[str] = set()
            self.refs: list[tuple[str, str, str]] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            d = {k: v for k, v in attrs if v is not None}
            if "id" in d:
                assert d["id"] not in self.ids, f"Duplicate id in docs/index.html: {d['id']!r}"
                self.ids.add(d["id"])
            for attr in ("for", "commandfor", "aria-labelledby", "aria-describedby"):
                if attr in d:
                    for tok in d[attr].split():
                        self.refs.append((tag, attr, tok))

    checker = _IdChecker()
    checker.feed(index_html.read_text(encoding="utf-8"))
    for tag, attr, ref in checker.refs:
        assert ref in checker.ids, f"Broken reference in docs/index.html: <{tag} {attr}={ref!r}>"


def test_default_colorimetry_maps_white_to_white():
    """Default illuminant is D65 (paper Section 4): R(lambda) = 1 maps to sRGB (1, 1, 1)."""
    from skin_bssrdf.renderer import xyz_to_linear_srgb

    ones = np.ones_like(WAVELENGTHS_NM)
    assert np.allclose(spectrum_to_srgb(ones), np.ones(3), atol=1e-3)
    assert np.allclose(xyz_to_linear_srgb(spectrum_to_xyz(ones)), np.ones(3), atol=1e-3)


def test_paper_optics_model_is_literal_equations():
    """optics_model='paper' reproduces Eqs. (6)-(8) exactly; 'calibrated' (default) changes only constants."""
    for cm, bm, ch in ((0.005, 0.7, 0.005), (0.15, 0.0, 0.01), (0.5, 0.7, 0.05)):
        opt = compute_layer_optics(SkinParameters(Cm=cm, Bm=bm, Ch=ch, optics_model="paper"))
        assert np.array_equal(opt.sigma_a_epi, sigma_a_epidermis(cm, bm))
        assert np.array_equal(opt.sigma_sp_epi, sigma_sp_epidermis())
        assert np.array_equal(opt.sigma_a_derm, sigma_a_dermis(ch, 0.75))
        assert np.array_equal(opt.sigma_sp_derm, sigma_sp_dermis())

    from skin_bssrdf.optics import CALIBRATED_OPTICS

    assert SkinParameters().optics_model == "calibrated"
    p = SkinParameters(Cm=0.15, Bm=0.0, Ch=0.02)
    assert p.rho_s == CALIBRATED_OPTICS.rho_s and p.d_epi == CALIBRATED_OPTICS.d_epi
    cal = compute_layer_optics(p)
    # Same absorption equations (6)-(7); only scattering constants differ
    assert np.array_equal(cal.sigma_a_epi, sigma_a_epidermis(0.15, 0.0))
    assert np.array_equal(cal.sigma_sp_epi, sigma_sp_epidermis(a_mie=CALIBRATED_OPTICS.a_mie, a_ray=CALIBRATED_OPTICS.a_ray))
    assert np.allclose(cal.sigma_sp_derm, CALIBRATED_OPTICS.dermis_scattering_ratio * cal.sigma_sp_epi)
    paper = SkinParameters(optics_model="paper")
    assert paper.rho_s == 0.3 and paper.d_epi == 0.25
    override = SkinParameters(rho_s=0.5, d_epi=0.1)
    assert override.rho_s == 0.5 and override.d_epi == 0.1

    with pytest.raises(ValueError):
        SkinParameters(optics_model="bogus")  # type: ignore[arg-type]


def test_two_layer_spatial_profile_no_aliasing_at_large_radius():
    """2*pi * int_0^40mm R_12(r) r dr == R_d for both boundary modes (previously up to 2.8x off)."""
    u, w = np.polynomial.legendre.leggauss(400)
    rs, ws = [], []
    for a, b in ((0.0, 0.05), (0.05, 1.0), (1.0, 8.0), (8.0, 40.0)):
        rs.append(a + 0.5 * (u + 1.0) * (b - a))
        ws.append(0.5 * (b - a) * w)
    r = np.concatenate(rs)
    wr = np.concatenate(ws)
    test_wl = np.array([400.0, 550.0, 700.0])
    for params in (SkinParameters(), SkinParameters(Ch=0.2)):
        for mode in ("matched", "symmetric_matched"):
            prof = two_layer_spatial_profile(r, params, boundary_mode=mode, wavelengths_nm=test_wl)
            # Diffusion multipole may have tiny negative lobes (~1e-5 of peak at Ch = 20%)
            assert prof.min() >= -1e-4 * prof.max()
            integ = 2.0 * np.pi * np.sum(prof * (r * wr)[:, None], axis=0)
            rd = two_layer_total_diffuse_reflectance(params, boundary_mode=mode, wavelengths_nm=test_wl)
            assert np.allclose(integ, rd, rtol=1e-6), (mode, integ, rd)


def test_multipole_geometric_acceleration_matches_brute_force():
    """The closed-form geometric tail of the infinite dipole series equals an explicit
    (2n+1)-dipole sum for large n."""
    opt = compute_layer_optics(SkinParameters())
    s = np.array([0.0, 1.0, 10.0])[:, None]
    sa, ssp = opt.sigma_a_epi[None, :], opt.sigma_sp_epi[None, :]
    d, n = 0.25, 400
    st = sa + ssp
    ap = ssp / st
    beta = np.sqrt(3.0 * sa * st + s * s)
    D = 1.0 / (3.0 * st)
    ell = 1.0 / st
    f0 = diffuse_fresnel_reflectance(1.4)
    zb0 = 2.0 * (1.0 + f0) / (1.0 - f0) * D
    zbd = 2.0 * D
    P = d + zb0 + zbd
    R = np.zeros_like(beta)
    T = np.zeros_like(beta)
    for i in range(-n, n + 1):
        zr = 2.0 * i * P + ell
        zv = 2.0 * i * P - ell - 2.0 * zb0
        R += 0.5 * ap * (np.sign(zr) * np.exp(-abs(zr) * beta) - np.sign(zv) * np.exp(-abs(zv) * beta))
        T += 0.5 * ap * (np.sign(d - zr) * np.exp(-abs(d - zr) * beta) - np.sign(d - zv) * np.exp(-abs(d - zv) * beta))
    R_fast, T_fast = multipole_profile_hankel(s[:, 0], opt.sigma_a_epi, opt.sigma_sp_epi, d, 1.4, 1.0)
    assert np.allclose(R_fast, R, atol=1e-12)
    assert np.allclose(T_fast, T, atol=1e-12)


def test_boundary_modes():
    """Only physically meaningful boundary modes exist and produce valid reflectances."""
    p = SkinParameters()
    for mode in ("matched", "symmetric_matched"):
        rd = two_layer_total_diffuse_reflectance(p, boundary_mode=mode)
        assert np.all((rd > 0.0) & (rd < 1.0))
    with pytest.raises(ValueError):
        two_layer_total_diffuse_reflectance(p, boundary_mode="unmatched")  # type: ignore[arg-type]


def test_paper_figure_exposure_constant_is_current():
    """PAPER_FIGURE_EXPOSURE matches its documented least-squares derivation."""
    from skin_bssrdf.compare import fit_paper_figure_exposure
    from skin_bssrdf.renderer import PAPER_FIGURE_EXPOSURE

    k, _ = fit_paper_figure_exposure()
    assert abs(k - PAPER_FIGURE_EXPOSURE) < 0.01


def test_multipole_source_inside_epidermis_over_domain():
    """Both optics models keep the multipole source (depth 1/sigma_t) inside the epidermis for
    every Cm in [0, 0.5] and Bm in [0, 1]; thinner slabs are rejected instead of silently
    flipping the sign of the transmittance."""
    from skin_bssrdf.optics import CALIBRATED_OPTICS, PAPER_OPTICS, max_epidermis_source_depth

    for consts in (CALIBRATED_OPTICS, PAPER_OPTICS):
        assert max_epidermis_source_depth(consts) < consts.d_epi
    opt = compute_layer_optics(SkinParameters(Cm=0.0))
    ell = 1.0 / (opt.sigma_a_epi + opt.sigma_sp_epi)
    assert np.isclose(ell.max(), max_epidermis_source_depth(CALIBRATED_OPTICS))
    with pytest.raises(ValueError):
        multipole_profile_hankel(0.0, opt.sigma_a_epi, opt.sigma_sp_epi, 0.9 * ell.max())
    with pytest.raises(ValueError):
        single_layer_spatial_profile(0.1, opt.sigma_a_epi, opt.sigma_sp_epi, 0.9 * ell.max())


def test_diffuse_reflectance_continuous_and_monotonic_in_melanin():
    """R_d decreases smoothly with Cm near 0 at every wavelength (a thin-slab sign flip previously
    halved the red reflectance below Cm ~ 1-2%)."""
    from skin_bssrdf.calibration import model_diffuse_reflectance
    from skin_bssrdf.optics import CALIBRATED_OPTICS

    cm = np.linspace(0.0, 0.05, 51)
    for bm in (0.0, 0.5, 1.0):
        rd = model_diffuse_reflectance(cm, np.full_like(cm, bm), np.full_like(cm, 0.03), CALIBRATED_OPTICS)
        steps = np.diff(rd, axis=0)
        assert np.all(steps < 0.0), bm
        assert np.max(np.abs(steps)) < 0.01, bm
        assert np.max(np.abs(np.diff(steps, axis=0))) < 2e-3, bm


def test_display_transform_order_is_consistent_across_render_modes():
    """Every render mode applies exposure first, then the display look to the subsurface color
    only; specular light (full_furnace veil, curved highlight) is added afterwards."""
    from skin_bssrdf.renderer import apply_colorfulness, linear_to_srgb, xyz_to_linear_srgb

    exposure, c = 1.7, 0.8
    p = SkinParameters(Cm=0.05, Bm=0.7, Ch=0.03, rho_s=0.0)
    sub_lin = xyz_to_linear_srgb(spectrum_to_xyz(compute_skin_patch_spectrum(p)))
    looked = apply_colorfulness(sub_lin * exposure, c)
    flat = compute_skin_patch_color(p, exposure=exposure, colorfulness=c)
    assert np.allclose(flat, linear_to_srgb(looked), atol=1e-12)

    # curved_patch with rho_s = 0 is the flat look times the Lambert-like shading term
    img = render_uniform_patch(p, width=33, height=33, furnace_specular="curved_patch", exposure=exposure, colorfulness=c)
    lz = np.sqrt(1.0 - 0.22 ** 2 - 0.25 ** 2)
    assert np.allclose(img[16, 16], linear_to_srgb((0.88 + 0.12 * lz) * looked), atol=1e-12)

    # full_furnace: the white veil is added after the look
    p_oily = SkinParameters(Cm=0.05, Bm=0.7, Ch=0.03, rho_s=1.0)
    sub = xyz_to_linear_srgb(spectrum_to_xyz(compute_skin_patch_spectrum(p_oily)))
    veil = xyz_to_linear_srgb(spectrum_to_xyz(compute_skin_patch_spectrum(p_oily, "full_furnace"))) - sub
    full = compute_skin_patch_color(p_oily, "full_furnace", exposure=exposure, colorfulness=c)
    assert np.allclose(full, linear_to_srgb(apply_colorfulness(sub * exposure, c) + veil * exposure), atol=1e-12)

    # Spatial renderers honor exposure and colorfulness too
    base = render_spatial_bssrdf_patch(p, width=16, height=16, mode="checkerboard_albedo")["sharp_srgb"]
    styled = render_spatial_bssrdf_patch(
        p, width=16, height=16, mode="checkerboard_albedo", exposure=exposure, colorfulness=c
    )["sharp_srgb"]
    assert not np.allclose(base, styled)
