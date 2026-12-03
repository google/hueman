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
Validation and visual/quantitative comparison suite against Donner & Jensen (2006)
"A Spectral BSSRDF for Shading Human Skin".

The paper figures (3-8) are reproduced with the paper's own constants (`optics_model="paper"`,
`boundary_mode="symmetric_matched"`, `PAPER_FIGURE_EXPOSURE`) and compared with mean swatch
colors extracted from the paper's PDF:
- Figure 1: Spectral absorption coefficients of hemoglobin, melanins, and baseline skin.
- Figure 3: Melanin volume fraction sweep (Cm = 0.1% to 50%).
- Figure 4: Hemoglobin volume fraction sweep (Ch = 0.1% to 20%).
- Figure 5: Melanin type blend sweep (Bm = 0 to 1).
- Figure 6: Surface oiliness sweep (rho_s = 0 to 1) across furnace specular modes.
- Figure 7: 5x4 parameter grid across (Cm, Ch, Bm), plus exact-vs-approximation grids.
- Figure 8: Caucasian, Asian, and African skin types.
- Figure 9: total diffuse reflectance spectra with the paper constants (left) and validation of
  the default NIST-calibrated constants against measured skin (right).
- Spatial BSSRDF demo: subsurface red color bleeding across an illumination boundary and
  checkerboard albedo blurring (Section 3.6).
"""

from __future__ import annotations
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-skin-bssrdf")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import numpy as np

from .approx import (
    ApproxPreset,
    approx_skin_srgb,
    physical_to_ch,
    physical_to_cm,
)
from .multipole import (
    two_layer_spatial_profile,
    two_layer_total_diffuse_reflectance,
)
from .optics import (
    SkinParameters,
    sigma_a_baseline,
    sigma_a_eumelanin,
    sigma_a_pheomelanin,
)
from .renderer import (
    PAPER_FIGURE_EXPOSURE,
    compute_skin_patch_color,
    compute_skin_patch_spectrum,
    linear_to_srgb,
    render_spatial_bssrdf_patch,
    render_uniform_patch,
    spectrum_to_xyz,
    xyz_to_linear_srgb,
)
from .spectral_data import (
    SIGMA_A_DEOXY_HB_MM_INV,
    SIGMA_A_OXY_HB_MM_INV,
    WAVELENGTHS_NM,
)

# Mean sRGB values (0-255) extracted directly from the embedded 450x600 patch JPEGs
# inside Donner & Jensen's original `skin_bssrdf.pdf`.
PAPER_FIG3_RGB = np.array([
    [232.0, 184.4, 169.0],  # Cm = 0.1%
    [212.9, 160.7, 137.6],  # Cm = 1%
    [194.9, 142.8, 119.0],  # Cm = 2%
    [157.4, 112.4,  91.3],  # Cm = 5%
    [123.6,  89.2,  69.7],  # Cm = 10%
    [ 93.9,  67.5,  47.3],  # Cm = 20%
    [ 78.7,  55.0,  33.3],  # Cm = 30%
    [ 59.3,  37.8,  16.6],  # Cm = 50%
]) / 255.0

PAPER_FIG4_RGB = np.array([
    [235.9, 194.2, 174.2],  # Ch = 0.1%
    [229.3, 177.6, 166.0],  # Ch = 1%
    [215.8, 157.5, 158.1],  # Ch = 5%
    [207.3, 150.2, 155.5],  # Ch = 10%
    [196.8, 145.5, 153.2],  # Ch = 20%
]) / 255.0

PAPER_FIG5_RGB = np.array([
    [82.9, 53.1, 21.3],  # Bm = 0
    [72.9, 46.9, 19.6],  # Bm = 0.25
    [65.1, 41.7, 18.1],  # Bm = 0.5
    [59.3, 37.8, 16.6],  # Bm = 0.7
    [52.2, 32.4, 15.1],  # Bm = 1
]) / 255.0

PAPER_FIG6_RGB = np.array([
    [221.9, 161.2, 130.6],  # rho_s = 0
    [213.4, 155.6, 126.6],  # rho_s = 0.25
    [204.8, 149.9, 122.4],  # rho_s = 0.5
    [196.2, 144.2, 118.1],  # rho_s = 0.75
    [187.4, 138.6, 114.0],  # rho_s = 1
]) / 255.0

PAPER_FIG7_RGB = np.array([
    # Row 0: Ch = 0.1%, Bm = 1.0
    [[239.7, 197.3, 177.0], [229.7, 182.1, 156.5], [178.0, 130.1, 106.4], [88.1, 63.2, 44.9], [52.3, 31.9, 14.0]],
    # Row 1: Ch = 1%, Bm = 0.7
    [[233.8, 180.9, 169.1], [225.0, 169.8, 153.1], [182.1, 130.2, 109.0], [95.0, 68.1, 47.5], [59.7, 37.6, 15.7]],
    # Row 2: Ch = 5%, Bm = 0.3
    [[220.7, 160.8, 161.5], [214.5, 154.8, 150.0], [184.4, 129.6, 112.2], [107.6, 75.8, 51.3], [71.8, 45.8, 18.4]],
    # Row 3: Ch = 10%, Bm = 0.0
    [[212.3, 153.6, 159.0], [207.8, 149.8, 149.3], [186.3, 131.4, 114.9], [120.1, 82.8, 54.5], [84.0, 53.3, 20.6]],
]) / 255.0

PAPER_FIG8_PATCH_RGB = np.array([
    [172.5, 130.1, 113.6],  # Caucasian rendering
    [154.4, 100.5,  66.4],  # Asian rendering
    [ 50.3,  28.2,  11.2],  # African rendering
]) / 255.0

PAPER_FIG8_PHOTO_RGB = np.array([
    [176.0, 131.8, 121.1],  # Caucasian photograph
    [194.4, 136.2,  96.5],  # Asian photograph
    [ 59.3,  39.0,  23.0],  # African photograph
]) / 255.0


# Parameters of the paper figures (all with optics_model="paper").
FIG3_CMS = [0.001, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]  # Bm = 0.7, Ch = 0.5%, rho_s = 0.5
FIG4_CHS = [0.001, 0.01, 0.05, 0.10, 0.20]  # Cm = 1%, Bm = 0.5, rho_s = 0.5
FIG5_BMS = [0.0, 0.25, 0.5, 0.7, 1.0]  # Cm = 50%, Ch = 0.1%, rho_s = 0.5
FIG6_RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]  # Cm = 2%, Bm = 0.5, Ch = 0.5%
# Figure 7 (rho_s = 0.4). The paper prints column labels Cm = 0.5%, 3%, 10%, 30%, 40%, but its
# swatches are matched much better by 0.1%, 0.5%, 3%, 20%, 50% under its own model (mean sRGB
# error 13.2/255 vs. 22.9/255 at PAPER_FIGURE_EXPOSURE), so the latter are used.
FIG7_CMS = [0.001, 0.005, 0.03, 0.20, 0.50]
FIG7_ROWS = [(0.001, 1.0), (0.010, 0.7), (0.050, 0.3), (0.100, 0.0)]  # (Ch, Bm)
FIG7_ROW_LABELS = [f"$C_h={ch * 100:g}\\%, \\beta_m={bm:.1f}$" for ch, bm in FIG7_ROWS]
FIG7_CM_HEADERS = [f"{cm * 100:g}%" for cm in FIG7_CMS]


def _paper(cm: float, bm: float, ch: float, rho_s: float) -> SkinParameters:
    return SkinParameters(Cm=cm, Bm=bm, Ch=ch, rho_s=rho_s, optics_model="paper")


def _fig3_params() -> list[SkinParameters]:
    return [_paper(cm, 0.7, 0.005, 0.5) for cm in FIG3_CMS]


def _fig4_params() -> list[SkinParameters]:
    return [_paper(0.01, 0.5, ch, 0.5) for ch in FIG4_CHS]


def _fig5_params() -> list[SkinParameters]:
    return [_paper(0.50, bm, 0.001, 0.5) for bm in FIG5_BMS]


def _fig7_params() -> list[list[SkinParameters]]:
    return [[_paper(cm, bm, ch, 0.4) for cm in FIG7_CMS] for ch, bm in FIG7_ROWS]


def _paper_swatch_cases() -> list[tuple[SkinParameters, np.ndarray]]:
    """(parameters, paper mean sRGB) pairs for Figures 3, 4, 5 and 7 of the paper."""
    cases = list(zip(_fig3_params(), PAPER_FIG3_RGB))
    cases += list(zip(_fig4_params(), PAPER_FIG4_RGB))
    cases += list(zip(_fig5_params(), PAPER_FIG5_RGB))
    for row, ref_row in zip(_fig7_params(), PAPER_FIG7_RGB):
        cases += list(zip(row, ref_row))
    return cases


def fit_paper_figure_exposure(
    optics_model: str = "paper",
    boundary_mode: str = "symmetric_matched",
) -> tuple[float, float]:
    """
    Least-squares linear-RGB exposure k minimizing sum ||k * ours - paper||^2 over the paper's
    Figure 3/4/5/7 mean swatch colors (white furnace, `attenuate_only`).

    Returns:
        (k, mean absolute sRGB error in units of 1/255 at that exposure).
    """
    ours, ref = [], []
    for p, ref_srgb in _paper_swatch_cases():
        p_model = SkinParameters(Cm=p.Cm, Bm=p.Bm, Ch=p.Ch, rho_s=p.rho_s, optics_model=optics_model)  # type: ignore[arg-type]
        spec = compute_skin_patch_spectrum(p_model, furnace_specular="attenuate_only", boundary_mode=boundary_mode)  # type: ignore[arg-type]
        ours.append(np.maximum(xyz_to_linear_srgb(spectrum_to_xyz(spec)), 0.0))
        c = np.asarray(ref_srgb, dtype=np.float64)
        ref.append(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))
    o = np.array(ours)
    r = np.array(ref)
    k = float(np.sum(o * r) / np.sum(o * o))
    err = float(np.mean(np.abs(linear_to_srgb(k * o) - linear_to_srgb(r))) * 255.0)
    return k, err


def plot_figure1_absorption(output_dir: Path) -> Path:
    """Reproduce Figure 1: Spectral absorption coefficients of chromophores and baseline skin."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 5.2), dpi=160)

    ax.semilogy(WAVELENGTHS_NM, SIGMA_A_DEOXY_HB_MM_INV, "g--", lw=1.8, label="Deoxy-hemoglobin")
    ax.semilogy(WAVELENGTHS_NM, SIGMA_A_OXY_HB_MM_INV, "r-", lw=1.8, label="Oxy-hemoglobin")
    ax.semilogy(WAVELENGTHS_NM, sigma_a_eumelanin(WAVELENGTHS_NM), color="#7b2cbf", ls="--", lw=1.8, label="Eumelanin (Eq. 3)")
    ax.semilogy(WAVELENGTHS_NM, sigma_a_pheomelanin(WAVELENGTHS_NM), color="#0077b6", ls=":", lw=2.0, label="Pheomelanin (Eq. 4)")
    ax.semilogy(WAVELENGTHS_NM, sigma_a_baseline(WAVELENGTHS_NM), color="#00b4d8", ls="-.", lw=1.8, label="Baseline (Eq. 5)")

    ax.set_xlim(400, 700)
    ax.set_ylim(0.01, 1000.0)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Absorption Coefficient ($\\mathrm{mm}^{-1}$)")
    ax.set_title("Our Reproduction of Figure 1")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    out_path = output_dir / "fig1_absorption_spectra.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_figure9_reflectance(output_dir: Path) -> Path:
    """
    Left: reproduction of Figure 9 (total diffuse reflectance of the 4 NCSU-matched skin types)
    with the paper's own constants. Right: validation of the default NIST-calibrated constants
    against measured skin (NIST Reference Data Set of Human Skin Reflectance): measured spectra
    vs. per-subject model fits for subjects spanning the measured lightness range.
    """
    from .calibration import fit_subjects

    curves = [
        ("NCSU #117 (Light Caucasian): $C_m=1.2\\%, \\beta_m=0.0, C_h=1.5\\%$", 0.012, 0.0, 0.015, "r-"),
        ("NCSU #95 (Dark Caucasian): $C_m=3\\%, \\beta_m=0.0, C_h=4\\%$", 0.030, 0.0, 0.040, "g--"),
        ("NCSU #82 (Asian): $C_m=5.3\\%, \\beta_m=0.0, C_h=4\\%$", 0.053, 0.0, 0.040, "b-."),
        ("NCSU #110 (African-American): $C_m=13\\%, \\beta_m=1.0, C_h=1\\%$", 0.130, 1.0, 0.010, "m:"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), dpi=160)

    ax0 = axes[0]
    for label, cm, bm, ch, style in curves:
        p_lit = SkinParameters(Cm=cm, Bm=bm, Ch=ch, optics_model="paper")
        rd_lit = two_layer_total_diffuse_reflectance(p_lit, boundary_mode="symmetric_matched")
        ax0.plot(WAVELENGTHS_NM, rd_lit, style, lw=2.0, label=label)
    ax0.set_xlim(400, 700)
    ax0.set_ylim(0.0, 0.70)
    ax0.set_xlabel("Wavelength (nm)")
    ax0.set_ylabel("Reflectance $R_d(\\lambda)$")
    ax0.set_title("Paper constants, Eqs. (3)-(8) (Fig. 9 parameters)")
    ax0.grid(True, ls=":", alpha=0.4)
    ax0.legend(loc="upper left", fontsize=7.0)

    ax1 = axes[1]
    fit = fit_subjects()
    lightness = spectrum_to_xyz(fit.measured)[:, 1]
    order = np.argsort(-lightness)
    picks = order[np.linspace(0, len(order) - 1, 5).round().astype(int)]
    de = fit.delta_e_ab
    colors = plt.cm.copper(np.linspace(0.95, 0.15, len(picks)))
    for col, k in zip(colors, picks):
        ax1.plot(WAVELENGTHS_NM, fit.measured[k], "-", color=col, lw=2.0,
                 label=f"Subject {k + 1}: $C_m$={100 * fit.cm[k]:.1f}%, $C_h$={100 * fit.ch[k]:.1f}%, $\\Delta E$={de[k]:.2f}")
        ax1.plot(WAVELENGTHS_NM, fit.predicted[k], "--", color=col, lw=1.4)
    ax1.set_xlim(400, 700)
    ax1.set_ylim(0.0, 0.70)
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("Reflectance factor (8$^\\circ$/hemispherical)")
    ax1.set_title(f"Calibrated constants vs. NIST measured skin (solid) \n100 subjects: mean $\\Delta E^*_{{ab}}$ = {de.mean():.2f}, max {de.max():.2f}")
    ax1.grid(True, ls=":", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=6.5)

    fig.tight_layout()
    out_path = output_dir / "fig9_reflectance_validation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _render_comparison_rows(
    title: str,
    col_labels: list[str],
    param_list: list[SkinParameters],
    reference_rows: list[tuple[str, np.ndarray]],
    output_path: Path,
) -> Path:
    """
    Render a multi-row 2D patch comparison figure: one row per `(label, (n_cols, 3) sRGB)`
    reference, then our renderings of `param_list` (paper constants, `symmetric_matched`,
    `PAPER_FIGURE_EXPOSURE`) in the `attenuate_only`, `full_furnace` (+rho_dr specular veil)
    and `curved_patch` furnace modes.
    """
    patch_h, patch_w = 120, 90

    def solid(rgb: np.ndarray) -> np.ndarray:
        return np.broadcast_to(rgb, (patch_h, patch_w, 3))

    def rendered(mode: str) -> list[np.ndarray]:
        return [
            render_uniform_patch(
                p, width=patch_w, height=patch_h, furnace_specular=mode,  # type: ignore[arg-type]
                boundary_mode="symmetric_matched", exposure=PAPER_FIGURE_EXPOSURE,
            )
            for p in param_list
        ]

    rows_data: list[tuple[str, list[np.ndarray]]] = [
        (label, [solid(rgb) for rgb in ref]) for label, ref in reference_rows
    ]
    rows_data += [
        ("White Furnace\n(attenuate_only)", rendered("attenuate_only")),
        ("White Furnace\n(full_furnace)", rendered("full_furnace")),
        ("Curved Patch\n(With Sheen)", rendered("curved_patch")),
    ]

    n_rows, n_cols = len(rows_data), len(param_list)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(max(8.0, 1.55 * n_cols + 2.0), 1.85 * n_rows + 0.8),
        dpi=160,
        squeeze=False,
    )
    for r_idx, (row_label, patches) in enumerate(rows_data):
        for c_idx, patch in enumerate(patches):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(patch, 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            # Annotate mean sRGB triplet at bottom of patch
            mean_255 = np.round(np.mean(patch, axis=(0, 1)) * 255).astype(int)
            ax.set_xlabel(f"({mean_255[0]}, {mean_255[1]}, {mean_255[2]})", fontsize=7.5, labelpad=3)
            if r_idx == 0:
                ax.set_title(col_labels[c_idx], fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=8.5, fontweight="bold", rotation=90, labelpad=8)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_figure3_melanin_sweep(output_dir: Path) -> Path:
    """Reproduce Figure 3: Melanin fraction Cm sweep from 0.1% to 50% (Bm=0.7, Ch=0.5%, rho_s=0.5)."""
    return _render_comparison_rows(
        title="Figure 3 Comparison: Melanin Volume Fraction $C_m$ ($\\beta_m=0.7, C_h=0.5\\%, \\rho_s=0.5$)",
        col_labels=[f"$C_m={c * 100:g}\\%$" for c in FIG3_CMS],
        param_list=_fig3_params(),
        reference_rows=[("Paper Reference", PAPER_FIG3_RGB)],
        output_path=output_dir / "fig3_melanin_sweep.png",
    )


def plot_figure4_hemoglobin_sweep(output_dir: Path) -> Path:
    """Reproduce Figure 4: Hemoglobin fraction Ch sweep from 0.1% to 20% (Cm=1%, Bm=0.5, rho_s=0.5)."""
    return _render_comparison_rows(
        title="Figure 4 Comparison: Hemoglobin Fraction $C_h$ ($C_m=1\\%, \\beta_m=0.5, \\rho_s=0.5$)",
        col_labels=[f"$C_h={c * 100:g}\\%$" for c in FIG4_CHS],
        param_list=_fig4_params(),
        reference_rows=[("Paper Reference", PAPER_FIG4_RGB)],
        output_path=output_dir / "fig4_hemoglobin_sweep.png",
    )


def plot_figure5_melanin_blend_sweep(output_dir: Path) -> Path:
    """Reproduce Figure 5: Melanin type blend Bm sweep from 0 to 1 (Cm=50%, Ch=0.1%, rho_s=0.5)."""
    return _render_comparison_rows(
        title="Figure 5 Comparison: Melanin Type Blend $\\beta_m$ ($C_m=50\\%, C_h=0.1\\%, \\rho_s=0.5$)",
        col_labels=[f"$\\beta_m={b:g}$" for b in FIG5_BMS],
        param_list=_fig5_params(),
        reference_rows=[("Paper Reference", PAPER_FIG5_RGB)],
        output_path=output_dir / "fig5_melanin_blend_sweep.png",
    )


def plot_figure6_oiliness_sweep(output_dir: Path) -> Path:
    """Reproduce Figure 6: Oiliness rho_s sweep from 0 to 1 (Cm=2%, Bm=0.5, Ch=0.5%)."""
    return _render_comparison_rows(
        title="Figure 6 Comparison: Surface Oiliness $\\rho_s$ Across Furnace Specular Modes",
        col_labels=[f"$\\rho_s={r:g}$" for r in FIG6_RHOS],
        param_list=[_paper(0.02, 0.5, 0.005, r) for r in FIG6_RHOS],
        reference_rows=[("Paper Reference", PAPER_FIG6_RGB)],
        output_path=output_dir / "fig6_oiliness_sweep.png",
    )


def plot_figure7_grid(output_dir: Path) -> Path:
    """
    Reproduce Figure 7: 5x4 grid across Cm in FIG7_CMS and (Ch, Bm) in FIG7_ROWS with
    rho_s = 0.4 (see FIG7_CMS for why the Cm values differ from the paper's printed labels).
    """
    fig, axes = plt.subplots(4, 10, figsize=(15.5, 6.8), dpi=160)
    patch_h, patch_w = 100, 75
    paper_labels = ["0.5%", "3%", "10%", "30%", "40%"]

    for r_idx, (row_params, row_label) in enumerate(zip(_fig7_params(), FIG7_ROW_LABELS)):
        for c_idx, params in enumerate(row_params):
            # Left 5 columns: Paper Figure 7 reference swatch
            ax_ref = axes[r_idx, c_idx]
            ref_patch = np.broadcast_to(PAPER_FIG7_RGB[r_idx, c_idx], (patch_h, patch_w, 3))
            ax_ref.imshow(np.clip(ref_patch, 0.0, 1.0))
            ax_ref.set_xticks([])
            ax_ref.set_yticks([])

            # Right 5 columns: Our 2D Patch rendering
            ax_ours = axes[r_idx, c_idx + 5]
            our_patch = render_uniform_patch(
                params,
                width=patch_w,
                height=patch_h,
                furnace_specular="curved_patch",
                boundary_mode="symmetric_matched",
                exposure=PAPER_FIGURE_EXPOSURE,
            )
            ax_ours.imshow(np.clip(our_patch, 0.0, 1.0))
            ax_ours.set_xticks([])
            ax_ours.set_yticks([])

            if r_idx == 0:
                ax_ref.set_title(f"Paper (labeled {paper_labels[c_idx]})", fontsize=7.5)
                ax_ours.set_title(f"Ours\n$C_m$={FIG7_CM_HEADERS[c_idx]}", fontsize=7.5)
            if c_idx == 0:
                ax_ref.set_ylabel(row_label, fontsize=8.0, fontweight="bold")

    fig.suptitle(
        "Figure 7 Comparison: 5x4 Parameter Grid (Left 5 Columns: Paper Reference, Right 5 Columns: Our 2D Patches)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / "fig7_parameter_grid.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _figure7_exact_and_approx(presets: tuple[ApproxPreset, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Exact sRGB (default model, colorfulness 0) and approximations on the Figure 7 grid: (4, 5, 3)."""
    exact = np.array([
        [compute_skin_patch_color(SkinParameters(Cm=cm, Bm=bm, Ch=ch)) for cm in FIG7_CMS] for ch, bm in FIG7_ROWS
    ])
    approx = {
        p: np.array([
            [approx_skin_srgb(float(physical_to_cm(cm)), bm, float(physical_to_ch(ch)), preset=p, colorfulness=0.0) for cm in FIG7_CMS]
            for ch, bm in FIG7_ROWS
        ])
        for p in presets
    }
    return exact, approx


def _plot_figure7_approx_grid(output_dir: Path, preset: ApproxPreset, gt_grid: np.ndarray, ap_grid: np.ndarray) -> Path:
    preset_labels = {
        "compact": "Compact (56 floats/ch)",
        "balanced": "Balanced (72 floats/ch)",
        "high": "High (108 floats/ch)",
    }
    fig, axes = plt.subplots(4, 10, figsize=(15.5, 7.2), dpi=160)
    patch_h, patch_w = 100, 75
    err_grid = np.max(np.abs(gt_grid - ap_grid), axis=-1) * 255.0

    for r_idx, row_label in enumerate(FIG7_ROW_LABELS):
        for c_idx in range(len(FIG7_CMS)):
            for col, rgb, label in (
                (c_idx, gt_grid[r_idx, c_idx], "Ground Truth"),
                (c_idx + 5, ap_grid[r_idx, c_idx], f"Approx ({preset})"),
            ):
                ax = axes[r_idx, col]
                ax.imshow(np.clip(np.broadcast_to(rgb, (patch_h, patch_w, 3)), 0.0, 1.0))
                ax.set_xticks([])
                ax.set_yticks([])
                u8 = np.round(rgb * 255.0).astype(int)
                if col < 5:
                    ax.set_xlabel(f"({u8[0]}, {u8[1]}, {u8[2]})", fontsize=6.5, labelpad=2)
                else:
                    ax.set_xlabel(f"({u8[0]}, {u8[1]}, {u8[2]})\n$\\Delta$={err_grid[r_idx, c_idx]:.2f}/255", fontsize=6.3, labelpad=2)
                if r_idx == 0:
                    ax.set_title(f"{label}\n$C_m$={FIG7_CM_HEADERS[c_idx]}", fontsize=7.5)
            if c_idx == 0:
                axes[r_idx, 0].set_ylabel(row_label, fontsize=8.0, fontweight="bold")

    fig.suptitle(
        f"Figure 7 Grid \u2014 Ground Truth vs. {preset_labels[preset]} Approximation "
        f"(Grid Max $\\Delta$sRGB = {err_grid.max():.2f}/255, Mean = {err_grid.mean():.2f}/255)",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = output_dir / f"fig7_approx_{preset}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_figure7_approx_grid(
    output_dir: Path,
    preset: ApproxPreset = "balanced",
) -> Path:
    """
    Generate a 5x4 parameter grid (same Cm, Ch, Bm grid as Figure 7) comparing
    Ground Truth (`compute_skin_patch_color` with default parameters) on the left 5 columns
    against the closed-form polynomial approximation (`approx_skin_srgb`, colorfulness 0) on
    the right 5 columns.
    """
    gt_grid, ap = _figure7_exact_and_approx((preset,))
    return _plot_figure7_approx_grid(output_dir, preset, gt_grid, ap[preset])


def plot_figure7_approx_comparison(output_dir: Path) -> list[Path]:
    """
    Generate the three per-preset 4x10 Figure 7 comparison grids (`fig7_approx_compact.png`,
    `fig7_approx_balanced.png`, `fig7_approx_high.png`) plus a combined overview
    (`fig7_approx_all.png`) comparing Ground Truth against all 3 approximations simultaneously.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    presets: tuple[ApproxPreset, ...] = ("compact", "balanced", "high")
    gt_grid, ap_grids = _figure7_exact_and_approx(presets)
    paths = [_plot_figure7_approx_grid(output_dir, p, gt_grid, ap_grids[p]) for p in presets]

    # Combined 4 rows x 20 columns figure (Ground Truth | Compact | Balanced | High)
    fig, axes = plt.subplots(4, 20, figsize=(22.0, 7.6), dpi=160)
    patch_h, patch_w = 100, 75
    block_specs = [("Ground Truth", gt_grid, None)] + [
        (p.capitalize(), ap_grids[p], np.max(np.abs(gt_grid - ap_grids[p]), axis=-1) * 255.0) for p in presets
    ]

    for b_idx, (b_title, grid_rgb, err_grid) in enumerate(block_specs):
        col_offset = b_idx * 5
        for r_idx, row_label in enumerate(FIG7_ROW_LABELS):
            for c_idx in range(5):
                ax = axes[r_idx, col_offset + c_idx]
                rgb = grid_rgb[r_idx, c_idx]
                u8 = np.round(rgb * 255.0).astype(int)
                ax.imshow(np.clip(np.broadcast_to(rgb, (patch_h, patch_w, 3)), 0.0, 1.0))
                ax.set_xticks([])
                ax.set_yticks([])
                if err_grid is None:
                    ax.set_xlabel(f"({u8[0]},{u8[1]},{u8[2]})", fontsize=5.8, labelpad=2)
                else:
                    e_val = float(err_grid[r_idx, c_idx])
                    ax.set_xlabel(f"({u8[0]},{u8[1]},{u8[2]})\n$\\Delta$={e_val:.2f}/255", fontsize=5.5, labelpad=2)
                if r_idx == 0:
                    ax.set_title(f"{b_title}\n$C_m$={FIG7_CM_HEADERS[c_idx]}", fontsize=6.8)
                if b_idx == 0 and c_idx == 0:
                    ax.set_ylabel(row_label, fontsize=7.8, fontweight="bold")

    fig.suptitle(
        "Figure 7 Parameter Grid (5x4): Ground Truth vs. Compact, Balanced, and High Approximations "
        f"(grid max {max(float(np.max(b[2])) for b in block_specs[1:]):.2f}/255)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.subplots_adjust(hspace=0.28)
    all_path = output_dir / "fig7_approx_all.png"
    fig.savefig(all_path)
    plt.close(fig)
    paths.append(all_path)
    return paths


def plot_figure8_skin_types(output_dir: Path) -> Path:
    """
    Reproduce Figure 8 with the parameters of its caption: Caucasian (Cm=0.5%, Bm=0.7, Ch=0.5%),
    Asian (Cm=15%, Bm=0, Ch=1%) and African (Cm=50%, Bm=0.7, Ch=5%), all with rho_s=0.3. An
    extra Asian column uses Cm=4.5%, close to the Asian spectrum of Figure 9 (#82: Cm=5.3%); it
    matches the paper's Asian photograph better (mean error ~13/255 vs. ~46/255), while the caption
    value matches the paper's Asian rendering better (~17/255 vs. ~37/255). Reference rows: mean
    colors of the paper's Figure 8 renderings and photographs.
    """
    col_labels = [
        "Caucasian\n($C_m=0.5\\%, \\beta_m=0.7, C_h=0.5\\%$)",
        "Asian (Fig. 9 Range)\n($C_m=4.5\\%, \\beta_m=0, C_h=1\\%$)",
        "Asian (Fig. 8 Caption)\n($C_m=15\\%, \\beta_m=0, C_h=1\\%$)",
        "African\n($C_m=50\\%, \\beta_m=0.7, C_h=5\\%$)",
    ]
    param_list = [
        _paper(0.005, 0.7, 0.005, 0.3),
        _paper(0.045, 0.0, 0.010, 0.3),
        _paper(0.150, 0.0, 0.010, 0.3),
        _paper(0.500, 0.7, 0.050, 0.3),
    ]
    # Map the 4 columns to the 3 paper columns (Caucasian=0, Asian=1, Asian=1, African=2)
    ref_indices = [0, 1, 1, 2]
    return _render_comparison_rows(
        title="Figure 8 Comparison: Simulated Skin Types vs. Paper 3D Renderings & Photographs",
        col_labels=col_labels,
        param_list=param_list,
        reference_rows=[
            ("Paper 3D\nRendering", PAPER_FIG8_PATCH_RGB[ref_indices]),
            ("Paper Real\nPhotograph", PAPER_FIG8_PHOTO_RGB[ref_indices]),
        ],
        output_path=output_dir / "fig8_skin_types.png",
    )


def plot_spatial_bssrdf_demo(output_dir: Path) -> Path:
    """
    Generate a 4-panel figure demonstrating the spatially resolved 2D BSSRDF R_12(r, lambda):
    1. Radial reflectance profile R_12(r, lambda) at 450nm (Blue), 550nm (Green), and 650nm (Red),
       showing deeper/wider red dermis diffusion vs. narrow blue epidermis scattering.
    2. 2D White-Furnace Illumination Edge Patch (showing red subsurface color bleeding into shadow).
    3. 1D Horizontal Scanline Profile across the illumination boundary (showing red tail).
    4. Section 3.6 Albedo Checkerboard Texture convolved with R_12(r, lambda) vs. un-scattered.
    """
    params = SkinParameters(Cm=0.02, Bm=0.7, Ch=0.03)
    r_mm = np.linspace(0.05, 8.0, 200)
    r_prof = two_layer_spatial_profile(
        r_mm,
        params=params,
        boundary_mode="matched",
        wavelengths_nm=np.array([450.0, 550.0, 650.0]),
    )

    edge_res = render_spatial_bssrdf_patch(
        params=params,
        width=192,
        height=192,
        patch_size_mm=16.0,
        mode="illumination_edge",
    )
    checker_res = render_spatial_bssrdf_patch(
        params=params,
        width=192,
        height=192,
        patch_size_mm=12.0,
        mode="checkerboard_albedo",
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=160)

    # Panel 1: Radial diffusion profiles R_12(r)
    ax0 = axes[0, 0]
    ax0.semilogy(r_mm, np.maximum(r_prof[:, 2], 1e-8), "r-", lw=2.0, label="650 nm (Red - Dermis dominated)")
    ax0.semilogy(r_mm, np.maximum(r_prof[:, 1], 1e-8), "g--", lw=2.0, label="550 nm (Green - Hemoglobin absorption)")
    ax0.semilogy(r_mm, np.maximum(r_prof[:, 0], 1e-8), "b:", lw=2.0, label="450 nm (Blue - Epidermis dominated)")
    ax0.set_xlabel("Radial Distance $r$ (mm)")
    ax0.set_ylabel("Diffuse Reflectance Profile $R(r)$ ($\\mathrm{mm}^{-2}$)")
    ax0.set_title("Two-Layer Spatial Diffusion Profile $R_{12}(r, \\lambda)$")
    ax0.grid(True, which="both", ls=":", alpha=0.4)
    ax0.legend(loc="upper right", fontsize=8.5)

    # Panel 2: 2D Illumination Edge Patch (top half sharp, bottom half BSSRDF scattered)
    ax1 = axes[0, 1]
    combined_edge = np.vstack([
        edge_res["sharp_srgb"][:96],
        edge_res["scattered_srgb"][96:],
    ])
    ax1.imshow(combined_edge, extent=[-8.0, 8.0, -8.0, 8.0])
    ax1.axhline(0.0, color="white", ls="--", lw=1.0)
    ax1.text(-7.4, 6.2, "Top: No Subsurface Transport (Sharp Mask)", color="white", fontsize=8.5, fontweight="bold")
    ax1.text(-7.4, -6.8, "Bottom: 2D BSSRDF Convolution (Red Bleeding)", color="white", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Position $x$ (mm)")
    ax1.set_ylabel("Position $y$ (mm)")
    ax1.set_title("2D Patch Under Central-Band White Furnace")

    # Panel 3: Horizontal scanline showing red subsurface bleeding at terminator x = +/- 4mm
    ax2 = axes[1, 0]
    x_mm = edge_res["x_mm"]
    scan_lin = edge_res["scanline_scattered_linear"]
    # Normalize each channel to its center (x=0) value to visualize relative spatial roll-off
    center_idx = len(x_mm) // 2
    norm_lin = scan_lin / np.maximum(scan_lin[center_idx], 1e-8)
    ax2.plot(x_mm, norm_lin[:, 0], "r-", lw=2.0, label="Red channel (bleeds farthest into shadow)")
    ax2.plot(x_mm, norm_lin[:, 1], "g--", lw=1.8, label="Green channel")
    ax2.plot(x_mm, norm_lin[:, 2], "b:", lw=1.8, label="Blue channel")
    ax2.axvline(-4.0, color="k", ls=":", alpha=0.5, label="White Furnace Mask Boundary")
    ax2.axvline(4.0, color="k", ls=":", alpha=0.5)
    ax2.set_xlim(-8.0, 8.0)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xlabel("Position $x$ (mm)")
    ax2.set_ylabel("Normalized Linear RGB Exitance")
    ax2.set_title("Subsurface Color Bleeding Across Shadow Terminator")
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel 4: Albedo Texture Modulation (Section 3.6)
    ax3 = axes[1, 1]
    combined_checker = np.hstack([
        checker_res["sharp_srgb"][:, :96],
        checker_res["scattered_srgb"][:, 96:],
    ])
    ax3.imshow(combined_checker, extent=[-6.0, 6.0, -6.0, 6.0])
    ax3.axvline(0.0, color="white", ls="--", lw=1.2)
    ax3.text(-5.6, 4.8, "Left: Unblurred Albedo", color="black", bbox=dict(facecolor="white", alpha=0.7, pad=2), fontsize=8.5)
    ax3.text(0.4, 4.8, "Right: BSSRDF Convolved", color="black", bbox=dict(facecolor="white", alpha=0.7, pad=2), fontsize=8.5)
    ax3.set_xlabel("Position $x$ (mm)")
    ax3.set_ylabel("Position $y$ (mm)")
    ax3.set_title("Section 3.6: 2D Albedo Texture Diffusion Softening")

    fig.tight_layout()
    out_path = output_dir / "spatial_bssrdf_bleeding.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_sample_skin_tones_grid(
    output_path: Path,
    colorfulness: float = 1.0,
    preset: ApproxPreset = "balanced",
) -> Path:
    """
    Render the README / website sample grid (`docs/skin_tones_grid.png`): 5 (bm, ch) rows x
    8 melanin columns of `skinTone(cm, bm, ch, colorfulness)` from the closed-form
    approximation (the exact function shipped in the standalone hueman-* libraries). Inputs
    are normalized in [0, 1] (remapped internally to physical melanin [0, 0.5] and hemoglobin
    [0.001, 0.1], matching the NIST-calibrated range of Cm ~ 1-38%, Ch ~ 1.4-12.5%).
    """
    cms = [0.02, 0.04, 0.08, 0.14, 0.24, 0.40, 0.64, 0.96]
    rows = [
        (1.0, 0.15, "Pure eumelanin, low hemoglobin"),
        (0.7, 0.30, "Cool/neutral melanin blend"),
        (0.3, 0.40, "Warm melanin blend"),
        (0.0, 0.50, "Pure pheomelanin, warm/reddish"),
        (0.5, 1.00, "High hemoglobin (flushed)"),
    ]
    bg = "#f8f9fb"
    fig = plt.figure(figsize=(20.0, 10.32), dpi=100, facecolor=bg)
    fig.text(0.44, 0.95, f"Sample Skin Tones \u2014 skinTone(cm, bm, ch, colorfulness = {colorfulness:g})",
             ha="center", va="center", fontsize=21, fontweight="bold", color="#1b1f24")
    fig.text(0.6, 0.895, "Epidermal Melanin (cm)  \u2192",
             ha="center", va="center", fontsize=16, fontweight="bold", color="#4a5263")

    x0, x_step, w = 0.228, 0.0943, 0.082
    y_top, y_step, h = 0.69, 0.1585, 0.135
    for c, cm in enumerate(cms):
        fig.text(x0 + c * x_step + w / 2, 0.857, f"{cm:.2f}", ha="center", va="center",
                 fontsize=15, family="monospace", fontweight="bold", color="#1b1f24")
    for r, (bm, ch, desc) in enumerate(rows):
        y = y_top - r * y_step
        fig.text(0.208, y + h * 0.66, f"bm = {bm:.1f},  ch = {ch:.2f}", ha="right", va="center",
                 fontsize=15, family="monospace", fontweight="bold", color="#1b1f24")
        fig.text(0.208, y + h * 0.37, desc, ha="right", va="center", fontsize=13, color="#4a5263")
        for c, cm in enumerate(cms):
            rgb = np.clip(approx_skin_srgb(cm, bm, ch, preset=preset, colorfulness=colorfulness), 0.0, 1.0)
            ax = fig.add_axes([x0 + c * x_step, y, w, h])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.add_patch(matplotlib.patches.FancyBboxPatch(
                (0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0,rounding_size=0.08",
                facecolor=rgb, edgecolor="#d0d4dc", linewidth=1.5,
            ))
            u8 = np.round(rgb * 255.0).astype(int)
            luma = 0.2126 * rgb[0] ** 2.2 + 0.7152 * rgb[1] ** 2.2 + 0.0722 * rgb[2] ** 2.2
            ax.text(0.5, 0.2, f"#{u8[0]:02X}{u8[1]:02X}{u8[2]:02X}", ha="center", va="center",
                    fontsize=13, family="monospace", fontweight="bold",
                    color="#1b1f24" if luma > 0.18 else "#f8f9fb")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=bg)
    plt.close(fig)
    return output_path


def run_all_comparisons(output_dir: Path) -> list[Path]:
    """Run the full suite of paper validation plots and 2D patch comparisons."""
    output_dir.mkdir(parents=True, exist_ok=True)

    return [
        plot_figure1_absorption(output_dir),
        plot_figure9_reflectance(output_dir),
        plot_figure3_melanin_sweep(output_dir),
        plot_figure4_hemoglobin_sweep(output_dir),
        plot_figure5_melanin_blend_sweep(output_dir),
        plot_figure6_oiliness_sweep(output_dir),
        plot_figure7_grid(output_dir),
        *plot_figure7_approx_comparison(output_dir),
        plot_figure8_skin_types(output_dir),
        plot_spatial_bssrdf_demo(output_dir),
    ]
