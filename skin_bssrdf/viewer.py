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
Interactive viewer application for the two-layer spectral BSSRDF human skin model
(Donner & Jensen 2006, "A Spectral BSSRDF for Shading Human Skin").

A native desktop interactive GUI (`run_matplotlib_viewer`) built with `matplotlib.widgets`
(Sliders for Cm, Bm, Ch, rho_s, exposure and colorfulness; RadioButtons for
`furnace_specular` and `boundary_mode`; preset buttons for Light, Medium, Tan, Flushed and
Dark skin fitted to NIST measured subjects; live 2D patch rendering, side-by-side mode
swatches, colorimetry readout, and real-time spectral reflectance plot R_d(lambda)).
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Any

import numpy as np

from .brdf import (
    directional_hemispherical_reflectance,
    hemispherical_diffuse_reflectance,
)
from .multipole import (
    BoundaryMode,
    two_layer_total_diffuse_reflectance,
)
from .optics import SkinParameters
from .renderer import (
    FurnaceSpecularMode,
    compute_skin_patch_color,
    compute_skin_patch_spectrum,
    render_uniform_patch,
    spectrum_to_xyz,
)
from .spectral_data import WAVELENGTHS_NM

# Presets from per-subject fits of the NIST skin reflectance data set (calibrated constants;
# `calibration.fit_subjects()`, subject numbers are 1-based).
PRESETS: dict[str, dict[str, float]] = {
    "Light (NIST 42)": {"cm_pct": 1.2, "bm": 0.58, "ch_pct": 1.9, "rho_s": 1.0, "exposure": 1.0},
    "Medium (NIST 68)": {"cm_pct": 2.2, "bm": 1.00, "ch_pct": 3.9, "rho_s": 1.0, "exposure": 1.0},
    "Tan (NIST 31)": {"cm_pct": 6.0, "bm": 0.25, "ch_pct": 2.8, "rho_s": 1.0, "exposure": 1.0},
    "Flushed (NIST 3)": {"cm_pct": 4.2, "bm": 0.28, "ch_pct": 11.6, "rho_s": 1.0, "exposure": 1.0},
    "Dark (NIST 44)": {"cm_pct": 37.6, "bm": 0.00, "ch_pct": 9.1, "rho_s": 1.0, "exposure": 1.0},
}


def evaluate_viewer_state(
    cm_pct: float = 3.0,
    bm: float = 0.7,
    ch_pct: float = 3.0,
    rho_s: float = 1.0,
    furnace_specular: FurnaceSpecularMode = "curved_patch",
    boundary_mode: BoundaryMode = "matched",
    exposure: float = 1.0,
    patch_size: int = 180,
    colorfulness: float = 0.0,
) -> dict[str, Any]:
    """
    Compute all visual and numerical outputs for a given set of interactive viewer controls.
    """
    cm = float(np.clip(cm_pct / 100.0, 0.0, 0.5))
    bm_val = float(np.clip(bm, 0.0, 1.0))
    ch = float(np.clip(ch_pct / 100.0, 0.001, 0.2))
    rhos_val = float(np.clip(rho_s, 0.0, 2.0))
    col_val = float(np.clip(colorfulness, 0.0, 1.0))
    exp_val = float(np.clip(exposure, 0.5, 2.0))

    params = SkinParameters(Cm=cm, Bm=bm_val, Ch=ch, rho_s=rhos_val)

    # 1. Main 2D patch image (H, W, 3) in [0, 1]
    patch_img = render_uniform_patch(
        params=params,
        width=patch_size,
        height=patch_size,
        furnace_specular=furnace_specular,
        boundary_mode=boundary_mode,
        exposure=exp_val,
        colorfulness=col_val,
    )

    # 2. All three furnace specular mode colors / mini-patches for side-by-side comparison
    rgb_attenuate = compute_skin_patch_color(
        params=params,
        furnace_specular="attenuate_only",
        boundary_mode=boundary_mode,
        exposure=exp_val,
        colorfulness=col_val,
    )
    rgb_full_furnace = compute_skin_patch_color(
        params=params,
        furnace_specular="full_furnace",
        boundary_mode=boundary_mode,
        exposure=exp_val,
        colorfulness=col_val,
    )
    rgb_patch_mean = np.mean(patch_img, axis=(0, 1))
    if furnace_specular == "curved_patch":
        rgb_curved = rgb_patch_mean
    else:
        rgb_curved = np.mean(
            render_uniform_patch(
                params, width=32, height=32, furnace_specular="curved_patch",
                boundary_mode=boundary_mode, exposure=exp_val, colorfulness=col_val,
            ),
            axis=(0, 1),
        )

    # 3. Spectral reflectance R_d(lambda) and effective white-furnace spectrum
    R_d = two_layer_total_diffuse_reflectance(params=params, boundary_mode=boundary_mode)
    eff_spec = compute_skin_patch_spectrum(
        params=params,
        furnace_specular="full_furnace" if furnace_specular == "full_furnace" else "attenuate_only",
        boundary_mode=boundary_mode,
    )
    xyz = spectrum_to_xyz(eff_spec) * exp_val

    rho_dr = directional_hemispherical_reflectance(cos_theta=1.0, rho_s=rhos_val, sigma=params.roughness, eta=params.eta)
    rho_d = hemispherical_diffuse_reflectance(rho_s=rhos_val, sigma=params.roughness, eta=params.eta)
    subsurface_trans = (1.0 - rho_dr) * (1.0 - rho_d)

    def to_255_and_hex(rgb_float: np.ndarray) -> tuple[list[int], str]:
        c255 = [int(x) for x in np.round(np.clip(rgb_float, 0.0, 1.0) * 255.0)]
        return c255, f"#{c255[0]:02x}{c255[1]:02x}{c255[2]:02x}"

    main_255, main_hex = to_255_and_hex(rgb_patch_mean)
    att_255, att_hex = to_255_and_hex(rgb_attenuate)
    ff_255, ff_hex = to_255_and_hex(rgb_full_furnace)

    return {
        "params": params,
        "furnace_specular": furnace_specular,
        "boundary_mode": boundary_mode,
        "exposure": exp_val,
        "colorfulness": col_val,
        "patch_img": patch_img,
        "rgb_patch_mean": rgb_patch_mean,
        "rgb_attenuate": rgb_attenuate,
        "rgb_full_furnace": rgb_full_furnace,
        "rgb_curved": rgb_curved,
        "main_255": main_255,
        "main_hex": main_hex,
        "att_255": att_255,
        "att_hex": att_hex,
        "ff_255": ff_255,
        "ff_hex": ff_hex,
        "xyz": xyz,
        "R_d": R_d,
        "eff_spec": eff_spec,
        "rho_dr": rho_dr,
        "rho_d": rho_d,
        "subsurface_trans": subsurface_trans,
    }


def run_matplotlib_viewer(
    initial_cm_pct: float = 3.0,
    initial_bm: float = 0.7,
    initial_ch_pct: float = 3.0,
    initial_rho_s: float = 1.0,
    initial_furnace_specular: FurnaceSpecularMode = "curved_patch",
    initial_boundary_mode: BoundaryMode = "matched",
    initial_exposure: float = 1.0,
    initial_colorfulness: float = 0.0,
    save_screenshot: Path | None = None,
) -> None:
    """
    Launch the interactive Matplotlib desktop application.
    If `save_screenshot` is provided, renders the initial state to that PNG path and exits
    (useful for automated testing or headless preview generation).
    """
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-skin-bssrdf")
    import matplotlib

    if save_screenshot is not None:
        matplotlib.use("Agg", force=True)
    else:
        # Use native macOS Cocoa backend when available
        try:
            matplotlib.use("MacOSX", force=True)
        except Exception:
            pass

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, RadioButtons, Slider

    state = {
        "cm_pct": initial_cm_pct,
        "bm": initial_bm,
        "ch_pct": initial_ch_pct,
        "rho_s": initial_rho_s,
        "furnace_specular": initial_furnace_specular,
        "boundary_mode": initial_boundary_mode,
        "exposure": initial_exposure,
        "colorfulness": initial_colorfulness,
        "updating": False,
    }

    fig = plt.figure(
        "Spectral Skin BSSRDF Interactive Viewer (Donner & Jensen 2006)",
        figsize=(13.5, 8.2),
        dpi=110,
        facecolor="#f7f7f9",
    )

    # Top row axes:
    # 1. Main 2D Skin Patch [left, bottom, width, height]
    ax_patch = fig.add_axes([0.04, 0.43, 0.30, 0.48])
    # 2. Mode comparison & telemetry card
    ax_info = fig.add_axes([0.36, 0.43, 0.23, 0.48])
    # 3. Spectral reflectance plot R_d(lambda)
    ax_spec = fig.add_axes([0.64, 0.46, 0.33, 0.45])

    # Setup Main Patch Axis
    # Artists are created empty and filled by refresh_view() below.
    blank = np.zeros(len(WAVELENGTHS_NM))
    im_patch = ax_patch.imshow(np.zeros((2, 2, 3)), interpolation="bilinear")
    ax_patch.set_xticks([])
    ax_patch.set_yticks([])
    title_patch = ax_patch.set_title("", fontsize=11, fontweight="bold", pad=10)
    xlabel_patch = ax_patch.set_xlabel("", fontsize=10, fontweight="bold", labelpad=8)

    # Setup Telemetry + 3-Mode Comparison Strip Axis
    ax_info.set_xlim(0.0, 1.0)
    ax_info.set_ylim(0.0, 1.0)
    ax_info.axis("off")
    ax_info.set_title("Colorimetry & Mode Comparison", fontsize=11, fontweight="bold", pad=10)

    # Three mini swatch rectangles inside ax_info for (attenuate_only, full_furnace, curved_patch)
    from matplotlib.patches import Rectangle
    swatch_att = Rectangle((0.04, 0.72), 0.28, 0.20, ec="#333333", lw=1.2)
    swatch_ff = Rectangle((0.36, 0.72), 0.28, 0.20, ec="#333333", lw=1.2)
    swatch_curv = Rectangle((0.68, 0.72), 0.28, 0.20, ec="#333333", lw=1.2)
    ax_info.add_patch(swatch_att)
    ax_info.add_patch(swatch_ff)
    ax_info.add_patch(swatch_curv)

    ax_info.text(0.18, 0.94, "attenuate_only", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_info.text(0.50, 0.94, "full_furnace", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_info.text(0.82, 0.94, "curved_patch", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    txt_att = ax_info.text(0.18, 0.69, "", ha="center", va="top", fontsize=7.5, family="monospace")
    txt_ff = ax_info.text(0.50, 0.69, "", ha="center", va="top", fontsize=7.5, family="monospace")
    txt_curv = ax_info.text(0.82, 0.69, "", ha="center", va="top", fontsize=7.5, family="monospace")

    telemetry_text = ax_info.text(
        0.04,
        0.60,
        "",
        ha="left",
        va="top",
        fontsize=8.8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#d0d4dc", alpha=0.95),
    )

    # Setup Spectral Reflectance Plot Axis
    line_rd, = ax_spec.plot(
        WAVELENGTHS_NM,
        blank,
        color="#d90429",
        lw=2.2,
        label="Diffuse Reflectance $R_d(\\lambda)$ (Eq. 9)",
    )
    line_eff, = ax_spec.plot(
        WAVELENGTHS_NM,
        blank,
        color="#2b2d42",
        ls="--",
        lw=1.7,
        label="Surface-Modulated Spectrum",
    )
    ax_spec.axvline(542.0, color="#ef233c", ls=":", lw=1.0, alpha=0.55, label="Oxy-Hb Peaks (542, 576 nm)")
    ax_spec.axvline(576.0, color="#ef233c", ls=":", lw=1.0, alpha=0.55)
    ax_spec.set_xlim(400.0, 700.0)
    ax_spec.set_ylim(0.0, 0.78)
    ax_spec.set_xlabel("Wavelength $\\lambda$ (nm)", fontsize=9.5)
    ax_spec.set_ylabel("Spectral Reflectance", fontsize=9.5)
    ax_spec.set_title("Two-Layer Multipole Reflectance Spectrum", fontsize=11, fontweight="bold", pad=10)
    ax_spec.grid(True, ls=":", alpha=0.45)
    ax_spec.legend(loc="upper left", fontsize=8.0)

    # --- Interactive Sliders (Bottom Left/Center) ---
    slider_color = "#dce1eb"
    ax_cm = fig.add_axes([0.13, 0.29, 0.43, 0.032], facecolor=slider_color)
    ax_bm = fig.add_axes([0.13, 0.23, 0.43, 0.032], facecolor=slider_color)
    ax_ch = fig.add_axes([0.13, 0.17, 0.43, 0.032], facecolor=slider_color)
    ax_rhos = fig.add_axes([0.13, 0.11, 0.43, 0.032], facecolor=slider_color)
    ax_exp = fig.add_axes([0.13, 0.05, 0.43, 0.032], facecolor=slider_color)
    ax_col = fig.add_axes([0.13, 0.35, 0.43, 0.032], facecolor=slider_color)

    s_cm = Slider(ax_cm, "$C_m$ Melanin (%)", 0.0, 50.0, valinit=state["cm_pct"], valfmt="%.2f%%", color="#8d5524")
    s_bm = Slider(ax_bm, "$\\beta_m$ Blend (Pm$\\to$Em)", 0.0, 1.0, valinit=state["bm"], valfmt="%.2f", color="#582f0e")
    s_ch = Slider(ax_ch, "$C_h$ Hemoglobin (%)", 0.1, 20.0, valinit=state["ch_pct"], valfmt="%.2f%%", color="#c1121f")
    s_rhos = Slider(ax_rhos, "$\\rho_s$ Surface Specular", 0.0, 2.0, valinit=state["rho_s"], valfmt="%.2f", color="#457b9d")
    s_exp = Slider(ax_exp, "Exposure Scale", 0.50, 2.00, valinit=state["exposure"], valfmt="%.2f", color="#6c757d")
    s_col = Slider(ax_col, "Colorfulness (2D look)", 0.0, 1.0, valinit=state["colorfulness"], valfmt="%.2f", color="#e07a5f")

    # --- RadioButtons for Furnace Specular Mode & Boundary Mode (Bottom Right) ---
    ax_radio_spec = fig.add_axes([0.62, 0.14, 0.16, 0.19], facecolor="#ffffff")
    ax_radio_spec.set_title("Furnace Specular Mode", fontsize=9.0, fontweight="bold")
    spec_modes: list[FurnaceSpecularMode] = ["curved_patch", "attenuate_only", "full_furnace"]
    radio_spec = RadioButtons(
        ax_radio_spec,
        labels=spec_modes,
        active=spec_modes.index(state["furnace_specular"]),
    )

    ax_radio_bnd = fig.add_axes([0.80, 0.14, 0.17, 0.19], facecolor="#ffffff")
    ax_radio_bnd.set_title("Multipole Boundary Mode", fontsize=9.0, fontweight="bold")
    bnd_modes: list[BoundaryMode] = ["matched", "symmetric_matched"]
    radio_bnd = RadioButtons(
        ax_radio_bnd,
        labels=bnd_modes,
        active=bnd_modes.index(state["boundary_mode"]),
    )

    # --- Preset Buttons Row ---
    preset_names = list(PRESETS.keys())
    preset_buttons: list[Button] = []
    for idx, name in enumerate(preset_names):
        bx = 0.62 + idx * 0.072
        ax_btn = fig.add_axes([bx, 0.05, 0.068, 0.055])
        btn = Button(ax_btn, name.replace(" (", "\n("), color="#e9ecef", hovercolor="#ced4da")
        btn.label.set_fontsize(7.2)

        def make_preset_cb(preset_key: str):
            def _cb(_event: Any) -> None:
                p_vals = PRESETS[preset_key]
                state["updating"] = True
                try:
                    s_cm.set_val(p_vals["cm_pct"])
                    s_bm.set_val(p_vals["bm"])
                    s_ch.set_val(p_vals["ch_pct"])
                    s_rhos.set_val(p_vals["rho_s"])
                    s_exp.set_val(p_vals["exposure"])
                finally:
                    state["updating"] = False
                refresh_view()
            return _cb

        btn.on_clicked(make_preset_cb(name))
        preset_buttons.append(btn)

    def refresh_view() -> None:
        if state["updating"]:
            return
        res = evaluate_viewer_state(
            cm_pct=float(s_cm.val),
            bm=float(s_bm.val),
            ch_pct=float(s_ch.val),
            rho_s=float(s_rhos.val),
            furnace_specular=state["furnace_specular"],
            boundary_mode=state["boundary_mode"],
            exposure=float(s_exp.val),
            colorfulness=float(s_col.val),
        )

        im_patch.set_data(res["patch_img"])
        title_patch.set_text(
            f"2D Skin Patch ({res['furnace_specular']})\n"
            f"$C_m={s_cm.val:.2f}\\%, \\beta_m={s_bm.val:.2f}, C_h={s_ch.val:.2f}\\%, \\rho_s={s_rhos.val:.2f}$"
        )
        m255 = res["main_255"]
        xlabel_patch.set_text(f"Mean sRGB: ({m255[0]}, {m255[1]}, {m255[2]})  |  Hex: {res['main_hex']}")

        # Update 3 mini swatches
        swatch_att.set_facecolor(np.clip(res["rgb_attenuate"], 0.0, 1.0))
        swatch_ff.set_facecolor(np.clip(res["rgb_full_furnace"], 0.0, 1.0))
        curv_mean = res["rgb_curved"]
        curv_255 = [int(x) for x in np.round(curv_mean * 255.0)]
        swatch_curv.set_facecolor(np.clip(curv_mean, 0.0, 1.0))

        a255 = res["att_255"]
        f255 = res["ff_255"]
        txt_att.set_text(f"({a255[0]},{a255[1]},{a255[2]})\n{res['att_hex']}")
        txt_ff.set_text(f"({f255[0]},{f255[1]},{f255[2]})\n{res['ff_hex']}")
        txt_curv.set_text(f"({curv_255[0]},{curv_255[1]},{curv_255[2]})\n#{curv_255[0]:02x}{curv_255[1]:02x}{curv_255[2]:02x}")

        xyz = res["xyz"]
        rd = res["R_d"]
        info_lines = [
            f"Boundary Mode   : {res['boundary_mode']}",
            f"Specular Mode   : {res['furnace_specular']}",
            f"Uniform sRGB    : ({a255[0]:3d}, {a255[1]:3d}, {a255[2]:3d}) [{res['att_hex']}]",
            f"Full Furnace    : ({f255[0]:3d}, {f255[1]:3d}, {f255[2]:3d}) [{res['ff_hex']}]",
            f"CIE XYZ (scaled): ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f})",
            f"Surface rho_dr  : {res['rho_dr']:.4f}  (rho_d = {res['rho_d']:.4f})",
            f"Subsurf. Transm.: {res['subsurface_trans']:.4f}",
            f"R_d(450/550/650): {rd[25]:.3f} / {rd[75]:.3f} / {rd[125]:.3f}",
        ]
        telemetry_text.set_text("\n".join(info_lines))

        line_rd.set_ydata(res["R_d"])
        line_eff.set_ydata(res["eff_spec"])
        fig.canvas.draw_idle()

    def on_slider_change(_val: Any) -> None:
        refresh_view()

    def on_spec_mode_change(label: str | None) -> None:
        if label is not None:
            state["furnace_specular"] = label  # type: ignore[assignment]
            refresh_view()

    def on_bnd_mode_change(label: str | None) -> None:
        if label is not None:
            state["boundary_mode"] = label  # type: ignore[assignment]
            refresh_view()

    s_cm.on_changed(on_slider_change)
    s_bm.on_changed(on_slider_change)
    s_ch.on_changed(on_slider_change)
    s_rhos.on_changed(on_slider_change)
    s_exp.on_changed(on_slider_change)
    s_col.on_changed(on_slider_change)
    radio_spec.on_clicked(on_spec_mode_change)
    radio_bnd.on_clicked(on_bnd_mode_change)

    refresh_view()

    if save_screenshot is not None:
        save_screenshot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_screenshot, dpi=140)
        plt.close(fig)
        return

    plt.show()



