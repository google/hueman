#!/usr/bin/env python3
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
CLI entry point for generating human skin tones, validating against
Donner & Jensen (2006) "A Spectral BSSRDF for Shading Human Skin",
launching the interactive desktop viewer, and evaluating/exporting
closed-form polynomial approximations.

Examples:
    # Render a single 2D skin patch under a white furnace:
    python main.py render --cm 0.03 --bm 0.7 --ch 0.03 --colorfulness 1 --output output/patch.png

    # Run the full validation and paper comparison suite:
    python main.py compare --output-dir output

    # Launch the interactive desktop viewer:
    python main.py viewer

    # Benchmark closed-form approximations or emit shader/host code:
    python main.py approx
    python main.py approx --emit glsl --preset balanced

    # Generate standalone C++, GLSL, Kotlin, and JavaScript implementations:
    python main.py generate
"""

from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image

from skin_bssrdf import (
    ApproxPreset,
    SkinParameters,
    TargetLanguage,
    approx_skin_linear_rgb,
    approx_skin_srgb,
    compute_skin_patch_color,
    generate_shader_code,
    render_spatial_bssrdf_patch,
    render_uniform_patch,
    run_matplotlib_viewer,
    spectrum_to_xyz,
    write_standalone_implementations,
)
from skin_bssrdf.approx import (
    COEFFS_BALANCED_72,
    COEFFS_COMPACT_56,
    COEFFS_HIGH_108,
    ch_to_physical,
    cm_to_physical,
    compute_exact_linear_rgb_grid,
    fit_skin_approx_coefficients,
)
from skin_bssrdf.compare import (
    plot_figure7_approx_comparison,
    plot_figure7_approx_grid,
    plot_sample_skin_tones_grid,
    run_all_comparisons,
)
from skin_bssrdf.renderer import (
    compute_skin_patch_spectrum,
    linear_to_srgb,
    xyz_to_linear_srgb,
)


def cmd_render(args: argparse.Namespace) -> None:
    params = SkinParameters(
        Cm=args.cm,
        Bm=args.bm,
        Ch=args.ch,
        rho_s=args.rhos,
        optics_model=args.optics_model,
    )

    if args.spatial_mode != "none":
        res = render_spatial_bssrdf_patch(
            params=params,
            width=args.width,
            height=args.height,
            patch_size_mm=args.patch_size_mm,
            mode=args.spatial_mode,
            boundary_mode=args.boundary_mode,
            exposure=args.exposure,
            colorfulness=args.colorfulness,
        )
        img_float = res["scattered_srgb"]
    else:
        img_float = render_uniform_patch(
            params=params,
            width=args.width,
            height=args.height,
            furnace_specular=args.furnace_specular,
            boundary_mode=args.boundary_mode,
            exposure=args.exposure,
            colorfulness=args.colorfulness,
        )

    srgb_mean = compute_skin_patch_color(
        params=params,
        furnace_specular="full_furnace" if args.furnace_specular == "full_furnace" else "attenuate_only",
        boundary_mode=args.boundary_mode,
        exposure=args.exposure,
        colorfulness=args.colorfulness,
    )
    rgb_255 = np.round(srgb_mean * 255).astype(int)
    hex_code = f"#{rgb_255[0]:02x}{rgb_255[1]:02x}{rgb_255[2]:02x}"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(np.round(np.clip(img_float, 0.0, 1.0) * 255).astype(np.uint8))
    im.save(out_path)
    print(f"Saved 2D skin patch ({args.width}x{args.height}) to {out_path}")
    print(f"Parameters: Cm={args.cm}, Bm={args.bm}, Ch={args.ch}, rho_s={params.rho_s}, colorfulness={args.colorfulness}")
    print(f"Uniform White Furnace sRGB: ({rgb_255[0]}, {rgb_255[1]}, {rgb_255[2]}) | Hex: {hex_code}")


def cmd_compare(args: argparse.Namespace) -> None:
    if args.skin_tones_grid:
        for path, colorfulness in ((Path("docs/skin_tones_grid.png"), 1.0), (Path("docs/skin_tones_grid_physical.png"), 0.0)):
            plot_sample_skin_tones_grid(path, colorfulness=colorfulness)
            print(f"Saved {path} (colorfulness={colorfulness:g})")
        return
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.approx_only:
        if args.preset == "all":
            generated = plot_figure7_approx_comparison(output_dir=out_dir)
        else:
            generated = [plot_figure7_approx_grid(output_dir=out_dir, preset=args.preset)]
    else:
        generated = run_all_comparisons(output_dir=out_dir)
    print(f"Generated {len(generated)} comparison figures in {out_dir.resolve()}:")
    for p in generated:
        print(f"  - {p.name}")


def cmd_viewer(args: argparse.Namespace) -> None:
    screenshot = Path(args.screenshot) if args.screenshot else None
    run_matplotlib_viewer(
        initial_cm_pct=args.cm * 100.0,
        initial_bm=args.bm,
        initial_ch_pct=args.ch * 100.0,
        initial_rho_s=args.rhos,
        initial_furnace_specular=args.furnace_specular,
        initial_boundary_mode=args.boundary_mode,
        initial_exposure=args.exposure,
        initial_colorfulness=args.colorfulness,
        save_screenshot=screenshot,
    )


def _exact_skin_linear_rgb(cm: float, bm: float, ch: float) -> np.ndarray:
    """Compute exact linear sRGB `(R_lin, G_lin, B_lin)` via `compute_skin_patch_spectrum`."""
    params = SkinParameters(Cm=cm, Bm=bm, Ch=ch)
    spec = compute_skin_patch_spectrum(
        params,
        furnace_specular="attenuate_only",
        boundary_mode="matched",
        cos_theta_o=1.0,
    )
    xyz = spectrum_to_xyz(spec)
    return np.maximum(xyz_to_linear_srgb(xyz), 0.0)


def _run_approx_benchmark() -> None:
    """Benchmark runtime speed and accuracy of all 3 closed-form presets."""
    print("=== Closed-Form Skin Tone Approximation Benchmark ===")
    rng = np.random.default_rng(42)
    n_samples = 200
    cm_pts = rng.uniform(0.0, 1.0, size=n_samples)
    bm_pts = rng.uniform(0.0, 1.0, size=n_samples)
    ch_pts = rng.uniform(0.0, 1.0, size=n_samples)

    t0 = time.perf_counter()
    exact_lin = np.array(
        [
            _exact_skin_linear_rgb(float(cm_to_physical(c)), float(b), float(ch_to_physical(h)))
            for c, b, h in zip(cm_pts, bm_pts, ch_pts)
        ]
    )
    dt_exact = (time.perf_counter() - t0) / n_samples
    exact_srgb = linear_to_srgb(exact_lin, clip=True)
    print(f"Exact BSSRDF (`compute_skin_patch_spectrum` + colorimetry): {dt_exact * 1e6:8.1f} us / call")

    presets: tuple[ApproxPreset, ...] = ("compact", "balanced", "high")
    for preset in presets:
        n_scalar = 5000
        t_s = time.perf_counter()
        for i in range(n_scalar):
            idx = i % n_samples
            _ = approx_skin_linear_rgb(float(cm_pts[idx]), float(bm_pts[idx]), float(ch_pts[idx]), preset=preset, colorfulness=0.0)
        dt_scalar = (time.perf_counter() - t_s) / n_scalar

        cm_vec = np.resize(cm_pts, 100_000)
        bm_vec = np.resize(bm_pts, 100_000)
        ch_vec = np.resize(ch_pts, 100_000)
        t_v = time.perf_counter()
        _ = approx_skin_linear_rgb(cm_vec, bm_vec, ch_vec, preset=preset, colorfulness=0.0)
        dt_vec = (time.perf_counter() - t_v) / 100_000

        pred_lin = approx_skin_linear_rgb(cm_pts, bm_pts, ch_pts, preset=preset, colorfulness=0.0)
        pred_srgb = linear_to_srgb(pred_lin, clip=True)
        err_srgb_255 = np.abs(pred_srgb - exact_srgb) * 255.0
        err_lin = np.abs(pred_lin - exact_lin)

        print(
            f"\nPreset {preset!r:10s}:"
            f"\n  Scalar speed    : {dt_scalar * 1e6:6.2f} us / call ({dt_exact / dt_scalar:6.0f}x speedup)"
            f"\n  Vectorized speed: {dt_vec * 1e9:6.1f} ns / call ({dt_exact / dt_vec:6.0f}x speedup)"
            f"\n  Random 200-pt sRGB error (/255): max={err_srgb_255.max():.3f}, p99={np.percentile(err_srgb_255, 99):.3f}, mean={err_srgb_255.mean():.3f}"
            f"\n  Random 200-pt Linear RGB error : max={err_lin.max():.5f}, mean={err_lin.mean():.5f}"
        )


def _run_approx_fit() -> None:
    """Recompute polynomial coefficient tables from scratch and verify against approx.py."""
    print("Fitting polynomial coefficients on 56 x 22 x 18 Chebyshev grid with 22 IRLS iterations...")
    t0 = time.perf_counter()
    fitted = fit_skin_approx_coefficients()
    dt = time.perf_counter() - t0
    print(f"Completed fitting in {dt:.2f}s.\n")

    existing: dict[ApproxPreset, np.ndarray] = {
        "compact": COEFFS_COMPACT_56,
        "balanced": COEFFS_BALANCED_72,
        "high": COEFFS_HIGH_108,
    }
    var_names: dict[ApproxPreset, str] = {
        "compact": "COEFFS_COMPACT_56",
        "balanced": "COEFFS_BALANCED_72",
        "high": "COEFFS_HIGH_108",
    }
    presets: tuple[ApproxPreset, ...] = ("compact", "balanced", "high")
    for name in presets:
        arr = fitted[name]
        diff = float(np.max(np.abs(arr - existing[name])))
        print(f"# {var_names[name]} (max diff vs approx.py table: {diff:.2e})")
        print(f"{var_names[name]}: np.ndarray = np.array([")
        for c_idx, ch_name in enumerate(("R", "G", "B")):
            print(f"    # Channel {ch_name} ({arr.shape[1]} x {arr.shape[2]})")
            print("    [")
            for row in arr[c_idx]:
                vals = ", ".join(f"{v:+.8f}" for v in row)
                print(f"        [{vals}],")
            print("    ],")
        print("], dtype=np.float64)\n")


def _run_approx_full_validation() -> None:
    """Validate all 3 presets across the full 256 x 256 x 256 (16,777,216-point) grid."""
    print("Computing exact float64 ground truth on full 256 x 256 x 256 grid...")
    t0 = time.perf_counter()
    cm_256 = np.linspace(0.0, 1.0, 256)
    bm_256 = np.linspace(0.0, 1.0, 256)
    ch_256 = np.linspace(0.0, 1.0, 256)
    lin_256 = compute_exact_linear_rgb_grid(cm_to_physical(cm_256), bm_256, ch_to_physical(ch_256))
    srgb_256 = linear_to_srgb(lin_256, clip=True)
    print(f"Ground truth computed in {time.perf_counter() - t0:.2f}s.")

    cm_g, bm_g, ch_g = np.meshgrid(cm_256, bm_256, ch_256, indexing="ij")
    presets: tuple[ApproxPreset, ...] = ("compact", "balanced", "high")
    for preset in presets:
        t_e = time.perf_counter()
        pred_srgb = approx_skin_srgb(cm_g, bm_g, ch_g, preset=preset, colorfulness=0.0)
        dt_e = time.perf_counter() - t_e
        err = np.abs(pred_srgb - srgb_256) * 255.0
        print(
            f"Preset {preset!r:10s} (eval={dt_e:.2f}s): "
            f"max={err.max():.3f}/255, p99.99={np.percentile(err, 99.99):.3f}, "
            f"p99.9={np.percentile(err, 99.9):.3f}, p99={np.percentile(err, 99):.3f}, "
            f"mean={err.mean():.4f}"
        )


def cmd_approx(args: argparse.Namespace) -> None:
    if args.fit:
        _run_approx_fit()
        return

    if args.validate_full:
        _run_approx_full_validation()
        return

    preset: ApproxPreset = args.preset
    if args.emit is not None:
        print(generate_shader_code(preset=preset, language=args.emit, fast=args.fast))
        return

    if args.cm is not None or args.bm is not None or args.ch is not None:
        cm = 0.06 if args.cm is None else args.cm
        bm = 0.70 if args.bm is None else args.bm
        ch = 0.30 if args.ch is None else args.ch
        cm_phys = float(cm_to_physical(cm))
        ch_phys = float(ch_to_physical(ch))
        lin_exact = _exact_skin_linear_rgb(cm_phys, bm, ch_phys)
        srgb_exact = compute_skin_patch_color(SkinParameters(Cm=cm_phys, Bm=bm, Ch=ch_phys))
        lin_approx = approx_skin_linear_rgb(cm, bm, ch, preset=preset, colorfulness=0.0)
        srgb_approx = approx_skin_srgb(cm, bm, ch, preset=preset, colorfulness=0.0)
        err_255 = np.abs(srgb_approx - srgb_exact) * 255.0
        print(f"Parameters : cm={cm} (phys={cm_phys:.4f}), bm={bm}, ch={ch} (phys={ch_phys:.4f}) (preset={preset!r})")
        print(f"Exact  Lin : ({lin_exact[0]:.6f}, {lin_exact[1]:.6f}, {lin_exact[2]:.6f})")
        print(f"Approx Lin : ({lin_approx[0]:.6f}, {lin_approx[1]:.6f}, {lin_approx[2]:.6f})")
        print(f"Exact  sRGB: ({srgb_exact[0]*255:.2f}, {srgb_exact[1]*255:.2f}, {srgb_exact[2]*255:.2f})")
        print(f"Approx sRGB: ({srgb_approx[0]*255:.2f}, {srgb_approx[1]*255:.2f}, {srgb_approx[2]*255:.2f})")
        print(f"sRGB Error : ({err_255[0]:.3f}, {err_255[1]:.3f}, {err_255[2]:.3f}) / 255 (max = {err_255.max():.3f} / 255)")
        return

    _run_approx_benchmark()


def cmd_generate(args: argparse.Namespace) -> None:
    preset: ApproxPreset = args.preset
    languages: tuple[TargetLanguage, ...] = (
        ("cpp", "glsl", "kotlin", "js") if args.language == "all" else (args.language,)
    )
    written = write_standalone_implementations(
        root_dir=Path(args.output_dir),
        preset=preset,
        languages=languages,
        fast=args.fast,
    )
    variant = "fast FMA" if args.fast else "standard Horner"
    print(f"Generated {len(written)} standalone implementation(s) (preset={preset!r}, {variant}):")
    for p in written:
        print(f"  - {p}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate human skin tones using the two-layer spectral BSSRDF of Donner & Jensen (2006)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="Render a single 2D skin patch under a white furnace.")
    p_render.add_argument("--cm", type=float, default=0.03, help="Melanin volume fraction in epidermis (0.0 - 0.5).")
    p_render.add_argument("--bm", type=float, default=0.7, help="Melanin type blend: 1=eumelanin, 0=pheomelanin (0.0 - 1.0).")
    p_render.add_argument("--ch", type=float, default=0.03, help="Hemoglobin volume fraction in dermis (0.001 - 0.2).")
    p_render.add_argument("--rhos", "--rho-s", dest="rhos", type=float, default=None, help="Surface specular scale (default: optics model value).")
    p_render.add_argument(
        "--furnace-specular",
        choices=["attenuate_only", "full_furnace", "curved_patch"],
        default="attenuate_only",
        help="How surface specular reflection is handled in the white furnace.",
    )
    p_render.add_argument(
        "--boundary-mode",
        choices=["matched", "symmetric_matched"],
        default="matched",
        help="Internal boundary condition mode for the two-layer multipole convolution.",
    )
    p_render.add_argument(
        "--optics-model",
        choices=["calibrated", "paper"],
        default="calibrated",
        help="'calibrated' = constants fitted to NIST measured skin (default); 'paper' = Donner & Jensen constants.",
    )
    p_render.add_argument(
        "--colorfulness",
        type=float,
        default=0.0,
        help="2D display look in [0, 1] (0 = physically accurate, 1 = full look for flat 2D UI swatches).",
    )
    p_render.add_argument(
        "--spatial-mode",
        choices=["none", "illumination_edge", "checkerboard_albedo", "monte_carlo_aperture"],
        default="none",
        help="Optional 2D spatial BSSRDF evaluation mode.",
    )
    p_render.add_argument("--patch-size-mm", type=float, default=16.0, help="Physical width/height of 2D patch in mm.")
    p_render.add_argument("--exposure", type=float, default=1.0, help="Linear exposure multiplier.")
    p_render.add_argument("--width", type=int, default=256, help="Output image width in pixels.")
    p_render.add_argument("--height", type=int, default=256, help="Output image height in pixels.")
    p_render.add_argument("--output", "-o", type=str, default="output/patch.png", help="Output PNG file path.")
    p_render.set_defaults(func=cmd_render)

    p_comp = sub.add_parser("compare", help="Generate validation and comparison figures against the paper.")
    p_comp.add_argument("--output-dir", "-o", type=str, default="output", help="Directory for comparison figures.")
    p_comp.add_argument(
        "--approx-only",
        action="store_true",
        help="Only generate the Figure 7 parameter grid comparisons for the closed-form approximations.",
    )
    p_comp.add_argument(
        "--preset",
        choices=["all", "compact", "balanced", "high"],
        default="all",
        help="Approximation preset to render (requires --approx-only; default: all).",
    )
    p_comp.add_argument(
        "--skin-tones-grid",
        action="store_true",
        help="Only regenerate docs/skin_tones_grid.png (colorfulness 1) and docs/skin_tones_grid_physical.png (0).",
    )
    p_comp.set_defaults(func=cmd_compare)

    p_view = sub.add_parser("viewer", help="Launch the interactive skin BSSRDF desktop viewer.")
    p_view.add_argument("--cm", type=float, default=0.03, help="Initial melanin volume fraction (0.0 - 0.5).")
    p_view.add_argument("--bm", type=float, default=0.7, help="Initial melanin type blend (0.0 - 1.0).")
    p_view.add_argument("--ch", type=float, default=0.03, help="Initial hemoglobin volume fraction (0.001 - 0.2).")
    p_view.add_argument("--rhos", "--rho-s", dest="rhos", type=float, default=1.0, help="Initial surface specular scale (0.0 - 2.0).")
    p_view.add_argument(
        "--furnace-specular",
        choices=["curved_patch", "attenuate_only", "full_furnace"],
        default="curved_patch",
        help="Initial furnace specular mode.",
    )
    p_view.add_argument(
        "--boundary-mode",
        choices=["matched", "symmetric_matched"],
        default="matched",
        help="Initial multipole boundary mode.",
    )
    p_view.add_argument("--exposure", type=float, default=1.0, help="Initial exposure multiplier.")
    p_view.add_argument(
        "--colorfulness",
        type=float,
        default=0.0,
        help="Initial 2D display look in [0, 1] (0 = physically accurate, 1 = full look).",
    )
    p_view.add_argument("--screenshot", type=str, default=None, help="Render viewer UI to a PNG file and exit.")
    p_view.set_defaults(func=cmd_viewer)

    p_approx = sub.add_parser(
        "approx",
        help="Benchmark, evaluate, fit, or emit shader/host code for closed-form approximations.",
    )
    p_approx.add_argument("--cm", type=float, default=None, help="Normalized epidermal melanin in [0.0, 1.0] (remapped to [0.0, 0.5]).")
    p_approx.add_argument("--bm", type=float, default=None, help="Melanin blend in [0.0, 1.0].")
    p_approx.add_argument("--ch", type=float, default=None, help="Normalized dermal hemoglobin in [0.0, 1.0] (remapped to [0.001, 0.1]).")
    p_approx.add_argument("--preset", type=str, default="balanced", choices=["compact", "balanced", "high"])
    p_approx.add_argument(
        "--emit",
        type=str,
        default=None,
        choices=["cpp", "glsl", "kotlin", "js"],
        help="Print standalone shader/host implementation in target language.",
    )
    p_approx.add_argument(
        "--fast",
        action="store_true",
        help="Emit FMA + shared-u-power optimized variant when using --emit.",
    )
    p_approx.add_argument(
        "--fit",
        action="store_true",
        help="Re-run Chebyshev + IRLS fitting from scratch and print coefficient tables.",
    )
    p_approx.add_argument(
        "--validate-full",
        action="store_true",
        help="Validate across all 256^3 (16.78M) grid points.",
    )
    p_approx.set_defaults(func=cmd_approx)

    p_gen = sub.add_parser(
        "generate",
        help="Generate standalone C++, GLSL, Kotlin, and JavaScript implementations in hueman-<lang>/.",
    )
    p_gen.add_argument(
        "--preset",
        type=str,
        default="balanced",
        choices=["compact", "balanced", "high"],
        help="Approximation accuracy/size preset (default: balanced).",
    )
    p_gen.add_argument(
        "--language",
        "-l",
        type=str,
        default="all",
        choices=["all", "cpp", "glsl", "kotlin", "js"],
        help="Target language to generate, or 'all' for all four (default: all).",
    )
    p_gen.add_argument(
        "--fast",
        action="store_true",
        help="Emit FMA + shared-u-power optimized polynomial contraction.",
    )
    p_gen.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=".",
        help="Root directory under which hueman-<language>/ folders are created (default: .).",
    )
    p_gen.set_defaults(func=cmd_generate)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "spatial_mode", "none") != "none" and args.furnace_specular != "attenuate_only":
        parser.error("--spatial-mode renders a flat patch without specular; it only supports --furnace-specular attenuate_only")
    if args.command == "compare" and args.preset != "all" and not args.approx_only:
        parser.error("--preset requires --approx-only")
    args.func(args)


if __name__ == "__main__":
    main()
