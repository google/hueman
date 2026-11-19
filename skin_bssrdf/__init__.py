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
A Spectral BSSRDF for Shading Human Skin (Donner & Jensen, EGSR 2006).

Two-layer spectral subsurface scattering and Torrance-Sparrow surface reflection
model for generating and validating human skin tones.
"""

from .optics import (
    CALIBRATED_OPTICS,
    PAPER_OPTICS,
    OpticsConstants,
    SkinParameters,
    compute_layer_optics,
    max_epidermis_source_depth,
)
from .brdf import (
    torrance_sparrow_brdf,
    directional_hemispherical_reflectance,
    hemispherical_diffuse_reflectance,
)
from .multipole import (
    multipole_profile_hankel,
    two_layer_reflectance_hankel,
    two_layer_total_diffuse_reflectance,
    two_layer_spatial_profile,
)
from .renderer import (
    apply_colorfulness,
    compute_skin_patch_spectrum,
    linear_to_srgb,
    xyz_to_linear_srgb,
    spectrum_to_xyz,
    xyz_to_srgb,
    spectrum_to_srgb,
    compute_skin_patch_color,
    render_uniform_patch,
    render_spatial_bssrdf_patch,
)
from .viewer import (
    evaluate_viewer_state,
    run_matplotlib_viewer,
)
from .approx import (
    ApproxPreset,
    TargetLanguage,
    approx_skin_linear_rgb,
    approx_skin_srgb,
    warp_skin_coordinates,
    generate_shader_code,
    write_standalone_implementations,
)

__all__ = [
    "CALIBRATED_OPTICS",
    "PAPER_OPTICS",
    "OpticsConstants",
    "apply_colorfulness",
    "SkinParameters",
    "compute_layer_optics",
    "max_epidermis_source_depth",
    "torrance_sparrow_brdf",
    "directional_hemispherical_reflectance",
    "hemispherical_diffuse_reflectance",
    "multipole_profile_hankel",
    "two_layer_reflectance_hankel",
    "two_layer_total_diffuse_reflectance",
    "two_layer_spatial_profile",
    "compute_skin_patch_spectrum",
    "linear_to_srgb",
    "xyz_to_linear_srgb",
    "spectrum_to_xyz",
    "xyz_to_srgb",
    "spectrum_to_srgb",
    "compute_skin_patch_color",
    "render_uniform_patch",
    "render_spatial_bssrdf_patch",
    "evaluate_viewer_state",
    "run_matplotlib_viewer",
    "ApproxPreset",
    "TargetLanguage",
    "approx_skin_linear_rgb",
    "approx_skin_srgb",
    "warp_skin_coordinates",
    "generate_shader_code",
    "write_standalone_implementations",
]

