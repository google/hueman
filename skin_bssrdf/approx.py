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
Fast closed-form runtime approximation of `compute_skin_patch_color`
(Donner & Jensen 2006 two-layer spectral BSSRDF skin model).

Maps the 3 normalized skin parameters in `[0.0, 1.0]`:
- `Cm` in [0.0, 1.0]: epidermal melanin (remapped internally to volume fraction [0.0, 0.5])
- `Bm` in [0.0, 1.0]: melanin blend (1.0 = eumelanin, 0.0 = pheomelanin)
- `Ch` in [0.0, 1.0]: dermal hemoglobin (remapped internally to volume fraction [0.001, 0.1])

directly to linear sRGB `(R_lin, G_lin, B_lin)` (and optionally gamma-encoded sRGB)
under the standard default parameters (`optics_model="calibrated"` NIST-calibrated constants,
`rho_s=1.0`, `d_epi=0.0616`, `gamma=0.75`, `eta=1.4`, `roughness=0.35`,
`furnace_specular="attenuate_only"`, `boundary_mode="matched"`, CIE D65 illuminant,
`exposure=1.0`). The 2D display look (`colorfulness` in [0, 1], default 1 like the generated
libraries) is applied afterwards; the polynomial itself approximates colorfulness = 0.

Mathematical Formulation
------------------------
1. **Perceptual Coordinate Warp to `[-1, 1]^3` (Only 2 `sqrt` and 2 `div` ops)**:
   The normalized inputs `Cm` and `Ch` in `[0, 1]` are clamped and linearly remapped to their
   physical volume fraction ranges `[0.0, 0.5]` and `[0.001, 0.1]`. Optical absorption in a
   scattering slab scales with `sqrt(mu_a / mu_s')` in diffusion theory. Warping the physical
   melanin and hemoglobin fractions via Padé-sqrt rational maps and normalizing to `[-1, 1]`
   eliminates boundary Runge phenomena and keeps all polynomial coefficients `< 1.0`
   (preventing catastrophic cancellation in `float32`):

       sm = sqrt(clamp(Cm, 0.0, 1.0) * 0.5)
       sh = sqrt(0.001 + clamp(Ch, 0.0, 1.0) * 0.099)
       u  = (U_SCALE * sm) / (sm + 0.45) - 1.0        # U_SCALE  = 3.2727922061357857
       v  = 2.0 * clamp(Bm, 0.0, 1.0) - 1.0
       w  = (W_SCALE * sh) / (sh + 0.12) - W_OFFSET   # W_SCALE  = 3.8733254612612678
                                                      # W_OFFSET = 1.8078291963274777
   (`U_SCALE`, `W_SCALE`, `W_OFFSET` are computed below from the domain bounds.)

2. **Square-Root Linear RGB Target Space (`C_lin = y * y`)**:
   Instead of fitting `C_lin` directly (where sRGB sensitivity `d(sRGB)/d(C_lin)` is 8x
   steeper for dark skin than light skin), the polynomial approximates `y = sqrt(C_lin)`.
   Because `sqrt(C_lin)` closely matches the `C_lin^(1/2.4)` sRGB transfer curve, uniform
   error in `y` yields uniform perceptual error across all skin tones while recovering
   `C_lin = y * y` with a single multiplication per channel (zero `pow`/`exp`/`log` calls).

3. **Separable Reduced-Cross-Term Polynomial Contraction**:
   For each channel `c in {R, G, B}`, `y_c(u, v, w) = psi(v, w)^T @ M_c @ phi(u)`, where
   `phi(u) = [1, u, u^2, ..., u^(r1-1)]` and `psi(v, w)` are shared across all 3 channels.

Presets & Verified Accuracy Across All 256^3 (16,777,216) Grid Points
(measured with `python main.py approx --validate-full`, float64 evaluation, colorfulness = 0):
- `"compact"` (`56` floats/ch = `168` floats total, `8x7` per channel):
  Max sRGB error = `0.711 / 255`, p99.9 = `0.657 / 255`, mean = `0.203 / 255`.
- `"balanced"` (default, `72` floats/ch = `216` floats total, `9x8` per channel):
  Max sRGB error = `0.698 / 255`, p99.9 = `0.632 / 255`, mean = `0.119 / 255`.
- `"high"` (`108` floats/ch = `324` floats total, `12x9` per channel):
  Max sRGB error = `0.691 / 255`, p99.9 = `0.629 / 255`, mean = `0.136 / 255`.

The maximum error of all presets is limited by the shared quadratic basis in `w` (hemoglobin);
the larger presets mainly reduce the mean error ("high" fits the minimax error, so its mean
is not lower than "balanced").
"""

from __future__ import annotations
from collections.abc import Sequence
import math
from pathlib import Path
from typing import Literal
import numpy as np

from .brdf import directional_hemispherical_reflectance, hemispherical_diffuse_reflectance
from .multipole import BoundaryMode, epidermis_hankel, multipole_profile_hankel
from .optics import SkinParameters, compute_layer_optics
from .renderer import (
    LOOK_CHROMA_DARK,
    LOOK_CHROMA_LIGHT,
    LOOK_CONTRAST,
    LOOK_DARK_CURVE,
    LOOK_HUE_DARK_DEG,
    LOOK_HUE_LIGHT_DEG,
    LOOK_L_DARK,
    LOOK_L_LIGHT,
    LOOK_L_PIVOT,
    _OKLAB_M1,
    _OKLAB_M1_INV,
    _OKLAB_M2,
    _OKLAB_M2_INV,
    apply_colorfulness,
    linear_to_srgb,
    spectrum_to_xyz,
    xyz_to_linear_srgb,
)
from .spectral_data import WAVELENGTHS_NM

ApproxPreset = Literal["compact", "balanced", "high"]
TargetLanguage = Literal["cpp", "glsl", "kotlin", "js"]

STANDALONE_PATHS: dict[TargetLanguage, str] = {
    "cpp": "hueman-cpp/hueman.hpp",
    "glsl": "hueman-glsl/hueman.glsl",
    "kotlin": "hueman-kotlin/Hueman.kt",
    "js": "hueman-js/hueman.js",
}

_APACHE_LICENSE_HEADER: tuple[str, ...] = (
    "/*",
    " * Copyright 2026 Google LLC",
    " *",
    ' * Licensed under the Apache License, Version 2.0 (the "License");',
    " * you may not use this file except in compliance with the License.",
    " * You may obtain a copy of the License at",
    " *",
    " *     http://www.apache.org/licenses/LICENSE-2.0",
    " *",
    " * Unless required by applicable law or agreed to in writing, software",
    ' * distributed under the License is distributed on an "AS IS" BASIS,',
    " * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
    " * See the License for the specific language governing permissions and",
    " * limitations under the License.",
    " */",
)

# Physical volume fraction ranges corresponding to normalized [0.0, 1.0] inputs:
#   cm in [0.0, 1.0] -> epidermal melanin volume fraction in [0.0, 0.5]
#   ch in [0.0, 1.0] -> dermal hemoglobin volume fraction in [0.001, 0.1]
CM_MIN: float = 0.0
CM_MAX: float = 0.5
CM_SPAN: float = CM_MAX - CM_MIN  # 0.5
CH_MIN: float = 0.001
CH_MAX: float = 0.1
CH_SPAN: float = CH_MAX - CH_MIN  # 0.099

# Exact warp constants mapping physical Cm in [CM_MIN, CM_MAX], Bm in [0.0, 1.0],
# and physical Ch in [CH_MIN, CH_MAX] to [-1, 1]^3
A_CM: float = 0.45
A_CH: float = 0.12
_U_RAW_MAX: float = math.sqrt(CM_MAX) / (math.sqrt(CM_MAX) + A_CM)
_W_RAW_MIN: float = math.sqrt(CH_MIN) / (math.sqrt(CH_MIN) + A_CH)
_W_RAW_MAX: float = math.sqrt(CH_MAX) / (math.sqrt(CH_MAX) + A_CH)

U_SCALE: float = 2.0 / _U_RAW_MAX                      # 3.2727922061357857
W_SCALE: float = 2.0 / (_W_RAW_MAX - _W_RAW_MIN)       # 3.8733254612612678
W_OFFSET: float = 1.0 + W_SCALE * _W_RAW_MIN           # 1.8078291963274777

# Basis index pairs (b, c) corresponding to v^b * w^c for each preset
BC_PAIRS_COMPACT: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 0), (2, 0), (3, 0),
    (0, 1), (1, 1), (2, 1),
    (0, 2),
)

BC_PAIRS_BALANCED: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 0), (2, 0), (3, 0),
    (0, 1), (1, 1), (2, 1),
    (0, 2), (1, 2),
)

BC_PAIRS_HIGH: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 0), (2, 0), (3, 0),
    (0, 1), (1, 1), (2, 1), (3, 1),
    (0, 2), (1, 2), (2, 2), (3, 2),
)

COEFFS_COMPACT_56: np.ndarray = np.array([
    # Channel R (8 x 7)
    [
        [+0.71601765, -0.22008222, -0.17177094, -0.04307518, +0.01044993, +0.02358964, +0.01193927],
        [-0.02931051, -0.05934400, -0.02295186, +0.01322241, +0.01232533, +0.01647841, +0.01034489],
        [+0.00167982, +0.00686242, +0.00980606, +0.00147511, -0.00570372, +0.00109832, +0.00369873],
        [-0.00028576, -0.00064984, -0.00067451, +0.00025855, +0.00064055, -0.00165133, -0.00174785],
        [-0.04190724, +0.03221781, +0.01602539, -0.00348165, -0.00140657, -0.00191149, -0.00253826],
        [+0.00491810, +0.00663666, -0.00406068, -0.00386961, +0.00433612, -0.00119848, -0.00365935],
        [-0.00127365, -0.00186444, +0.00153904, +0.00063038, -0.00300315, +0.00048350, +0.00199271],
        [-0.02239386, +0.01361687, +0.00906755, +0.00114043, -0.00067689, -0.00221844, -0.00166438],
    ],
    # Channel G (8 x 7)
    [
        [+0.59303484, -0.26236809, -0.17836749, +0.00385990, +0.07601681, +0.02756015, -0.01443641],
        [-0.02243346, -0.04517657, -0.01200617, +0.04285346, +0.03889914, -0.01185155, -0.01869801],
        [+0.00068477, +0.00522880, +0.00653986, -0.00103139, +0.00017319, -0.00053649, -0.00428279],
        [-0.00018803, +0.00094462, -0.00208965, -0.00435526, +0.00370688, +0.00247916, -0.00232326],
        [-0.07883963, +0.09243664, +0.02990168, -0.02417624, -0.02740463, -0.00460399, +0.01122656],
        [+0.00886152, +0.00991597, -0.00463717, -0.01227940, -0.01210471, +0.00343516, +0.00894274],
        [-0.00090160, -0.00047024, -0.00393849, -0.00153415, +0.00907450, +0.00150528, -0.00480998],
        [-0.02492092, +0.02396355, +0.01313790, +0.00143403, -0.01235684, -0.00665830, +0.00530180],
    ],
    # Channel B (8 x 7)
    [
        [+0.47893208, -0.33365430, -0.12863884, +0.13392563, +0.08128771, -0.03194568, -0.02673222],
        [-0.01529312, -0.01987141, +0.01870835, +0.03219874, -0.00127904, -0.01678644, -0.00659591],
        [+0.00090698, +0.00142867, -0.00159024, -0.00151667, +0.00205482, -0.00005379, -0.00152262],
        [-0.00010064, -0.00009493, +0.00046343, +0.00056454, -0.00027932, -0.00043638, -0.00004838],
        [-0.04173427, +0.10428364, -0.02140761, -0.07293886, +0.00238217, +0.02358748, +0.00614336],
        [+0.00450318, -0.00001464, -0.01351779, -0.00355648, +0.01009999, +0.00347291, -0.00119054],
        [-0.00023089, -0.00052828, +0.00052202, +0.00117290, -0.00025242, -0.00037289, +0.00023918],
        [-0.01059950, +0.01926032, +0.00822179, -0.01604243, -0.01112871, +0.00588848, +0.00475236],
    ],
], dtype=np.float64)

COEFFS_BALANCED_72: np.ndarray = np.array([
    # Channel R (9 x 8)
    [
        [+0.71571920, -0.22033819, -0.16678178, -0.03846267, -0.00593882, +0.00705475, +0.02381056, +0.01236721],
        [-0.03023786, -0.06054527, -0.02059163, +0.01701280, +0.00416449, +0.00479849, +0.01757345, +0.00965965],
        [+0.00168395, +0.00597466, +0.00759406, +0.00545021, +0.00354215, -0.00048451, -0.00357381, -0.00169112],
        [-0.00015630, -0.00098219, -0.00198887, +0.00042803, +0.00489060, +0.00123090, -0.00572067, -0.00365710],
        [-0.04165097, +0.03361385, +0.01596912, -0.00856529, -0.00198310, +0.00472633, -0.00217998, -0.00298720],
        [+0.00472108, +0.00657231, -0.00439521, -0.00631771, +0.00539608, +0.00464927, -0.00414190, -0.00332907],
        [-0.00053474, -0.00158555, -0.00073887, +0.00083759, -0.00076897, -0.00111884, +0.00147515, +0.00130095],
        [-0.02223085, +0.01443313, +0.00972886, -0.00037214, -0.00169136, -0.00037474, -0.00108608, -0.00076399],
        [+0.00234182, +0.00413316, +0.00037231, -0.00292498, -0.00297294, -0.00142070, +0.00103603, +0.00099095],
    ],
    # Channel G (9 x 8)
    [
        [+0.59268646, -0.26469188, -0.17417448, +0.01016797, +0.06536942, +0.03187397, -0.00757793, -0.00814489],
        [-0.02404551, -0.04582823, -0.00819811, +0.03698980, +0.03634636, +0.00406505, -0.01871724, -0.00984090],
        [+0.00096584, +0.00409254, +0.00683187, +0.00350340, -0.00394566, -0.00516297, -0.00093063, +0.00048586],
        [-0.00004813, -0.00037879, -0.00095168, -0.00112037, -0.00064431, +0.00020552, +0.00072506, +0.00037518],
        [-0.07905034, +0.09506824, +0.02571768, -0.03101553, -0.01289099, -0.00144874, +0.00076766, +0.00134805],
        [+0.00909927, +0.00997758, -0.00846565, -0.00969148, -0.00332549, -0.00309572, +0.00367654, +0.00379479],
        [-0.00059247, -0.00161443, -0.00160578, -0.00035947, +0.00164781, +0.00195142, +0.00000979, -0.00051705],
        [-0.02554234, +0.02620541, +0.01644946, -0.00661139, -0.01337606, -0.00358653, +0.00389572, +0.00204295],
        [+0.00221228, +0.00478564, +0.00000810, -0.00791356, -0.00540657, +0.00300066, +0.00359835, +0.00053729],
    ],
    # Channel B (9 x 8)
    [
        [+0.47950475, -0.33271569, -0.13989892, +0.12131536, +0.11218108, +0.00118422, -0.04768006, -0.02221550],
        [-0.01591511, -0.01930583, +0.02193219, +0.03102029, -0.00533807, -0.01514134, -0.00530927, -0.00122047],
        [+0.00043199, +0.00240510, +0.00541077, -0.00095768, -0.01607751, -0.00943882, +0.01049977, +0.00826254],
        [+0.00003294, -0.00071426, -0.00161295, +0.00175265, +0.00486780, +0.00020353, -0.00335476, -0.00130396],
        [-0.04174539, +0.10264200, -0.02215303, -0.06653021, +0.00483748, +0.01614515, +0.00449770, +0.00273087],
        [+0.00468482, -0.00053596, -0.01554144, -0.00273352, +0.01541896, +0.00519656, -0.00469822, -0.00205366],
        [-0.00016314, +0.00023198, +0.00004439, -0.00171870, +0.00119199, +0.00379753, -0.00104542, -0.00228885],
        [-0.01049869, +0.01873841, +0.00905164, -0.01329699, -0.01362596, +0.00140187, +0.00617710, +0.00211607],
        [+0.00093166, +0.00076944, -0.00218193, -0.00257810, +0.00011154, +0.00141263, +0.00120835, +0.00046298],
    ],
], dtype=np.float64)

COEFFS_HIGH_108: np.ndarray = np.array([
    # Channel R (12 x 9)
    [
        [+0.71564139, -0.22070969, -0.16528678, -0.03235598, -0.00807133, -0.01388583, +0.01431198, +0.02866009, +0.01133176],
        [-0.03014923, -0.06022487, -0.02100002, +0.01700118, +0.00818874, +0.00489427, +0.01007180, +0.00782395, +0.00238603],
        [+0.00182344, +0.00632318, +0.00637444, +0.00255338, +0.00809376, +0.01165508, -0.00284864, -0.01254777, -0.00545966],
        [-0.00019421, -0.00102664, -0.00190049, -0.00087761, +0.00181082, +0.00253211, -0.00002718, -0.00183379, -0.00089535],
        [-0.04163569, +0.03368612, +0.01551616, -0.01119536, -0.00270083, +0.01196881, +0.00300558, -0.00771028, -0.00404996],
        [+0.00466871, +0.00638007, -0.00454988, -0.00696940, +0.00399435, +0.00589954, -0.00107883, -0.00373311, -0.00145831],
        [-0.00050139, -0.00147953, -0.00036859, +0.00192330, -0.00069880, -0.00435376, -0.00070584, +0.00340924, +0.00177423],
        [+0.00006633, +0.00034458, +0.00064511, +0.00032561, -0.00070028, -0.00124018, -0.00040224, +0.00049320, +0.00031447],
        [-0.02216548, +0.01467266, +0.00966178, -0.00038539, -0.00012812, +0.00179867, -0.00140680, -0.00288470, -0.00100504],
        [+0.00225875, +0.00356745, -0.00044229, -0.00114644, +0.00176585, -0.00044482, -0.00287576, -0.00115407, +0.00011568],
        [-0.00021202, -0.00057758, +0.00000579, +0.00064699, -0.00132648, -0.00258144, +0.00043189, +0.00243632, +0.00102487],
        [+0.00003540, +0.00021167, +0.00029273, -0.00050809, -0.00152991, -0.00072546, +0.00085091, +0.00084225, +0.00017112],
    ],
    # Channel G (12 x 9)
    [
        [+0.59221846, -0.26374261, -0.16978789, +0.00598396, +0.05299175, +0.03679960, +0.00503015, -0.00980449, -0.00411279],
        [-0.02413180, -0.04494663, -0.00708740, +0.03100462, +0.02980718, +0.01410530, -0.00782461, -0.01474441, -0.00534482],
        [+0.00107104, +0.00432755, +0.00675921, +0.00385420, -0.00290615, -0.00598475, -0.00256548, +0.00074416, +0.00058240],
        [-0.00006587, -0.00026697, -0.00059714, -0.00109427, -0.00116386, -0.00016565, +0.00073983, +0.00055569, +0.00011591],
        [-0.07877856, +0.09531387, +0.02434158, -0.03061099, -0.00936222, -0.00389556, -0.00400684, +0.00319647, +0.00239098],
        [+0.00910477, +0.00950752, -0.00982150, -0.00804671, +0.00076414, -0.00696058, -0.00262279, +0.00630786, +0.00338373],
        [-0.00071766, -0.00201743, -0.00149927, +0.00029040, +0.00118359, +0.00159937, +0.00085305, -0.00041251, -0.00035974],
        [+0.00006971, +0.00022501, +0.00026168, +0.00026510, +0.00031624, +0.00004006, -0.00028242, -0.00019786, -0.00003297],
        [-0.02520499, +0.02629975, +0.01513815, -0.00655261, -0.01086552, -0.00344379, +0.00209880, +0.00177249, +0.00030179],
        [+0.00229551, +0.00433027, -0.00062977, -0.00639353, -0.00416586, +0.00140139, +0.00276956, +0.00090561, -0.00002577],
        [-0.00009710, -0.00058237, -0.00110843, -0.00032281, +0.00129387, +0.00125551, -0.00009632, -0.00052087, -0.00016258],
        [+0.00000937, +0.00004205, +0.00013774, +0.00028494, +0.00013597, -0.00031433, -0.00027898, +0.00011786, +0.00012648],
    ],
    # Channel B (12 x 9)
    [
        [+0.47971403, -0.33128158, -0.14000488, +0.11097127, +0.10438374, +0.02077478, -0.02885556, -0.03306996, -0.01131702],
        [-0.01609485, -0.02010122, +0.02352967, +0.03755973, -0.00716239, -0.02835882, -0.00761095, +0.00638614, +0.00282291],
        [+0.00033908, +0.00143380, +0.00417621, +0.00454142, -0.00762868, -0.01776276, -0.00286408, +0.01214101, +0.00633137],
        [+0.00016655, -0.00001875, -0.00214842, -0.00249426, +0.00394848, +0.00698347, -0.00027006, -0.00461596, -0.00184167],
        [-0.04168952, +0.10206665, -0.02360190, -0.06353488, +0.01127522, +0.01128375, -0.00535157, +0.00518950, +0.00482270],
        [+0.00514634, +0.00040283, -0.01839472, -0.01051094, +0.01785812, +0.02092369, -0.00021956, -0.01117593, -0.00474983],
        [-0.00043564, -0.00026747, +0.00254539, +0.00240938, -0.00377409, -0.00439003, +0.00144833, +0.00254205, +0.00050963],
        [-0.00025854, -0.00048104, +0.00135068, +0.00303177, -0.00133662, -0.00547688, -0.00122581, +0.00286764, +0.00141167],
        [-0.01048909, +0.01880327, +0.00924043, -0.01290798, -0.01396011, -0.00034281, +0.00550928, +0.00349365, +0.00088784],
        [+0.00067625, +0.00008303, -0.00151087, +0.00094101, +0.00120112, -0.00375987, -0.00225372, +0.00268938, +0.00184136],
        [+0.00027278, +0.00069725, -0.00182255, -0.00554012, +0.00134120, +0.01126866, +0.00392278, -0.00656691, -0.00385551],
        [-0.00010697, -0.00020201, +0.00097212, +0.00213774, -0.00135521, -0.00488461, -0.00090950, +0.00310364, +0.00155413],
    ],
], dtype=np.float64)

_PRESET_TABLE: dict[str, tuple[np.ndarray, tuple[tuple[int, int], ...]]] = {
    "compact": (COEFFS_COMPACT_56, BC_PAIRS_COMPACT),
    "balanced": (COEFFS_BALANCED_72, BC_PAIRS_BALANCED),
    "high": (COEFFS_HIGH_108, BC_PAIRS_HIGH),
}


def cm_to_physical(cm: float | np.ndarray) -> np.ndarray:
    """Remap normalized `cm` in `[0.0, 1.0]` to physical melanin volume fraction in `[0.0, 0.5]`."""
    return CM_MIN + np.clip(np.asarray(cm, dtype=np.float64), 0.0, 1.0) * CM_SPAN


def ch_to_physical(ch: float | np.ndarray) -> np.ndarray:
    """Remap normalized `ch` in `[0.0, 1.0]` to physical hemoglobin volume fraction in `[0.001, 0.1]`."""
    return CH_MIN + np.clip(np.asarray(ch, dtype=np.float64), 0.0, 1.0) * CH_SPAN


def physical_to_cm(cm_phys: float | np.ndarray) -> np.ndarray:
    """Map physical melanin volume fraction in `[0.0, 0.5]` to normalized `cm` in `[0.0, 1.0]`."""
    return (np.asarray(cm_phys, dtype=np.float64) - CM_MIN) / CM_SPAN


def physical_to_ch(ch_phys: float | np.ndarray) -> np.ndarray:
    """Map physical hemoglobin volume fraction in `[0.001, 0.1]` to normalized `ch` in `[0.0, 1.0]`."""
    return (np.asarray(ch_phys, dtype=np.float64) - CH_MIN) / CH_SPAN


def warp_skin_coordinates(
    Cm: float | np.ndarray,
    Bm: float | np.ndarray,
    Ch: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map normalized `(Cm, Bm, Ch)` in `[0.0, 1.0]^3` (internally remapped to physical
    `[0.0, 0.5] x [0.0, 1.0] x [0.001, 0.1]`) to warped coordinates `(u, v, w)` in
    `[-1.0, 1.0]^3` using only `sqrt` and `div`.
    """
    cm_phys = cm_to_physical(Cm)
    bm_arr = np.clip(np.asarray(Bm, dtype=np.float64), 0.0, 1.0)
    ch_phys = ch_to_physical(Ch)
    sm = np.sqrt(cm_phys)
    sh = np.sqrt(ch_phys)
    u = (U_SCALE * sm) / (sm + A_CM) - 1.0
    v = 2.0 * bm_arr - 1.0
    w = (W_SCALE * sh) / (sh + A_CH) - W_OFFSET
    return u, v, w


def approx_skin_linear_rgb(
    Cm: float | np.ndarray,
    Bm: float | np.ndarray,
    Ch: float | np.ndarray,
    preset: ApproxPreset = "balanced",
    colorfulness: float = 1.0,
) -> np.ndarray:
    """
    Evaluate the closed-form polynomial approximation for linear sRGB `(R_lin, G_lin, B_lin)`.

    `Cm`, `Bm`, and `Ch` are normalized in `[0.0, 1.0]` (`Cm` and `Ch` are remapped internally
    to physical epidermal melanin `[0.0, 0.5]` and dermal hemoglobin `[0.001, 0.1]`).
    `colorfulness` in [0, 1] applies the 2D display look (see `renderer.apply_colorfulness`):
    0 is physically accurate, 1 (default) is the full look for flat 2D UI swatches.

    Supports both scalar inputs (returning a `(3,)` float64 array) and arbitrary broadcastable
    NumPy array inputs (returning a `(*broadcast_shape, 3)` array).
    """
    if preset not in _PRESET_TABLE:
        raise ValueError(f"Unknown preset {preset!r}. Expected 'compact', 'balanced', or 'high'.")

    coeffs, bc_pairs = _PRESET_TABLE[preset]

    u, v, w = warp_skin_coordinates(Cm, Bm, Ch)
    u, v, w = np.broadcast_arrays(u, v, w)
    orig_shape = u.shape
    u_flat = u.ravel()
    v_flat = v.ravel()
    w_flat = w.ravel()

    r1 = coeffs.shape[2]
    B_u = np.vander(u_flat, r1, increasing=True)  # (N, r1)
    B_v = np.vander(v_flat, 4, increasing=True)   # (N, 4)
    B_w = np.vander(w_flat, 3, increasing=True)   # (N, 3)

    Psi = np.empty((u_flat.size, len(bc_pairs)), dtype=u_flat.dtype)
    for idx, (b, c) in enumerate(bc_pairs):
        Psi[:, idx] = B_v[:, b] * B_w[:, c]

    # Contract: (N, r1) @ (3, M_bc, r1)^T -> (N, M_bc, 3), then dot with Psi (N, M_bc)
    Q = np.einsum("na,cma->nmc", B_u, coeffs)
    y = np.einsum("nmc,nm->nc", Q, Psi)
    np.maximum(y, 0.0, out=y)
    lin_rgb = y * y
    if colorfulness > 0.0:
        lin_rgb = apply_colorfulness(lin_rgb, colorfulness)
    return lin_rgb.reshape(orig_shape + (3,))


def approx_skin_srgb(
    Cm: float | np.ndarray,
    Bm: float | np.ndarray,
    Ch: float | np.ndarray,
    preset: ApproxPreset = "balanced",
    clip: bool = True,
    colorfulness: float = 1.0,
) -> np.ndarray:
    """
    Evaluate the closed-form approximation and convert to gamma-encoded sRGB in `[0.0, 1.0]`.
    """
    lin_rgb = approx_skin_linear_rgb(Cm, Bm, Ch, preset=preset, colorfulness=colorfulness)
    return linear_to_srgb(lin_rgb, clip=clip)


def generate_shader_code(
    preset: ApproxPreset = "balanced",
    language: TargetLanguage = "glsl",
    fast: bool = False,
) -> str:
    """
    Generate self-contained, standalone source code (C++, GLSL, Kotlin, or JavaScript)
    for evaluating `skinToneLinearRgb(cm, bm, ch, colorfulness = 1)` (linear sRGB) and
    `skinTone(cm, bm, ch, colorfulness = 1)` (gamma-encoded sRGB).

    Args:
        preset: Accuracy/cost preset (`"compact"`, `"balanced"`, or `"high"`).
        language: Target language (`"cpp"`, `"glsl"`, `"kotlin"`, or `"js"`).
        fast: When `True`, emits the FMA-optimized transposed contraction that precomputes
            binary-tree powers of `u` (`u2..u8`), omits the redundant `psi0 = 1` multiply,
            and uses fused multiply-add where supported (`std::fmaf` in C++; GLSL emits plain
            `a * b + c`, which drivers contract, so the code also compiles under GLSL ES 3.00).
    """
    if preset not in _PRESET_TABLE:
        raise ValueError(f"Unknown preset {preset!r}.")
    if language not in STANDALONE_PATHS:
        raise ValueError(f"Unknown language {language!r}. Expected one of {tuple(STANDALONE_PATHS)}.")

    coeffs, bc_pairs = _PRESET_TABLE[preset]
    r1 = coeffs.shape[2]
    n_bc = len(bc_pairs)
    variant_tag = "fast FMA" if fast else "standard Horner"
    err_bound = "0.75"  # measured max over the 256^3 grid for every preset (see module docstring)
    meta_comment = (
        f"Closed-form human skin tone approximation of Donner & Jensen (2006) "
        f'"A Spectral BSSRDF for Shading Human Skin" - {preset} preset ({variant_tag}, '
        f"{n_bc}x{r1} = {n_bc * r1} floats/channel, max sRGB error < {err_bound}/255 "
        f"vs. the exact model at colorfulness 0)."
    )

    def _horner_1d(c_idx: int, m_idx: int, suffix: str = "") -> str:
        expr = f"{coeffs[c_idx, m_idx, r1 - 1]:.8f}{suffix}"
        for a in range(r1 - 2, -1, -1):
            val = float(coeffs[c_idx, m_idx, a])
            op = "+" if val >= 0.0 else "-"
            expr = f"({expr} * u {op} {abs(val):.8f}{suffix})"
        return expr

    # 2D display look (see renderer.apply_colorfulness and the renderer.LOOK_* constants)
    m1 = _OKLAB_M1
    m1i = _OKLAB_M1_INV
    m2 = _OKLAB_M2
    m2i = _OKLAB_M2_INV

    def _row(row: np.ndarray, suffix: str = "") -> str:
        return ", ".join(f"{float(x):.10f}{suffix}" for x in row)

    def _dot(row: np.ndarray, names: tuple[str, str, str], suffix: str = "") -> str:
        terms = []
        for k, (coef, name) in enumerate(zip(row, names)):
            val = float(coef)
            if k == 0:
                terms.append(f"{val:.10f}{suffix} * {name}")
            else:
                terms.append(f"{'+' if val >= 0 else '-'} {abs(val):.10f}{suffix} * {name}")
        return " ".join(terms)

    look = dict(
        ld=LOOK_L_DARK,
        inv_lr=1.0 / (LOOK_L_LIGHT - LOOK_L_DARK),
        gd=LOOK_CHROMA_DARK - 1.0,
        gr=LOOK_CHROMA_LIGHT - LOOK_CHROMA_DARK,
        hd=math.radians(LOOK_HUE_DARK_DEG),
        hr=math.radians(LOOK_HUE_LIGHT_DEG - LOOK_HUE_DARK_DEG),
        lp=LOOK_L_PIVOT,
        k=LOOK_CONTRAST,
        q=LOOK_DARK_CURVE,
    )

    def _num(x: float, fl: str = "") -> str:
        return f"{x:.10f}{fl}"

    def _signed(x: float, fl: str = "") -> str:
        """`+ |x|` or `- |x|`, to append a term to an expression."""
        return f"{'+' if x >= 0 else '-'} {abs(x):.10f}{fl}"

    def _g_term(fl: str = "") -> str:
        """Chroma gain slope: (LOOK_CHROMA_DARK - 1) + (LOOK_CHROMA_LIGHT - LOOK_CHROMA_DARK) * wt."""
        if look["gd"] == 0.0:
            return f"{_num(look['gr'], fl)} * wt"
        return f"{_num(look['gd'], fl)} {_signed(look['gr'], fl)} * wt"

    def _h_term(fl: str = "") -> str:
        """Hue rotation (radians) at full strength: hd + hr * wt."""
        return f"{_num(look['hd'], fl)} {_signed(look['hr'], fl)} * wt"

    def _look_body(fl: str, cbrt: str, maxf: str, minf: str, cos: str, sin: str, decl: str, end: str,
                   rgb: tuple[str, str, str], out: tuple[str, str, str], optimized: bool = False) -> list[str]:
        """
        Scalar display-look code in C-like syntax (C++ / Kotlin / JS). With `optimized`, cos/sin of
        the small hue rotation (|h| <= 12 deg) use short Taylor series (errors ~1e-7 / ~3e-9) and the
        OKLab inverse uses its unit first column (lms' = L + ...), saving three multiplies.
        """
        f = lambda x: _num(x, fl)  # noqa: E731
        z = f"0.0{fl}"
        names = ("l", "m", "s")
        mut = "var" if decl == "val" else decl  # l, m, s are reassigned
        return [
            f"    {mut} l = {cbrt}({maxf}({_dot(m1[0], rgb, fl)}, {z})){end}",
            f"    {mut} m = {cbrt}({maxf}({_dot(m1[1], rgb, fl)}, {z})){end}",
            f"    {mut} s = {cbrt}({maxf}({_dot(m1[2], rgb, fl)}, {z})){end}",
            f"    {decl} L = {_dot(m2[0], names, fl)}{end}",
            f"    {decl} A = {_dot(m2[1], names, fl)}{end}",
            f"    {decl} B = {_dot(m2[2], names, fl)}{end}",
            f"    {decl} t = {minf}({maxf}((L - {f(look['ld'])}) * {f(look['inv_lr'])}, {z}), 1.0{fl}){end}",
            f"    {decl} wt = t * t * (3.0{fl} - 2.0{fl} * t){end}",
            f"    {decl} g = 1.0{fl} + c * ({_g_term(fl)}){end}",
            f"    {decl} h = c * ({_h_term(fl)}){end}",
            *([
                f"    {decl} h2 = h * h{end}",
                f"    {decl} cs = 1.0{fl} - h2 * (0.5{fl} - h2 * {f(1.0 / 24.0)}){end}",
                f"    {decl} sn = h * (1.0{fl} - h2 * ({f(1.0 / 6.0)} - h2 * {f(1.0 / 120.0)})){end}",
            ] if optimized else [
                f"    {decl} cs = {cos}(h){end}",
                f"    {decl} sn = {sin}(h){end}",
            ]),
            f"    {decl} A2 = g * (A * cs - B * sn){end}",
            f"    {decl} B2 = g * (A * sn + B * cs){end}",
            f"    {decl} d = L - {f(look['lp'])}{end}",
            f"    {decl} dn = {minf}(d, {z}){end}",
            f"    {decl} L2 = {maxf}(L + c * ({f(look['k'])} * d - {f(look['q'])} * dn * dn), {z}){end}",
            *([
                # OKLab's inverse maps (L, 0, 0) to l' = m' = s' = L: its first column is 1
                f"    {v} = L2 {_signed(m2i[k][1], fl)} * A2 {_signed(m2i[k][2], fl)} * B2{end}"
                for k, v in enumerate(names)
            ] if optimized else [
                f"    l = {_dot(m2i[0], ('L2', 'A2', 'B2'), fl)}{end}",
                f"    m = {_dot(m2i[1], ('L2', 'A2', 'B2'), fl)}{end}",
                f"    s = {_dot(m2i[2], ('L2', 'A2', 'B2'), fl)}{end}",
            ]),
            f"    l = l * l * l{end}",
            f"    m = m * m * m{end}",
            f"    s = s * s * s{end}",
            f"    {out[0]}{maxf}({_dot(m1i[0], names, fl)}, {z}){out[2]}",
            f"    {out[1]}{maxf}({_dot(m1i[1], names, fl)}, {z}){out[2]}",
        ]

    colorfulness_doc = (
        "colorfulness: 2D display look in [0.0, 1.0] (0.0 = physically accurate, "
        "1.0 (default) = full look for flat 2D UI swatches: more colorful light tones, more lightness contrast)"
    )

    if language == "glsl":
        lines = [
            *_APACHE_LICENSE_HEADER,
            "",
            f"// {meta_comment}",
            "//",
            "// Parameters:",
            "//   cm: Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5])",
            "//   bm: Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin)",
            "//   ch: Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1])",
            f"//   {colorfulness_doc}",
            "",
            "vec3 huemanApplyColorfulness(vec3 rgb, float c) {",
            "    c = clamp(c, 0.0, 1.0);",
            f"    vec3 q = pow(max(vec3(dot(vec3({_row(m1[0])}), rgb),",
            f"                          dot(vec3({_row(m1[1])}), rgb),",
            f"                          dot(vec3({_row(m1[2])}), rgb)), vec3(0.0)), vec3(1.0 / 3.0));",
            f"    float L = dot(vec3({_row(m2[0])}), q);",
            f"    float A = dot(vec3({_row(m2[1])}), q);",
            f"    float B = dot(vec3({_row(m2[2])}), q);",
            f"    float t = clamp((L - {look['ld']:.10f}) * {look['inv_lr']:.10f}, 0.0, 1.0);",
            "    float wt = t * t * (3.0 - 2.0 * t);",
            f"    float g = 1.0 + c * ({_g_term()});",
            f"    float h = c * ({_h_term()});",
            "    float cs = cos(h), sn = sin(h);",
            "    float A2 = g * (A * cs - B * sn);",
            "    float B2 = g * (A * sn + B * cs);",
            f"    float d = L - {look['lp']:.10f};",
            "    float dn = min(d, 0.0);",
            f"    float L2 = max(L + c * ({look['k']:.10f} * d - {look['q']:.10f} * dn * dn), 0.0);",
            "    vec3 lab = vec3(L2, A2, B2);",
            f"    q = vec3(dot(vec3({_row(m2i[0])}), lab),",
            f"             dot(vec3({_row(m2i[1])}), lab),",
            f"             dot(vec3({_row(m2i[2])}), lab));",
            "    q = q * q * q;",
            f"    return max(vec3(dot(vec3({_row(m1i[0])}), q),",
            f"                    dot(vec3({_row(m1i[1])}), q),",
            f"                    dot(vec3({_row(m1i[2])}), q)), vec3(0.0));",
            "}",
            "",
            "vec3 skinToneLinearRgb(float cm, float bm, float ch, float colorfulness) {",
            f"    float sm = sqrt(clamp(cm, 0.0, 1.0) * {CM_SPAN:.1f});",
            f"    float sh = sqrt({CH_MIN:.3f} + clamp(ch, 0.0, 1.0) * {CH_SPAN:.3f});",
            f"    float u = ({U_SCALE:.8f} * sm) / (sm + {A_CM:.2f}) - 1.0;",
            "    float v = 2.0 * clamp(bm, 0.0, 1.0) - 1.0;",
            f"    float w = ({W_SCALE:.8f} * sh) / (sh + {A_CH:.2f}) - {W_OFFSET:.8f};",
            "    float v2 = v * v, v3 = v2 * v, w2 = w * w;",
        ]
        psi_exprs = {
            (0, 0): "1.0", (1, 0): "v", (2, 0): "v2", (3, 0): "v3",
            (0, 1): "w", (1, 1): "v * w", (2, 1): "v2 * w", (3, 1): "v3 * w",
            (0, 2): "w2", (1, 2): "v * w2", (2, 2): "v2 * w2", (3, 2): "v3 * w2",
        }
        for m_idx, pair in enumerate(bc_pairs):
            if m_idx > 0:
                lines.append(f"    float psi{m_idx} = {psi_exprs[pair]};")
        if not fast:
            for m_idx in range(n_bc):
                expr = f"vec3({coeffs[0, m_idx, r1-1]:.8f}, {coeffs[1, m_idx, r1-1]:.8f}, {coeffs[2, m_idx, r1-1]:.8f})"
                for a in range(r1 - 2, -1, -1):
                    c_vec = f"vec3({coeffs[0, m_idx, a]:.8f}, {coeffs[1, m_idx, a]:.8f}, {coeffs[2, m_idx, a]:.8f})"
                    expr = f"({expr} * u + {c_vec})"
                if m_idx == 0:
                    lines.append(f"    vec3 y = {expr};")
                else:
                    lines.append(f"    y += psi{m_idx} * {expr};")
        else:
            lines.append("    float u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u, u6 = u4 * u2;")
            if r1 >= 8:
                lines.append("    float u7 = u4 * u3;")
            if r1 >= 9:
                lines.append("    float u8 = u4 * u4;")
            u_vars = ("1.0", "u", "u2", "u3", "u4", "u5", "u6", "u7", "u8")[:r1]
            for a in range(r1):
                row_sum = f"vec3({coeffs[0, 0, a]:.8f}, {coeffs[1, 0, a]:.8f}, {coeffs[2, 0, a]:.8f})"
                for m_idx in range(1, n_bc):
                    c_vec = f"vec3({coeffs[0, m_idx, a]:.8f}, {coeffs[1, m_idx, a]:.8f}, {coeffs[2, m_idx, a]:.8f})"
                    # Plain multiply-add (no GLSL fma()) so the output compiles under GLSL ES 3.00 /
                    # WebGL2; drivers contract a * b + c into FMA where available.
                    row_sum = f"(psi{m_idx} * {c_vec} + {row_sum})"
                lines.append(f"    vec3 p{a} = {row_sum};")
            acc = "(p1 * u + p0)"
            for a in range(2, r1):
                acc = f"(p{a} * {u_vars[a]} + {acc})"
            lines.append(f"    vec3 y = {acc};")
        lines.extend([
            "    y = max(y, vec3(0.0));",
            "    vec3 lin = y * y;",
            "    return colorfulness > 0.0 ? huemanApplyColorfulness(lin, colorfulness) : lin;",
            "}",
            "",
            "vec3 skinToneLinearRgb(float cm, float bm, float ch) {",
            "    return skinToneLinearRgb(cm, bm, ch, 1.0);",
            "}",
            "",
            "vec3 skinTone(float cm, float bm, float ch, float colorfulness) {",
            "    vec3 lin = clamp(skinToneLinearRgb(cm, bm, ch, colorfulness), 0.0, 1.0);",
            "    vec3 lo = 12.92 * lin;",
            "    vec3 hi = 1.055 * pow(max(lin, vec3(1e-12)), vec3(1.0 / 2.4)) - 0.055;",
            "    return clamp(mix(hi, lo, lessThanEqual(lin, vec3(0.0031308))), 0.0, 1.0);",
            "}",
            "",
            "vec3 skinTone(float cm, float bm, float ch) {",
            "    return skinTone(cm, bm, ch, 1.0);",
            "}",
        ])
        return "\n".join(lines)

    if language == "kotlin":
        lines = [
            *_APACHE_LICENSE_HEADER,
            "",
            '@file:Suppress("NOTHING_TO_INLINE")',
            "",
            "package com.google.android.hueman",
            "",
            "import kotlin.jvm.JvmOverloads",

            "import kotlin.math.max",
            "import kotlin.math.min",
            "import kotlin.math.pow",
            "import kotlin.math.sqrt",
            "",
            f"// {meta_comment}",
            "",
        ]
        if fast:
            lines.extend([
                "private inline fun fma(a: Float, b: Float, c: Float): Float {",
                "    return a * b + c",
                "}",
                "",
            ])
        lines.extend([
            "private inline fun linearToSRGB(c: Float): Float {",
            "    val clamped = min(max(c, 0.0f), 1.0f)",
            "    return if (clamped <= 0.0031308f) {",
            "        12.92f * clamped",
            "    } else {",
            "        min(1.0f, 1.055f * clamped.pow(1.0f / 2.4f) - 0.055f)",
            "    }",
            "}",
            "",
            "/**",
            " * Fast, approximate cube root (max error vs. cbrt: 5.9604645E-7 in -1..1), from androidx",
            " * compose ui-util MathHelpers.kt (`androidx.compose.ui.util.fastCbrt`).",
            " */",
            "private fun fastCbrt(x: Float): Float {",
            "    val v = x.toRawBits().toLong() and 0x1ffffffffL",
            "    var estimate = Float.fromBits(0x2a510554 + (v / 3).toInt())",
            "    // 2 rounds of the Newton-Raphson method to improve accuracy",
            "    estimate -= (estimate - x / (estimate * estimate)) * (1.0f / 3.0f)",
            "    estimate -= (estimate - x / (estimate * estimate)) * (1.0f / 3.0f)",
            "    return estimate",
            "}",
            "",
            "private fun applyColorfulness(out: FloatArray, colorfulness: Float) {",
            "    val c = min(max(colorfulness, 0.0f), 1.0f)",
            "    val r = out[0]",
            "    val g0 = out[1]",
            "    val b = out[2]",
            *_look_body("f", "fastCbrt", "max", "min", "cos", "sin", "val", "", ("r", "g0", "b"), ("out[0] = ", "out[1] = ", ""), optimized=True),
            f"    out[2] = max({_dot(m1i[2], ('l', 'm', 's'), 'f')}, 0.0f)",
            "}",
            "",
            "/**",
            " * Computes a human skin tone in linear sRGB.",
            " *",
            " * @param cm Epidermal melanin in `[0.0, 1.0]` (remapped internally to volume fraction `[0.0, 0.5]`).",
            " * @param bm Melanin type blend in `[0.0, 1.0]` (`1.0` = eumelanin, `0.0` = pheomelanin).",
            " * @param ch Dermal hemoglobin in `[0.0, 1.0]` (remapped internally to volume fraction `[0.001, 0.1]`).",
            " * @param colorfulness 2D display look in `[0.0, 1.0]`: `0.0f` is physically accurate,",
            " *   `1.0f` (default) is the full look for flat 2D UI swatches.",
            " * @param out Optional 3-element destination array to avoid allocation.",
            " */",
            "@JvmOverloads",
            "fun skinToneLinearRgb(",
            "    cm: Float,",
            "    bm: Float,",
            "    ch: Float,",
            "    colorfulness: Float = 1.0f,",
            "    out: FloatArray = FloatArray(3)",
            "): FloatArray {",
            f"    val sm = sqrt(min(max(cm, 0.0f), 1.0f) * {CM_SPAN:.1f}f)",
            f"    val sh = sqrt({CH_MIN:.3f}f + min(max(ch, 0.0f), 1.0f) * {CH_SPAN:.3f}f)",
            f"    val u = ({U_SCALE:.8f}f * sm) / (sm + {A_CM:.2f}f) - 1.0f",
            "    val v = 2.0f * min(max(bm, 0.0f), 1.0f) - 1.0f",
            f"    val w = ({W_SCALE:.8f}f * sh) / (sh + {A_CH:.2f}f) - {W_OFFSET:.8f}f",
            "    val v2 = v * v",
            "    val v3 = v2 * v",
            "    val w2 = w * w",
        ])
        psi_exprs = {
            (0, 0): "1.0f", (1, 0): "v", (2, 0): "v2", (3, 0): "v3",
            (0, 1): "w", (1, 1): "v * w", (2, 1): "v2 * w", (3, 1): "v3 * w",
            (0, 2): "w2", (1, 2): "v * w2", (2, 2): "v2 * w2", (3, 2): "v3 * w2",
        }
        for m_idx, pair in enumerate(bc_pairs):
            if m_idx > 0:
                lines.append(f"    val psi{m_idx} = {psi_exprs[pair]}")
        if not fast:
            for c_idx, c_name in enumerate(("r", "g", "b")):
                terms = [
                    _horner_1d(c_idx, m_idx, "f") if m_idx == 0 else f"psi{m_idx} * {_horner_1d(c_idx, m_idx, 'f')}"
                    for m_idx in range(n_bc)
                ]
                joined = " +\n        ".join(terms)
                lines.append(f"    val y{c_name} = max(0.0f, {joined})")
        else:
            lines.append("    val u2 = u * u")
            lines.append("    val u3 = u2 * u")
            lines.append("    val u4 = u2 * u2")
            lines.append("    val u5 = u4 * u")
            lines.append("    val u6 = u4 * u2")
            if r1 >= 8:
                lines.append("    val u7 = u4 * u3")
            if r1 >= 9:
                lines.append("    val u8 = u4 * u4")
            u_vars = ("1.0f", "u", "u2", "u3", "u4", "u5", "u6", "u7", "u8")[:r1]
            for c_idx, c_name in enumerate(("r", "g", "b")):
                for a in range(r1):
                    row_sum = f"{coeffs[c_idx, 0, a]:.8f}f"
                    for m_idx in range(1, n_bc):
                        row_sum = f"fma(psi{m_idx}, {coeffs[c_idx, m_idx, a]:.8f}f, {row_sum})"
                    lines.append(f"    val p{c_name}{a} = {row_sum}")
                acc = f"fma(p{c_name}1, u, p{c_name}0)"
                for a in range(2, r1):
                    acc = f"fma(p{c_name}{a}, {u_vars[a]}, {acc})"
                lines.append(f"    val y{c_name} = max(0.0f, {acc})")
        lines.extend([
            "    out[0] = yr * yr",
            "    out[1] = yg * yg",
            "    out[2] = yb * yb",
            "    if (colorfulness > 0.0f) applyColorfulness(out, colorfulness)",
            "    return out",
            "}",
            "",
            "/**",
            " * Computes a human skin tone in gamma-encoded sRGB `[0.0, 1.0]`.",
            " *",
            " * @param cm Epidermal melanin in `[0.0, 1.0]` (remapped internally to volume fraction `[0.0, 0.5]`).",
            " * @param bm Melanin type blend in `[0.0, 1.0]` (`1.0` = eumelanin, `0.0` = pheomelanin).",
            " * @param ch Dermal hemoglobin in `[0.0, 1.0]` (remapped internally to volume fraction `[0.001, 0.1]`).",
            " * @param colorfulness 2D display look in `[0.0, 1.0]`: `0.0f` is physically accurate,",
            " *   `1.0f` (default) is the full look for flat 2D UI swatches.",
            " * @param out Optional 3-element destination array to avoid allocation.",
            " */",
            "@JvmOverloads",
            "fun skinTone(",
            "    cm: Float,",
            "    bm: Float,",
            "    ch: Float,",
            "    colorfulness: Float = 1.0f,",
            "    out: FloatArray = FloatArray(3)",
            "): FloatArray {",
            "    skinToneLinearRgb(cm, bm, ch, colorfulness, out)",
            "    out[0] = linearToSRGB(out[0])",
            "    out[1] = linearToSRGB(out[1])",
            "    out[2] = linearToSRGB(out[2])",
            "    return out",
            "}",
        ])
        return "\n".join(lines)

    if language == "js":
        lines = [
            *_APACHE_LICENSE_HEADER,
            "",
            f"// {meta_comment}",
            "",
        ]
        if fast:
            lines.extend([
                "const fma = (a, b, c) => a * b + c;",
                "",
            ])
        lines.extend([
            "function applyColorfulness(out, colorfulness) {",
            "    const c = colorfulness < 0.0 ? 0.0 : (colorfulness > 1.0 ? 1.0 : colorfulness);",
            "    const r = out[0], g0 = out[1], b = out[2];",
            *_look_body("", "Math.cbrt", "Math.max", "Math.min", "Math.cos", "Math.sin", "let", ";", ("r", "g0", "b"), ("out[0] = ", "out[1] = ", ";")),
            f"    out[2] = Math.max({_dot(m1i[2], ('l', 'm', 's'))}, 0.0);",
            "}",
            "",
            "function linearToSRGB(c) {",
            "    const clamped = c < 0.0 ? 0.0 : (c > 1.0 ? 1.0 : c);",
            "    return clamped <= 0.0031308",
            "        ? 12.92 * clamped",
            "        : Math.min(1.0, 1.055 * Math.pow(clamped, 1.0 / 2.4) - 0.055);",
            "}",
            "",
            "/**",
            " * Computes a human skin tone in linear sRGB.",
            " *",
            " * @param {number} cm Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5]).",
            " * @param {number} bm Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin).",
            " * @param {number} ch Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1]).",
            " * @param {number} [colorfulness=1.0] 2D display look in [0.0, 1.0]: 0.0 is physically accurate,",
            " *   1.0 is the full look for flat 2D UI swatches.",
            " * @param {number[] | Float32Array} [out] Optional 3-element destination array.",
            " * @returns {number[] | Float32Array} Linear sRGB triplet `[r, g, b]`.",
            " */",
            "export function skinToneLinearRgb(cm, bm, ch, colorfulness = 1.0, out = [0.0, 0.0, 0.0]) {",
            f"    const sm = Math.sqrt(Math.min(Math.max(cm, 0.0), 1.0) * {CM_SPAN:.1f});",
            f"    const sh = Math.sqrt({CH_MIN:.3f} + Math.min(Math.max(ch, 0.0), 1.0) * {CH_SPAN:.3f});",
            f"    const u = ({U_SCALE:.8f} * sm) / (sm + {A_CM:.2f}) - 1.0;",
            "    const v = 2.0 * Math.min(Math.max(bm, 0.0), 1.0) - 1.0;",
            f"    const w = ({W_SCALE:.8f} * sh) / (sh + {A_CH:.2f}) - {W_OFFSET:.8f};",
            "    const v2 = v * v, v3 = v2 * v, w2 = w * w;",
        ])
        psi_exprs = {
            (0, 0): "1.0", (1, 0): "v", (2, 0): "v2", (3, 0): "v3",
            (0, 1): "w", (1, 1): "v * w", (2, 1): "v2 * w", (3, 1): "v3 * w",
            (0, 2): "w2", (1, 2): "v * w2", (2, 2): "v2 * w2", (3, 2): "v3 * w2",
        }
        for m_idx, pair in enumerate(bc_pairs):
            if m_idx > 0:
                lines.append(f"    const psi{m_idx} = {psi_exprs[pair]};")
        if not fast:
            for c_idx, c_name in enumerate(("r", "g", "b")):
                terms = [
                    _horner_1d(c_idx, m_idx) if m_idx == 0 else f"psi{m_idx} * {_horner_1d(c_idx, m_idx)}"
                    for m_idx in range(n_bc)
                ]
                joined = " +\n        ".join(terms)
                lines.append(f"    const y{c_name} = Math.max(0.0, {joined});")
        else:
            lines.append("    const u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u, u6 = u4 * u2;")
            if r1 >= 8:
                lines.append("    const u7 = u4 * u3;")
            if r1 >= 9:
                lines.append("    const u8 = u4 * u4;")
            u_vars = ("1.0", "u", "u2", "u3", "u4", "u5", "u6", "u7", "u8")[:r1]
            for c_idx, c_name in enumerate(("r", "g", "b")):
                for a in range(r1):
                    row_sum = f"{coeffs[c_idx, 0, a]:.8f}"
                    for m_idx in range(1, n_bc):
                        row_sum = f"fma(psi{m_idx}, {coeffs[c_idx, m_idx, a]:.8f}, {row_sum})"
                    lines.append(f"    const p{c_name}{a} = {row_sum};")
                acc = f"fma(p{c_name}1, u, p{c_name}0)"
                for a in range(2, r1):
                    acc = f"fma(p{c_name}{a}, {u_vars[a]}, {acc})"
                lines.append(f"    const y{c_name} = Math.max(0.0, {acc});")
        lines.extend([
            "    out[0] = yr * yr;",
            "    out[1] = yg * yg;",
            "    out[2] = yb * yb;",
            "    if (colorfulness > 0.0) applyColorfulness(out, colorfulness);",
            "    return out;",
            "}",
            "",
            "/**",
            " * Computes a human skin tone in gamma-encoded sRGB `[0.0, 1.0]`.",
            " *",
            " * @param {number} cm Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5]).",
            " * @param {number} bm Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin).",
            " * @param {number} ch Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1]).",
            " * @param {number} [colorfulness=1.0] 2D display look in [0.0, 1.0]: 0.0 is physically accurate,",
            " *   1.0 is the full look for flat 2D UI swatches.",
            " * @param {number[] | Float32Array} [out] Optional 3-element destination array.",
            " * @returns {number[] | Float32Array} Gamma-encoded sRGB triplet `[r, g, b]`.",
            " */",
            "export function skinTone(cm, bm, ch, colorfulness = 1.0, out = [0.0, 0.0, 0.0]) {",
            "    skinToneLinearRgb(cm, bm, ch, colorfulness, out);",
            "    out[0] = linearToSRGB(out[0]);",
            "    out[1] = linearToSRGB(out[1]);",
            "    out[2] = linearToSRGB(out[2]);",
            "    return out;",
            "}",
        ])
        return "\n".join(lines)

    # C++
    lines = [
        *_APACHE_LICENSE_HEADER,
        "",
        "#ifndef HUEMAN_HPP_",
        "#define HUEMAN_HPP_",
        "",
        "#include <algorithm>",
        "#include <array>",
        "#include <cmath>",
        "",
        f"// {meta_comment}",
        "",
        "namespace hueman {",
        "",
        "namespace detail {",
        "inline std::array<float, 3> applyColorfulness(const std::array<float, 3>& rgb, float colorfulness) noexcept {",
        "    const float c = std::min(std::max(colorfulness, 0.0f), 1.0f);",
        "    const float r = rgb[0], g0 = rgb[1], b = rgb[2];",
        *_look_body("f", "std::cbrt", "std::max", "std::min", "std::cos", "std::sin", "float", ";", ("r", "g0", "b"), ("const float outR = ", "const float outG = ", ";")),
        f"    const float outB = std::max({_dot(m1i[2], ('l', 'm', 's'), 'f')}, 0.0f);",
        "    return {outR, outG, outB};",
        "}",
        "",
        "inline float linearToSRGB(float c) noexcept {",
        "    const float clamped = std::min(std::max(c, 0.0f), 1.0f);",
        "    return clamped <= 0.0031308f",
        "        ? 12.92f * clamped",
        "        : std::min(1.0f, 1.055f * std::pow(clamped, 1.0f / 2.4f) - 0.055f);",
        "}",
        "}  // namespace detail",
        "",
        "// Computes a human skin tone in linear sRGB.",
        "//   cm: Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5])",
        "//   bm: Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin)",
        "//   ch: Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1])",
        f"//   {colorfulness_doc}",
        "inline std::array<float, 3> skinToneLinearRgb(",
        "    float cm,",
        "    float bm,",
        "    float ch,",
        "    float colorfulness = 1.0f",
        ") noexcept {",
        f"    const float sm = std::sqrt(std::min(std::max(cm, 0.0f), 1.0f) * {CM_SPAN:.1f}f);",
        f"    const float sh = std::sqrt({CH_MIN:.3f}f + std::min(std::max(ch, 0.0f), 1.0f) * {CH_SPAN:.3f}f);",
        f"    const float u = ({U_SCALE:.8f}f * sm) / (sm + {A_CM:.2f}f) - 1.0f;",
        "    const float v = 2.0f * std::min(std::max(bm, 0.0f), 1.0f) - 1.0f;",
        f"    const float w = ({W_SCALE:.8f}f * sh) / (sh + {A_CH:.2f}f) - {W_OFFSET:.8f}f;",
        "    const float v2 = v * v, v3 = v2 * v, w2 = w * w;",
    ]
    psi_exprs = {
        (0, 0): "1.0f", (1, 0): "v", (2, 0): "v2", (3, 0): "v3",
        (0, 1): "w", (1, 1): "v * w", (2, 1): "v2 * w", (3, 1): "v3 * w",
        (0, 2): "w2", (1, 2): "v * w2", (2, 2): "v2 * w2", (3, 2): "v3 * w2",
    }
    for m_idx, pair in enumerate(bc_pairs):
        if m_idx > 0:
            lines.append(f"    const float psi{m_idx} = {psi_exprs[pair]};")
    if not fast:
        for c_idx, c_name in enumerate(("r", "g", "b")):
            terms = [
                _horner_1d(c_idx, m_idx, "f") if m_idx == 0 else f"psi{m_idx} * {_horner_1d(c_idx, m_idx, 'f')}"
                for m_idx in range(n_bc)
            ]
            joined = " +\n        ".join(terms)
            lines.append(f"    const float y{c_name} = std::max(0.0f, {joined});")
    else:
        lines.append("    const float u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u, u6 = u4 * u2;")
        if r1 >= 8:
            lines.append("    const float u7 = u4 * u3;")
        if r1 >= 9:
            lines.append("    const float u8 = u4 * u4;")
        u_vars = ("1.0f", "u", "u2", "u3", "u4", "u5", "u6", "u7", "u8")[:r1]
        for c_idx, c_name in enumerate(("r", "g", "b")):
            for a in range(r1):
                row_sum = f"{coeffs[c_idx, 0, a]:.8f}f"
                for m_idx in range(1, n_bc):
                    row_sum = f"std::fmaf(psi{m_idx}, {coeffs[c_idx, m_idx, a]:.8f}f, {row_sum})"
                lines.append(f"    const float p{c_name}{a} = {row_sum};")
            acc = f"std::fmaf(p{c_name}1, u, p{c_name}0)"
            for a in range(2, r1):
                acc = f"std::fmaf(p{c_name}{a}, {u_vars[a]}, {acc})"
            lines.append(f"    const float y{c_name} = std::max(0.0f, {acc});")
    lines.extend([
        "    const std::array<float, 3> lin = {yr * yr, yg * yg, yb * yb};",
        "    return colorfulness > 0.0f ? detail::applyColorfulness(lin, colorfulness) : lin;",
        "}",
        "",
        "// Computes a human skin tone in gamma-encoded sRGB [0.0, 1.0].",
        "//   cm: Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5])",
        "//   bm: Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin)",
        "//   ch: Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1])",
        f"//   {colorfulness_doc}",
        "inline std::array<float, 3> skinTone(",
        "    float cm,",
        "    float bm,",
        "    float ch,",
        "    float colorfulness = 1.0f",
        ") noexcept {",
        "    const std::array<float, 3> lin = skinToneLinearRgb(cm, bm, ch, colorfulness);",
        "    return {",
        "        detail::linearToSRGB(lin[0]),",
        "        detail::linearToSRGB(lin[1]),",
        "        detail::linearToSRGB(lin[2])",
        "    };",
        "}",
        "}  // namespace hueman",
        "",
        "#endif  // HUEMAN_HPP_",
    ])
    return "\n".join(lines)


def _generate_cpp_cmake() -> str:
    return "\n".join([
        "# Copyright 2026 Google LLC",
        "#",
        '# Licensed under the Apache License, Version 2.0 (the "License");',
        "# you may not use this file except in compliance with the License.",
        "# You may obtain a copy of the License at",
        "#",
        "#     http://www.apache.org/licenses/LICENSE-2.0",
        "#",
        "# Unless required by applicable law or agreed to in writing, software",
        '# distributed under the License is distributed on an "AS IS" BASIS,',
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
        "# See the License for the specific language governing permissions and",
        "# limitations under the License.",
        "",
        "cmake_minimum_required(VERSION 3.14)",
        "project(hueman LANGUAGES CXX)",
        "",
        "add_library(hueman INTERFACE)",
        "add_library(hueman::hueman ALIAS hueman)",
        'target_include_directories(hueman INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")',
        "target_compile_features(hueman INTERFACE cxx_std_11)",
    ])


def _generate_js_dts() -> str:
    return "\n".join([
        *_APACHE_LICENSE_HEADER,
        "",
        "/**",
        " * Computes a human skin tone in linear sRGB.",
        " *",
        " * @param cm Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5]).",
        " * @param bm Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin).",
        " * @param ch Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1]).",
        " * @param colorfulness 2D display look in [0.0, 1.0] (0.0 = physically accurate; default: 1.0 = full look).",
        " * @param out Optional 3-element destination array or Float32Array.",
        " * @returns Linear sRGB triplet `[r, g, b]`.",
        " */",
        "export function skinToneLinearRgb<T extends number[] | Float32Array = [number, number, number]>(",
        "    cm: number,",
        "    bm: number,",
        "    ch: number,",
        "    colorfulness?: number,",
        "    out?: T",
        "): T;",
        "",
        "/**",
        " * Computes a human skin tone in gamma-encoded sRGB `[0.0, 1.0]`.",
        " *",
        " * @param cm Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5]).",
        " * @param bm Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin).",
        " * @param ch Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1]).",
        " * @param colorfulness 2D display look in [0.0, 1.0] (0.0 = physically accurate; default: 1.0 = full look).",
        " * @param out Optional 3-element destination array or Float32Array.",
        " * @returns Gamma-encoded sRGB triplet `[r, g, b]`.",
        " */",
        "export function skinTone<T extends number[] | Float32Array = [number, number, number]>(",
        "    cm: number,",
        "    bm: number,",
        "    ch: number,",
        "    colorfulness?: number,",
        "    out?: T",
        "): T;",

    ])


def _generate_js_package_json() -> str:
    return "\n".join([
        "{",
        '  "name": "hueman",',
        '  "version": "0.1.0",',
        '  "description": "Physically based human skin tone generator (Donner & Jensen 2006)",',
        '  "license": "Apache-2.0",',
        '  "type": "module",',
        '  "main": "./hueman.js",',
        '  "module": "./hueman.js",',
        '  "types": "./hueman.d.ts",',
        '  "exports": {',
        '    ".": {',
        '      "types": "./hueman.d.ts",',
        '      "default": "./hueman.js"',
        "    }",
        "  },",
        '  "sideEffects": false',
        "}",
    ])


def write_standalone_implementations(
    root_dir: Path = Path("."),
    preset: ApproxPreset = "balanced",
    languages: Sequence[TargetLanguage] = ("cpp", "glsl", "kotlin", "js"),
    fast: bool = False,
) -> list[Path]:
    """
    Write standalone `hueman-<language>/` implementation files under `root_dir`.
    """
    written: list[Path] = []
    base_dir = Path(root_dir)
    for lang in languages:
        if lang not in STANDALONE_PATHS:
            raise ValueError(f"Unknown language {lang!r}. Expected one of {tuple(STANDALONE_PATHS)}.")
        code = generate_shader_code(preset=preset, language=lang, fast=fast)
        out_path = base_dir / STANDALONE_PATHS[lang]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(code + "\n", encoding="utf-8")
        written.append(out_path)

        if lang == "cpp":
            cmake_path = out_path.parent / "CMakeLists.txt"
            cmake_path.write_text(_generate_cpp_cmake() + "\n", encoding="utf-8")
            written.append(cmake_path)
        elif lang == "js":
            dts_path = out_path.parent / "hueman.d.ts"
            dts_path.write_text(_generate_js_dts() + "\n", encoding="utf-8")
            written.append(dts_path)
            pkg_path = out_path.parent / "package.json"
            pkg_path.write_text(_generate_js_package_json() + "\n", encoding="utf-8")
            written.append(pkg_path)
            docs_js_dir = base_dir / "docs" / "js"
            if docs_js_dir.is_dir():
                web_js_path = docs_js_dir / "hueman.js"
                web_js_path.write_text(code + "\n", encoding="utf-8")
                written.append(web_js_path)
    return written


def compute_exact_linear_rgb_grid(
    cm_vals: np.ndarray,
    bm_vals: np.ndarray,
    ch_vals: np.ndarray,
    boundary_mode: BoundaryMode = "matched",
) -> np.ndarray:
    """
    Vectorized exact `float64` evaluation of linear sRGB `(R_lin, G_lin, B_lin)` on a
    3D product grid `(len(cm_vals), len(bm_vals), len(ch_vals), 3)` of physical volume
    fractions (`cm_vals` in `[0.0, 0.5]`, `bm_vals` in `[0.0, 1.0]`, `ch_vals` in `[0.001, 0.1]`):
    the linear (not gamma-encoded) color of `renderer.compute_skin_patch_spectrum` with
    default parameters, clipped to [0, 1] (colorfulness 0). This is the target fitted by
    the polynomial.
    """
    if boundary_mode not in ("matched", "symmetric_matched"):
        raise ValueError(f"Unknown boundary_mode: {boundary_mode!r}")
    base_params = SkinParameters()
    n_lam = len(WAVELENGTHS_NM)
    rho_dr_o = directional_hemispherical_reflectance(
        1.0, rho_s=base_params.rho_s, sigma=base_params.roughness, eta=base_params.eta
    )
    rho_d = hemispherical_diffuse_reflectance(
        rho_s=base_params.rho_s, sigma=base_params.roughness, eta=base_params.eta
    )
    subsurface_scale = (1.0 - rho_dr_o) * (1.0 - rho_d)
    M_sub_to_lin = (
        xyz_to_linear_srgb(spectrum_to_xyz(np.eye(n_lam, dtype=np.float64)))
        * subsurface_scale
    )

    sa_derm_all = np.empty((len(ch_vals), n_lam), dtype=np.float64)
    ssp_derm_all = np.empty((len(ch_vals), n_lam), dtype=np.float64)
    for k, ch in enumerate(ch_vals):
        opt = compute_layer_optics(SkinParameters(Ch=float(ch)))
        sa_derm_all[k] = opt.sigma_a_derm
        ssp_derm_all[k] = opt.sigma_sp_derm
    R2_flat, _ = multipole_profile_hankel(
        0.0,
        sa_derm_all.ravel(),
        ssp_derm_all.ravel(),
        d_mm=np.inf,
        eta_top=1.0,
        eta_bot=1.0,
    )
    R2_all = R2_flat.reshape(len(ch_vals), n_lam)

    # Kubelka-Munk combination (see multipole.two_layer_reflectance_hankel):
    #   R_12 = R_1^+ + T_1^+ R_2 T_1^- / (1 - R_2 R_1^-)
    # with R_1^- = R_1^+ and T_1^- = T_1^+ for "symmetric_matched".
    R1_pos_all = np.empty((len(cm_vals), len(bm_vals), n_lam), dtype=np.float64)
    R1_neg_all = np.empty((len(cm_vals), len(bm_vals), n_lam), dtype=np.float64)
    T1_prod_all = np.empty((len(cm_vals), len(bm_vals), n_lam), dtype=np.float64)
    for i, cm in enumerate(cm_vals):
        sa_row = np.empty((len(bm_vals), n_lam), dtype=np.float64)
        ssp_row = np.empty((len(bm_vals), n_lam), dtype=np.float64)
        for j, bm in enumerate(bm_vals):
            opt = compute_layer_optics(SkinParameters(Cm=float(cm), Bm=float(bm)))
            sa_row[j] = opt.sigma_a_epi
            ssp_row[j] = opt.sigma_sp_epi
        r1_p, t1_p, r1_n, t1_n = epidermis_hankel(
            0.0,
            sa_row.ravel(),
            ssp_row.ravel(),
            d_mm=base_params.d_epi,
            eta=base_params.eta,
            boundary_mode=boundary_mode,
        )
        R1_pos_all[i] = r1_p.reshape(len(bm_vals), n_lam)
        R1_neg_all[i] = r1_n.reshape(len(bm_vals), n_lam)
        T1_prod_all[i] = (t1_p * t1_n).reshape(len(bm_vals), n_lam)

    R1_lin = R1_pos_all @ M_sub_to_lin
    lin_grid = np.empty((len(cm_vals), len(bm_vals), len(ch_vals), 3), dtype=np.float64)
    for i in range(len(cm_vals)):
        num = T1_prod_all[i, :, None, :] * R2_all[None, :, :]
        den = np.maximum(1.0 - R1_neg_all[i, :, None, :] * R2_all[None, :, :], 1e-12)
        lin_grid[i] = np.clip(
            R1_lin[i, :, None, :] + ((num / den) @ M_sub_to_lin), 0.0, 1.0
        )
    return lin_grid


def fit_skin_approx_coefficients(
    n_u: int = 56,
    n_v: int = 22,
    n_w: int = 18,
    n_irls: int = 22,
) -> dict[ApproxPreset, np.ndarray]:
    """
    Recompute the polynomial coefficient tables (`COEFFS_COMPACT_56`, `COEFFS_BALANCED_72`,
    and `COEFFS_HIGH_108`) from scratch via Chebyshev-node sampling in `(u, v, w)` and
    Iteratively Reweighted Least Squares (IRLS) minimax polishing in sRGB space.
    """
    # 1. Chebyshev nodes of the second kind in [-1, 1] along u, v, w
    u_cheb = -np.cos(np.pi * np.arange(n_u) / (n_u - 1))
    u_raw_fit = 0.5 * (u_cheb + 1.0) * _U_RAW_MAX
    cm_fit = (A_CM * u_raw_fit / (1.0 - u_raw_fit)) ** 2

    v_cheb = -np.cos(np.pi * np.arange(n_v) / (n_v - 1))
    bm_fit = 0.5 * (v_cheb + 1.0)

    w_cheb = -np.cos(np.pi * np.arange(n_w) / (n_w - 1))
    w_raw_fit = _W_RAW_MIN + 0.5 * (w_cheb + 1.0) * (_W_RAW_MAX - _W_RAW_MIN)
    ch_fit = (A_CH * w_raw_fit / (1.0 - w_raw_fit)) ** 2

    # 2. Exact float64 linear RGB and sRGB on the Chebyshev grid
    lin_fit = compute_exact_linear_rgb_grid(cm_fit, bm_fit, ch_fit)
    srgb_fit = linear_to_srgb(lin_fit, clip=True)
    y_fit = np.sqrt(lin_fit)

    y_sub = y_fit.reshape(-1, 3)
    srgb_sub = srgb_fit.reshape(-1, 3)

    specs: dict[ApproxPreset, tuple[int, tuple[tuple[int, int], ...]]] = {
        "compact": (7, BC_PAIRS_COMPACT),
        "balanced": (8, BC_PAIRS_BALANCED),
        "high": (9, BC_PAIRS_HIGH),
    }

    fitted: dict[ApproxPreset, np.ndarray] = {}
    B2_f = np.vander(v_cheb, 4, increasing=True)
    B3_f = np.vander(w_cheb, 3, increasing=True)

    for name, (r1, bc_pairs) in specs.items():
        B1_f = np.vander(u_cheb, r1, increasing=True)
        n_cols = len(bc_pairs) * r1
        Phi = np.empty((n_u * n_v * n_w, n_cols), dtype=np.float64)
        col = 0
        for b, c in bc_pairs:
            for a in range(r1):
                Phi[:, col] = np.einsum(
                    "i,j,k->ijk", B1_f[:, a], B2_f[:, b], B3_f[:, c]
                ).ravel()
                col += 1

        M_f64 = np.zeros((3, len(bc_pairs), r1), dtype=np.float64)
        for ch_idx in range(3):
            w_irls = np.ones(len(y_sub), dtype=np.float64)
            g_c, *_ = np.linalg.lstsq(Phi, y_sub[:, ch_idx], rcond=None)
            best_g = g_c.copy()
            best_max = float("inf")
            for _ in range(n_irls):
                y_p = np.maximum(Phi @ g_c, 0.0)
                s_p = linear_to_srgb(y_p ** 2, clip=True)
                err = np.abs(s_p - srgb_sub[:, ch_idx]) * 255.0
                cur_max = float(err.max())
                if cur_max < best_max:
                    best_max = cur_max
                    best_g = g_c.copy()
                w_irls = np.minimum(
                    w_irls * ((err + 0.04) ** 0.85) / np.mean(w_irls), 800.0
                )
                sw = np.sqrt(w_irls)
                g_c, *_ = np.linalg.lstsq(
                    Phi * sw[:, None], y_sub[:, ch_idx] * sw, rcond=None
                )
            M_f64[ch_idx] = best_g.reshape(len(bc_pairs), r1)
        fitted[name] = M_f64

    return fitted

