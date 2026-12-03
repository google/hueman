/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef HUEMAN_HPP_
#define HUEMAN_HPP_

#include <algorithm>
#include <array>
#include <cmath>

// Closed-form human skin tone approximation of Donner & Jensen (2006) "A Spectral BSSRDF for Shading Human Skin" - balanced preset (standard Horner, 9x8 = 72 floats/channel, max sRGB error < 0.75/255 vs. the exact model at colorfulness 0).

namespace hueman {

namespace detail {
inline std::array<float, 3> applyColorfulness(const std::array<float, 3>& rgb, float colorfulness) noexcept {
    const float c = std::min(std::max(colorfulness, 0.0f), 1.0f);
    const float r = rgb[0], g0 = rgb[1], b = rgb[2];
    float l = std::cbrt(std::max(0.4122214708f * r + 0.5363325363f * g0 + 0.0514459929f * b, 0.0f));
    float m = std::cbrt(std::max(0.2119034982f * r + 0.6806995451f * g0 + 0.1073969566f * b, 0.0f));
    float s = std::cbrt(std::max(0.0883024619f * r + 0.2817188376f * g0 + 0.6299787005f * b, 0.0f));
    float L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
    float A = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
    float B = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
    float t = std::min(std::max((L - 0.4500000000f) * 2.8571428571f, 0.0f), 1.0f);
    float wt = t * t * (3.0f - 2.0f * t);
    float g = 1.0f + c * (0.4500000000f * wt);
    float h = c * (-0.0698131701f - 0.1396263402f * wt);
    float cs = std::cos(h);
    float sn = std::sin(h);
    float A2 = g * (A * cs - B * sn);
    float B2 = g * (A * sn + B * cs);
    float d = L - 0.5800000000f;
    float dn = std::min(d, 0.0f);
    float L2 = std::max(L + c * (0.3500000000f * d - 1.6000000000f * dn * dn), 0.0f);
    l = 0.9999999985f * L2 + 0.3963377922f * A2 + 0.2158037581f * B2;
    m = 1.0000000089f * L2 - 0.1055613423f * A2 - 0.0638541748f * B2;
    s = 1.0000000547f * L2 - 0.0894841821f * A2 - 1.2914855379f * B2;
    l = l * l * l;
    m = m * m * m;
    s = s * s * s;
    const float outR = std::max(4.0767416613f * l - 3.3077115904f * m + 0.2309699287f * s, 0.0f);
    const float outG = std::max(-1.2684380041f * l + 2.6097574007f * m - 0.3413193963f * s, 0.0f);
    const float outB = std::max(-0.0041960865f * l - 0.7034186145f * m + 1.7076147009f * s, 0.0f);
    return {outR, outG, outB};
}

inline float linearToSRGB(float c) noexcept {
    const float clamped = std::min(std::max(c, 0.0f), 1.0f);
    return clamped <= 0.0031308f
        ? 12.92f * clamped
        : std::min(1.0f, 1.055f * std::pow(clamped, 1.0f / 2.4f) - 0.055f);
}
}  // namespace detail

// Computes a human skin tone in linear sRGB.
//   cm: Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5])
//   bm: Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin)
//   ch: Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1])
//   colorfulness: 2D display look in [0.0, 1.0] (0.0 = physically accurate, 1.0 (default) = full look for flat 2D UI swatches: more colorful light tones, more lightness contrast)
inline std::array<float, 3> skinToneLinearRgb(
    float cm,
    float bm,
    float ch,
    float colorfulness = 1.0f
) noexcept {
    const float sm = std::sqrt(std::min(std::max(cm, 0.0f), 1.0f) * 0.5f);
    const float sh = std::sqrt(0.001f + std::min(std::max(ch, 0.0f), 1.0f) * 0.099f);
    const float u = (3.27279221f * sm) / (sm + 0.45f) - 1.0f;
    const float v = 2.0f * std::min(std::max(bm, 0.0f), 1.0f) - 1.0f;
    const float w = (3.87332546f * sh) / (sh + 0.12f) - 1.80782920f;
    const float v2 = v * v, v3 = v2 * v, w2 = w * w;
    const float psi1 = v;
    const float psi2 = v2;
    const float psi3 = v3;
    const float psi4 = w;
    const float psi5 = v * w;
    const float psi6 = v2 * w;
    const float psi7 = w2;
    const float psi8 = v * w2;
    const float yr = std::max(0.0f, (((((((0.01236721f * u + 0.02381056f) * u + 0.00705475f) * u - 0.00593882f) * u - 0.03846267f) * u - 0.16678178f) * u - 0.22033819f) * u + 0.71571920f) +
        psi1 * (((((((0.00965965f * u + 0.01757345f) * u + 0.00479849f) * u + 0.00416449f) * u + 0.01701280f) * u - 0.02059163f) * u - 0.06054527f) * u - 0.03023786f) +
        psi2 * (((((((-0.00169112f * u - 0.00357381f) * u - 0.00048451f) * u + 0.00354215f) * u + 0.00545021f) * u + 0.00759406f) * u + 0.00597466f) * u + 0.00168395f) +
        psi3 * (((((((-0.00365710f * u - 0.00572067f) * u + 0.00123090f) * u + 0.00489060f) * u + 0.00042803f) * u - 0.00198887f) * u - 0.00098219f) * u - 0.00015630f) +
        psi4 * (((((((-0.00298720f * u - 0.00217998f) * u + 0.00472633f) * u - 0.00198310f) * u - 0.00856529f) * u + 0.01596912f) * u + 0.03361385f) * u - 0.04165097f) +
        psi5 * (((((((-0.00332907f * u - 0.00414190f) * u + 0.00464927f) * u + 0.00539608f) * u - 0.00631771f) * u - 0.00439521f) * u + 0.00657231f) * u + 0.00472108f) +
        psi6 * (((((((0.00130095f * u + 0.00147515f) * u - 0.00111884f) * u - 0.00076897f) * u + 0.00083759f) * u - 0.00073887f) * u - 0.00158555f) * u - 0.00053474f) +
        psi7 * (((((((-0.00076399f * u - 0.00108608f) * u - 0.00037474f) * u - 0.00169136f) * u - 0.00037214f) * u + 0.00972886f) * u + 0.01443313f) * u - 0.02223085f) +
        psi8 * (((((((0.00099095f * u + 0.00103603f) * u - 0.00142070f) * u - 0.00297294f) * u - 0.00292498f) * u + 0.00037231f) * u + 0.00413316f) * u + 0.00234182f));
    const float yg = std::max(0.0f, (((((((-0.00814489f * u - 0.00757793f) * u + 0.03187397f) * u + 0.06536942f) * u + 0.01016797f) * u - 0.17417448f) * u - 0.26469188f) * u + 0.59268646f) +
        psi1 * (((((((-0.00984090f * u - 0.01871724f) * u + 0.00406505f) * u + 0.03634636f) * u + 0.03698980f) * u - 0.00819811f) * u - 0.04582823f) * u - 0.02404551f) +
        psi2 * (((((((0.00048586f * u - 0.00093063f) * u - 0.00516297f) * u - 0.00394566f) * u + 0.00350340f) * u + 0.00683187f) * u + 0.00409254f) * u + 0.00096584f) +
        psi3 * (((((((0.00037518f * u + 0.00072506f) * u + 0.00020552f) * u - 0.00064431f) * u - 0.00112037f) * u - 0.00095168f) * u - 0.00037879f) * u - 0.00004813f) +
        psi4 * (((((((0.00134805f * u + 0.00076766f) * u - 0.00144874f) * u - 0.01289099f) * u - 0.03101553f) * u + 0.02571768f) * u + 0.09506824f) * u - 0.07905034f) +
        psi5 * (((((((0.00379479f * u + 0.00367654f) * u - 0.00309572f) * u - 0.00332549f) * u - 0.00969148f) * u - 0.00846565f) * u + 0.00997758f) * u + 0.00909927f) +
        psi6 * (((((((-0.00051705f * u + 0.00000979f) * u + 0.00195142f) * u + 0.00164781f) * u - 0.00035947f) * u - 0.00160578f) * u - 0.00161443f) * u - 0.00059247f) +
        psi7 * (((((((0.00204295f * u + 0.00389572f) * u - 0.00358653f) * u - 0.01337606f) * u - 0.00661139f) * u + 0.01644946f) * u + 0.02620541f) * u - 0.02554234f) +
        psi8 * (((((((0.00053729f * u + 0.00359835f) * u + 0.00300066f) * u - 0.00540657f) * u - 0.00791356f) * u + 0.00000810f) * u + 0.00478564f) * u + 0.00221228f));
    const float yb = std::max(0.0f, (((((((-0.02221550f * u - 0.04768006f) * u + 0.00118422f) * u + 0.11218108f) * u + 0.12131536f) * u - 0.13989892f) * u - 0.33271569f) * u + 0.47950475f) +
        psi1 * (((((((-0.00122047f * u - 0.00530927f) * u - 0.01514134f) * u - 0.00533807f) * u + 0.03102029f) * u + 0.02193219f) * u - 0.01930583f) * u - 0.01591511f) +
        psi2 * (((((((0.00826254f * u + 0.01049977f) * u - 0.00943882f) * u - 0.01607751f) * u - 0.00095768f) * u + 0.00541077f) * u + 0.00240510f) * u + 0.00043199f) +
        psi3 * (((((((-0.00130396f * u - 0.00335476f) * u + 0.00020353f) * u + 0.00486780f) * u + 0.00175265f) * u - 0.00161295f) * u - 0.00071426f) * u + 0.00003294f) +
        psi4 * (((((((0.00273087f * u + 0.00449770f) * u + 0.01614515f) * u + 0.00483748f) * u - 0.06653021f) * u - 0.02215303f) * u + 0.10264200f) * u - 0.04174539f) +
        psi5 * (((((((-0.00205366f * u - 0.00469822f) * u + 0.00519656f) * u + 0.01541896f) * u - 0.00273352f) * u - 0.01554144f) * u - 0.00053596f) * u + 0.00468482f) +
        psi6 * (((((((-0.00228885f * u - 0.00104542f) * u + 0.00379753f) * u + 0.00119199f) * u - 0.00171870f) * u + 0.00004439f) * u + 0.00023198f) * u - 0.00016314f) +
        psi7 * (((((((0.00211607f * u + 0.00617710f) * u + 0.00140187f) * u - 0.01362596f) * u - 0.01329699f) * u + 0.00905164f) * u + 0.01873841f) * u - 0.01049869f) +
        psi8 * (((((((0.00046298f * u + 0.00120835f) * u + 0.00141263f) * u + 0.00011154f) * u - 0.00257810f) * u - 0.00218193f) * u + 0.00076944f) * u + 0.00093166f));
    const std::array<float, 3> lin = {yr * yr, yg * yg, yb * yb};
    return colorfulness > 0.0f ? detail::applyColorfulness(lin, colorfulness) : lin;
}

// Computes a human skin tone in gamma-encoded sRGB [0.0, 1.0].
//   cm: Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5])
//   bm: Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin)
//   ch: Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1])
//   colorfulness: 2D display look in [0.0, 1.0] (0.0 = physically accurate, 1.0 (default) = full look for flat 2D UI swatches: more colorful light tones, more lightness contrast)
inline std::array<float, 3> skinTone(
    float cm,
    float bm,
    float ch,
    float colorfulness = 1.0f
) noexcept {
    const std::array<float, 3> lin = skinToneLinearRgb(cm, bm, ch, colorfulness);
    return {
        detail::linearToSRGB(lin[0]),
        detail::linearToSRGB(lin[1]),
        detail::linearToSRGB(lin[2])
    };
}
}  // namespace hueman

#endif  // HUEMAN_HPP_
