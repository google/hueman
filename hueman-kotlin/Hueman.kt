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

@file:Suppress("NOTHING_TO_INLINE")

package com.google.android.hueman

import kotlin.jvm.JvmOverloads
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

// Closed-form human skin tone approximation of Donner & Jensen (2006) "A Spectral BSSRDF for Shading Human Skin" - balanced preset (standard Horner, 9x8 = 72 floats/channel, max sRGB error < 0.75/255 vs. the exact model at colorfulness 0).

private inline fun linearToSRGB(c: Float): Float {
    val clamped = min(max(c, 0.0f), 1.0f)
    return if (clamped <= 0.0031308f) {
        12.92f * clamped
    } else {
        min(1.0f, 1.055f * clamped.pow(1.0f / 2.4f) - 0.055f)
    }
}

/**
 * Fast, approximate cube root (max error vs. cbrt: 5.9604645E-7 in -1..1), from androidx
 * compose ui-util MathHelpers.kt (`androidx.compose.ui.util.fastCbrt`).
 */
private fun fastCbrt(x: Float): Float {
    val v = x.toRawBits().toLong() and 0x1ffffffffL
    var estimate = Float.fromBits(0x2a510554 + (v / 3).toInt())
    // 2 rounds of the Newton-Raphson method to improve accuracy
    estimate -= (estimate - x / (estimate * estimate)) * (1.0f / 3.0f)
    estimate -= (estimate - x / (estimate * estimate)) * (1.0f / 3.0f)
    return estimate
}

private fun applyColorfulness(out: FloatArray, colorfulness: Float) {
    val c = min(max(colorfulness, 0.0f), 1.0f)
    val r = out[0]
    val g0 = out[1]
    val b = out[2]
    var l = fastCbrt(max(0.4122214708f * r + 0.5363325363f * g0 + 0.0514459929f * b, 0.0f))
    var m = fastCbrt(max(0.2119034982f * r + 0.6806995451f * g0 + 0.1073969566f * b, 0.0f))
    var s = fastCbrt(max(0.0883024619f * r + 0.2817188376f * g0 + 0.6299787005f * b, 0.0f))
    val L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s
    val A = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s
    val B = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s
    val t = min(max((L - 0.4500000000f) * 2.8571428571f, 0.0f), 1.0f)
    val wt = t * t * (3.0f - 2.0f * t)
    val g = 1.0f + c * (0.4500000000f * wt)
    val h = c * (-0.0698131701f - 0.1396263402f * wt)
    val h2 = h * h
    val cs = 1.0f - h2 * (0.5f - h2 * 0.0416666667f)
    val sn = h * (1.0f - h2 * (0.1666666667f - h2 * 0.0083333333f))
    val A2 = g * (A * cs - B * sn)
    val B2 = g * (A * sn + B * cs)
    val d = L - 0.5800000000f
    val dn = min(d, 0.0f)
    val L2 = max(L + c * (0.3500000000f * d - 1.6000000000f * dn * dn), 0.0f)
    l = L2 + 0.3963377922f * A2 + 0.2158037581f * B2
    m = L2 - 0.1055613423f * A2 - 0.0638541748f * B2
    s = L2 - 0.0894841821f * A2 - 1.2914855379f * B2
    l = l * l * l
    m = m * m * m
    s = s * s * s
    out[0] = max(4.0767416613f * l - 3.3077115904f * m + 0.2309699287f * s, 0.0f)
    out[1] = max(-1.2684380041f * l + 2.6097574007f * m - 0.3413193963f * s, 0.0f)
    out[2] = max(-0.0041960865f * l - 0.7034186145f * m + 1.7076147009f * s, 0.0f)
}

/**
 * Computes a human skin tone in linear sRGB.
 *
 * @param cm Epidermal melanin in `[0.0, 1.0]` (remapped internally to volume fraction `[0.0, 0.5]`).
 * @param bm Melanin type blend in `[0.0, 1.0]` (`1.0` = eumelanin, `0.0` = pheomelanin).
 * @param ch Dermal hemoglobin in `[0.0, 1.0]` (remapped internally to volume fraction `[0.001, 0.1]`).
 * @param colorfulness 2D display look in `[0.0, 1.0]`: `0.0f` is physically accurate,
 *   `1.0f` (default) is the full look for flat 2D UI swatches.
 * @param out Optional 3-element destination array to avoid allocation.
 */
@JvmOverloads
fun skinToneLinearRgb(
    cm: Float,
    bm: Float,
    ch: Float,
    colorfulness: Float = 1.0f,
    out: FloatArray = FloatArray(3)
): FloatArray {
    val sm = sqrt(min(max(cm, 0.0f), 1.0f) * 0.5f)
    val sh = sqrt(0.001f + min(max(ch, 0.0f), 1.0f) * 0.099f)
    val u = (3.27279221f * sm) / (sm + 0.45f) - 1.0f
    val v = 2.0f * min(max(bm, 0.0f), 1.0f) - 1.0f
    val w = (3.87332546f * sh) / (sh + 0.12f) - 1.80782920f
    val v2 = v * v
    val v3 = v2 * v
    val w2 = w * w
    val psi1 = v
    val psi2 = v2
    val psi3 = v3
    val psi4 = w
    val psi5 = v * w
    val psi6 = v2 * w
    val psi7 = w2
    val psi8 = v * w2
    val yr = max(0.0f, (((((((0.01236721f * u + 0.02381056f) * u + 0.00705475f) * u - 0.00593882f) * u - 0.03846267f) * u - 0.16678178f) * u - 0.22033819f) * u + 0.71571920f) +
        psi1 * (((((((0.00965965f * u + 0.01757345f) * u + 0.00479849f) * u + 0.00416449f) * u + 0.01701280f) * u - 0.02059163f) * u - 0.06054527f) * u - 0.03023786f) +
        psi2 * (((((((-0.00169112f * u - 0.00357381f) * u - 0.00048451f) * u + 0.00354215f) * u + 0.00545021f) * u + 0.00759406f) * u + 0.00597466f) * u + 0.00168395f) +
        psi3 * (((((((-0.00365710f * u - 0.00572067f) * u + 0.00123090f) * u + 0.00489060f) * u + 0.00042803f) * u - 0.00198887f) * u - 0.00098219f) * u - 0.00015630f) +
        psi4 * (((((((-0.00298720f * u - 0.00217998f) * u + 0.00472633f) * u - 0.00198310f) * u - 0.00856529f) * u + 0.01596912f) * u + 0.03361385f) * u - 0.04165097f) +
        psi5 * (((((((-0.00332907f * u - 0.00414190f) * u + 0.00464927f) * u + 0.00539608f) * u - 0.00631771f) * u - 0.00439521f) * u + 0.00657231f) * u + 0.00472108f) +
        psi6 * (((((((0.00130095f * u + 0.00147515f) * u - 0.00111884f) * u - 0.00076897f) * u + 0.00083759f) * u - 0.00073887f) * u - 0.00158555f) * u - 0.00053474f) +
        psi7 * (((((((-0.00076399f * u - 0.00108608f) * u - 0.00037474f) * u - 0.00169136f) * u - 0.00037214f) * u + 0.00972886f) * u + 0.01443313f) * u - 0.02223085f) +
        psi8 * (((((((0.00099095f * u + 0.00103603f) * u - 0.00142070f) * u - 0.00297294f) * u - 0.00292498f) * u + 0.00037231f) * u + 0.00413316f) * u + 0.00234182f))
    val yg = max(0.0f, (((((((-0.00814489f * u - 0.00757793f) * u + 0.03187397f) * u + 0.06536942f) * u + 0.01016797f) * u - 0.17417448f) * u - 0.26469188f) * u + 0.59268646f) +
        psi1 * (((((((-0.00984090f * u - 0.01871724f) * u + 0.00406505f) * u + 0.03634636f) * u + 0.03698980f) * u - 0.00819811f) * u - 0.04582823f) * u - 0.02404551f) +
        psi2 * (((((((0.00048586f * u - 0.00093063f) * u - 0.00516297f) * u - 0.00394566f) * u + 0.00350340f) * u + 0.00683187f) * u + 0.00409254f) * u + 0.00096584f) +
        psi3 * (((((((0.00037518f * u + 0.00072506f) * u + 0.00020552f) * u - 0.00064431f) * u - 0.00112037f) * u - 0.00095168f) * u - 0.00037879f) * u - 0.00004813f) +
        psi4 * (((((((0.00134805f * u + 0.00076766f) * u - 0.00144874f) * u - 0.01289099f) * u - 0.03101553f) * u + 0.02571768f) * u + 0.09506824f) * u - 0.07905034f) +
        psi5 * (((((((0.00379479f * u + 0.00367654f) * u - 0.00309572f) * u - 0.00332549f) * u - 0.00969148f) * u - 0.00846565f) * u + 0.00997758f) * u + 0.00909927f) +
        psi6 * (((((((-0.00051705f * u + 0.00000979f) * u + 0.00195142f) * u + 0.00164781f) * u - 0.00035947f) * u - 0.00160578f) * u - 0.00161443f) * u - 0.00059247f) +
        psi7 * (((((((0.00204295f * u + 0.00389572f) * u - 0.00358653f) * u - 0.01337606f) * u - 0.00661139f) * u + 0.01644946f) * u + 0.02620541f) * u - 0.02554234f) +
        psi8 * (((((((0.00053729f * u + 0.00359835f) * u + 0.00300066f) * u - 0.00540657f) * u - 0.00791356f) * u + 0.00000810f) * u + 0.00478564f) * u + 0.00221228f))
    val yb = max(0.0f, (((((((-0.02221550f * u - 0.04768006f) * u + 0.00118422f) * u + 0.11218108f) * u + 0.12131536f) * u - 0.13989892f) * u - 0.33271569f) * u + 0.47950475f) +
        psi1 * (((((((-0.00122047f * u - 0.00530927f) * u - 0.01514134f) * u - 0.00533807f) * u + 0.03102029f) * u + 0.02193219f) * u - 0.01930583f) * u - 0.01591511f) +
        psi2 * (((((((0.00826254f * u + 0.01049977f) * u - 0.00943882f) * u - 0.01607751f) * u - 0.00095768f) * u + 0.00541077f) * u + 0.00240510f) * u + 0.00043199f) +
        psi3 * (((((((-0.00130396f * u - 0.00335476f) * u + 0.00020353f) * u + 0.00486780f) * u + 0.00175265f) * u - 0.00161295f) * u - 0.00071426f) * u + 0.00003294f) +
        psi4 * (((((((0.00273087f * u + 0.00449770f) * u + 0.01614515f) * u + 0.00483748f) * u - 0.06653021f) * u - 0.02215303f) * u + 0.10264200f) * u - 0.04174539f) +
        psi5 * (((((((-0.00205366f * u - 0.00469822f) * u + 0.00519656f) * u + 0.01541896f) * u - 0.00273352f) * u - 0.01554144f) * u - 0.00053596f) * u + 0.00468482f) +
        psi6 * (((((((-0.00228885f * u - 0.00104542f) * u + 0.00379753f) * u + 0.00119199f) * u - 0.00171870f) * u + 0.00004439f) * u + 0.00023198f) * u - 0.00016314f) +
        psi7 * (((((((0.00211607f * u + 0.00617710f) * u + 0.00140187f) * u - 0.01362596f) * u - 0.01329699f) * u + 0.00905164f) * u + 0.01873841f) * u - 0.01049869f) +
        psi8 * (((((((0.00046298f * u + 0.00120835f) * u + 0.00141263f) * u + 0.00011154f) * u - 0.00257810f) * u - 0.00218193f) * u + 0.00076944f) * u + 0.00093166f))
    out[0] = yr * yr
    out[1] = yg * yg
    out[2] = yb * yb
    if (colorfulness > 0.0f) applyColorfulness(out, colorfulness)
    return out
}

/**
 * Computes a human skin tone in gamma-encoded sRGB `[0.0, 1.0]`.
 *
 * @param cm Epidermal melanin in `[0.0, 1.0]` (remapped internally to volume fraction `[0.0, 0.5]`).
 * @param bm Melanin type blend in `[0.0, 1.0]` (`1.0` = eumelanin, `0.0` = pheomelanin).
 * @param ch Dermal hemoglobin in `[0.0, 1.0]` (remapped internally to volume fraction `[0.001, 0.1]`).
 * @param colorfulness 2D display look in `[0.0, 1.0]`: `0.0f` is physically accurate,
 *   `1.0f` (default) is the full look for flat 2D UI swatches.
 * @param out Optional 3-element destination array to avoid allocation.
 */
@JvmOverloads
fun skinTone(
    cm: Float,
    bm: Float,
    ch: Float,
    colorfulness: Float = 1.0f,
    out: FloatArray = FloatArray(3)
): FloatArray {
    skinToneLinearRgb(cm, bm, ch, colorfulness, out)
    out[0] = linearToSRGB(out[0])
    out[1] = linearToSRGB(out[1])
    out[2] = linearToSRGB(out[2])
    return out
}
