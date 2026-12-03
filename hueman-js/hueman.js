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

// Closed-form human skin tone approximation of Donner & Jensen (2006) "A Spectral BSSRDF for Shading Human Skin" - balanced preset (standard Horner, 9x8 = 72 floats/channel, max sRGB error < 0.75/255 vs. the exact model at colorfulness 0).

function applyColorfulness(out, colorfulness) {
    const c = colorfulness < 0.0 ? 0.0 : (colorfulness > 1.0 ? 1.0 : colorfulness);
    const r = out[0], g0 = out[1], b = out[2];
    let l = Math.cbrt(Math.max(0.4122214708 * r + 0.5363325363 * g0 + 0.0514459929 * b, 0.0));
    let m = Math.cbrt(Math.max(0.2119034982 * r + 0.6806995451 * g0 + 0.1073969566 * b, 0.0));
    let s = Math.cbrt(Math.max(0.0883024619 * r + 0.2817188376 * g0 + 0.6299787005 * b, 0.0));
    let L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    let A = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    let B = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;
    let t = Math.min(Math.max((L - 0.4500000000) * 2.8571428571, 0.0), 1.0);
    let wt = t * t * (3.0 - 2.0 * t);
    let g = 1.0 + c * (0.4500000000 * wt);
    let h = c * (-0.0698131701 - 0.1396263402 * wt);
    let cs = Math.cos(h);
    let sn = Math.sin(h);
    let A2 = g * (A * cs - B * sn);
    let B2 = g * (A * sn + B * cs);
    let d = L - 0.5800000000;
    let dn = Math.min(d, 0.0);
    let L2 = Math.max(L + c * (0.3500000000 * d - 1.6000000000 * dn * dn), 0.0);
    l = 0.9999999985 * L2 + 0.3963377922 * A2 + 0.2158037581 * B2;
    m = 1.0000000089 * L2 - 0.1055613423 * A2 - 0.0638541748 * B2;
    s = 1.0000000547 * L2 - 0.0894841821 * A2 - 1.2914855379 * B2;
    l = l * l * l;
    m = m * m * m;
    s = s * s * s;
    out[0] = Math.max(4.0767416613 * l - 3.3077115904 * m + 0.2309699287 * s, 0.0);
    out[1] = Math.max(-1.2684380041 * l + 2.6097574007 * m - 0.3413193963 * s, 0.0);
    out[2] = Math.max(-0.0041960865 * l - 0.7034186145 * m + 1.7076147009 * s, 0.0);
}

function linearToSRGB(c) {
    const clamped = c < 0.0 ? 0.0 : (c > 1.0 ? 1.0 : c);
    return clamped <= 0.0031308
        ? 12.92 * clamped
        : Math.min(1.0, 1.055 * Math.pow(clamped, 1.0 / 2.4) - 0.055);
}

/**
 * Computes a human skin tone in linear sRGB.
 *
 * @param {number} cm Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5]).
 * @param {number} bm Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin).
 * @param {number} ch Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1]).
 * @param {number} [colorfulness=1.0] 2D display look in [0.0, 1.0]: 0.0 is physically accurate,
 *   1.0 is the full look for flat 2D UI swatches.
 * @param {number[] | Float32Array} [out] Optional 3-element destination array.
 * @returns {number[] | Float32Array} Linear sRGB triplet `[r, g, b]`.
 */
export function skinToneLinearRgb(cm, bm, ch, colorfulness = 1.0, out = [0.0, 0.0, 0.0]) {
    const sm = Math.sqrt(Math.min(Math.max(cm, 0.0), 1.0) * 0.5);
    const sh = Math.sqrt(0.001 + Math.min(Math.max(ch, 0.0), 1.0) * 0.099);
    const u = (3.27279221 * sm) / (sm + 0.45) - 1.0;
    const v = 2.0 * Math.min(Math.max(bm, 0.0), 1.0) - 1.0;
    const w = (3.87332546 * sh) / (sh + 0.12) - 1.80782920;
    const v2 = v * v, v3 = v2 * v, w2 = w * w;
    const psi1 = v;
    const psi2 = v2;
    const psi3 = v3;
    const psi4 = w;
    const psi5 = v * w;
    const psi6 = v2 * w;
    const psi7 = w2;
    const psi8 = v * w2;
    const yr = Math.max(0.0, (((((((0.01236721 * u + 0.02381056) * u + 0.00705475) * u - 0.00593882) * u - 0.03846267) * u - 0.16678178) * u - 0.22033819) * u + 0.71571920) +
        psi1 * (((((((0.00965965 * u + 0.01757345) * u + 0.00479849) * u + 0.00416449) * u + 0.01701280) * u - 0.02059163) * u - 0.06054527) * u - 0.03023786) +
        psi2 * (((((((-0.00169112 * u - 0.00357381) * u - 0.00048451) * u + 0.00354215) * u + 0.00545021) * u + 0.00759406) * u + 0.00597466) * u + 0.00168395) +
        psi3 * (((((((-0.00365710 * u - 0.00572067) * u + 0.00123090) * u + 0.00489060) * u + 0.00042803) * u - 0.00198887) * u - 0.00098219) * u - 0.00015630) +
        psi4 * (((((((-0.00298720 * u - 0.00217998) * u + 0.00472633) * u - 0.00198310) * u - 0.00856529) * u + 0.01596912) * u + 0.03361385) * u - 0.04165097) +
        psi5 * (((((((-0.00332907 * u - 0.00414190) * u + 0.00464927) * u + 0.00539608) * u - 0.00631771) * u - 0.00439521) * u + 0.00657231) * u + 0.00472108) +
        psi6 * (((((((0.00130095 * u + 0.00147515) * u - 0.00111884) * u - 0.00076897) * u + 0.00083759) * u - 0.00073887) * u - 0.00158555) * u - 0.00053474) +
        psi7 * (((((((-0.00076399 * u - 0.00108608) * u - 0.00037474) * u - 0.00169136) * u - 0.00037214) * u + 0.00972886) * u + 0.01443313) * u - 0.02223085) +
        psi8 * (((((((0.00099095 * u + 0.00103603) * u - 0.00142070) * u - 0.00297294) * u - 0.00292498) * u + 0.00037231) * u + 0.00413316) * u + 0.00234182));
    const yg = Math.max(0.0, (((((((-0.00814489 * u - 0.00757793) * u + 0.03187397) * u + 0.06536942) * u + 0.01016797) * u - 0.17417448) * u - 0.26469188) * u + 0.59268646) +
        psi1 * (((((((-0.00984090 * u - 0.01871724) * u + 0.00406505) * u + 0.03634636) * u + 0.03698980) * u - 0.00819811) * u - 0.04582823) * u - 0.02404551) +
        psi2 * (((((((0.00048586 * u - 0.00093063) * u - 0.00516297) * u - 0.00394566) * u + 0.00350340) * u + 0.00683187) * u + 0.00409254) * u + 0.00096584) +
        psi3 * (((((((0.00037518 * u + 0.00072506) * u + 0.00020552) * u - 0.00064431) * u - 0.00112037) * u - 0.00095168) * u - 0.00037879) * u - 0.00004813) +
        psi4 * (((((((0.00134805 * u + 0.00076766) * u - 0.00144874) * u - 0.01289099) * u - 0.03101553) * u + 0.02571768) * u + 0.09506824) * u - 0.07905034) +
        psi5 * (((((((0.00379479 * u + 0.00367654) * u - 0.00309572) * u - 0.00332549) * u - 0.00969148) * u - 0.00846565) * u + 0.00997758) * u + 0.00909927) +
        psi6 * (((((((-0.00051705 * u + 0.00000979) * u + 0.00195142) * u + 0.00164781) * u - 0.00035947) * u - 0.00160578) * u - 0.00161443) * u - 0.00059247) +
        psi7 * (((((((0.00204295 * u + 0.00389572) * u - 0.00358653) * u - 0.01337606) * u - 0.00661139) * u + 0.01644946) * u + 0.02620541) * u - 0.02554234) +
        psi8 * (((((((0.00053729 * u + 0.00359835) * u + 0.00300066) * u - 0.00540657) * u - 0.00791356) * u + 0.00000810) * u + 0.00478564) * u + 0.00221228));
    const yb = Math.max(0.0, (((((((-0.02221550 * u - 0.04768006) * u + 0.00118422) * u + 0.11218108) * u + 0.12131536) * u - 0.13989892) * u - 0.33271569) * u + 0.47950475) +
        psi1 * (((((((-0.00122047 * u - 0.00530927) * u - 0.01514134) * u - 0.00533807) * u + 0.03102029) * u + 0.02193219) * u - 0.01930583) * u - 0.01591511) +
        psi2 * (((((((0.00826254 * u + 0.01049977) * u - 0.00943882) * u - 0.01607751) * u - 0.00095768) * u + 0.00541077) * u + 0.00240510) * u + 0.00043199) +
        psi3 * (((((((-0.00130396 * u - 0.00335476) * u + 0.00020353) * u + 0.00486780) * u + 0.00175265) * u - 0.00161295) * u - 0.00071426) * u + 0.00003294) +
        psi4 * (((((((0.00273087 * u + 0.00449770) * u + 0.01614515) * u + 0.00483748) * u - 0.06653021) * u - 0.02215303) * u + 0.10264200) * u - 0.04174539) +
        psi5 * (((((((-0.00205366 * u - 0.00469822) * u + 0.00519656) * u + 0.01541896) * u - 0.00273352) * u - 0.01554144) * u - 0.00053596) * u + 0.00468482) +
        psi6 * (((((((-0.00228885 * u - 0.00104542) * u + 0.00379753) * u + 0.00119199) * u - 0.00171870) * u + 0.00004439) * u + 0.00023198) * u - 0.00016314) +
        psi7 * (((((((0.00211607 * u + 0.00617710) * u + 0.00140187) * u - 0.01362596) * u - 0.01329699) * u + 0.00905164) * u + 0.01873841) * u - 0.01049869) +
        psi8 * (((((((0.00046298 * u + 0.00120835) * u + 0.00141263) * u + 0.00011154) * u - 0.00257810) * u - 0.00218193) * u + 0.00076944) * u + 0.00093166));
    out[0] = yr * yr;
    out[1] = yg * yg;
    out[2] = yb * yb;
    if (colorfulness > 0.0) applyColorfulness(out, colorfulness);
    return out;
}

/**
 * Computes a human skin tone in gamma-encoded sRGB `[0.0, 1.0]`.
 *
 * @param {number} cm Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5]).
 * @param {number} bm Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin).
 * @param {number} ch Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1]).
 * @param {number} [colorfulness=1.0] 2D display look in [0.0, 1.0]: 0.0 is physically accurate,
 *   1.0 is the full look for flat 2D UI swatches.
 * @param {number[] | Float32Array} [out] Optional 3-element destination array.
 * @returns {number[] | Float32Array} Gamma-encoded sRGB triplet `[r, g, b]`.
 */
export function skinTone(cm, bm, ch, colorfulness = 1.0, out = [0.0, 0.0, 0.0]) {
    skinToneLinearRgb(cm, bm, ch, colorfulness, out);
    out[0] = linearToSRGB(out[0]);
    out[1] = linearToSRGB(out[1]);
    out[2] = linearToSRGB(out[2]);
    return out;
}
