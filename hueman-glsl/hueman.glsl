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
//
// Parameters:
//   cm: Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5])
//   bm: Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin)
//   ch: Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1])
//   colorfulness: 2D display look in [0.0, 1.0] (0.0 = physically accurate, 1.0 (default) = full look for flat 2D UI swatches: more colorful light tones, more lightness contrast)

vec3 huemanApplyColorfulness(vec3 rgb, float c) {
    c = clamp(c, 0.0, 1.0);
    vec3 q = pow(max(vec3(dot(vec3(0.4122214708, 0.5363325363, 0.0514459929), rgb),
                          dot(vec3(0.2119034982, 0.6806995451, 0.1073969566), rgb),
                          dot(vec3(0.0883024619, 0.2817188376, 0.6299787005), rgb)), vec3(0.0)), vec3(1.0 / 3.0));
    float L = dot(vec3(0.2104542553, 0.7936177850, -0.0040720468), q);
    float A = dot(vec3(1.9779984951, -2.4285922050, 0.4505937099), q);
    float B = dot(vec3(0.0259040371, 0.7827717662, -0.8086757660), q);
    float t = clamp((L - 0.4500000000) * 2.8571428571, 0.0, 1.0);
    float wt = t * t * (3.0 - 2.0 * t);
    float g = 1.0 + c * (0.4500000000 * wt);
    float h = c * (-0.0698131701 - 0.1396263402 * wt);
    float cs = cos(h), sn = sin(h);
    float A2 = g * (A * cs - B * sn);
    float B2 = g * (A * sn + B * cs);
    float d = L - 0.5800000000;
    float dn = min(d, 0.0);
    float L2 = max(L + c * (0.3500000000 * d - 1.6000000000 * dn * dn), 0.0);
    vec3 lab = vec3(L2, A2, B2);
    q = vec3(dot(vec3(0.9999999985, 0.3963377922, 0.2158037581), lab),
             dot(vec3(1.0000000089, -0.1055613423, -0.0638541748), lab),
             dot(vec3(1.0000000547, -0.0894841821, -1.2914855379), lab));
    q = q * q * q;
    return max(vec3(dot(vec3(4.0767416613, -3.3077115904, 0.2309699287), q),
                    dot(vec3(-1.2684380041, 2.6097574007, -0.3413193963), q),
                    dot(vec3(-0.0041960865, -0.7034186145, 1.7076147009), q)), vec3(0.0));
}

vec3 skinToneLinearRgb(float cm, float bm, float ch, float colorfulness) {
    float sm = sqrt(clamp(cm, 0.0, 1.0) * 0.5);
    float sh = sqrt(0.001 + clamp(ch, 0.0, 1.0) * 0.099);
    float u = (3.27279221 * sm) / (sm + 0.45) - 1.0;
    float v = 2.0 * clamp(bm, 0.0, 1.0) - 1.0;
    float w = (3.87332546 * sh) / (sh + 0.12) - 1.80782920;
    float v2 = v * v, v3 = v2 * v, w2 = w * w;
    float psi1 = v;
    float psi2 = v2;
    float psi3 = v3;
    float psi4 = w;
    float psi5 = v * w;
    float psi6 = v2 * w;
    float psi7 = w2;
    float psi8 = v * w2;
    vec3 y = (((((((vec3(0.01236721, -0.00814489, -0.02221550) * u + vec3(0.02381056, -0.00757793, -0.04768006)) * u + vec3(0.00705475, 0.03187397, 0.00118422)) * u + vec3(-0.00593882, 0.06536942, 0.11218108)) * u + vec3(-0.03846267, 0.01016797, 0.12131536)) * u + vec3(-0.16678178, -0.17417448, -0.13989892)) * u + vec3(-0.22033819, -0.26469188, -0.33271569)) * u + vec3(0.71571920, 0.59268646, 0.47950475));
    y += psi1 * (((((((vec3(0.00965965, -0.00984090, -0.00122047) * u + vec3(0.01757345, -0.01871724, -0.00530927)) * u + vec3(0.00479849, 0.00406505, -0.01514134)) * u + vec3(0.00416449, 0.03634636, -0.00533807)) * u + vec3(0.01701280, 0.03698980, 0.03102029)) * u + vec3(-0.02059163, -0.00819811, 0.02193219)) * u + vec3(-0.06054527, -0.04582823, -0.01930583)) * u + vec3(-0.03023786, -0.02404551, -0.01591511));
    y += psi2 * (((((((vec3(-0.00169112, 0.00048586, 0.00826254) * u + vec3(-0.00357381, -0.00093063, 0.01049977)) * u + vec3(-0.00048451, -0.00516297, -0.00943882)) * u + vec3(0.00354215, -0.00394566, -0.01607751)) * u + vec3(0.00545021, 0.00350340, -0.00095768)) * u + vec3(0.00759406, 0.00683187, 0.00541077)) * u + vec3(0.00597466, 0.00409254, 0.00240510)) * u + vec3(0.00168395, 0.00096584, 0.00043199));
    y += psi3 * (((((((vec3(-0.00365710, 0.00037518, -0.00130396) * u + vec3(-0.00572067, 0.00072506, -0.00335476)) * u + vec3(0.00123090, 0.00020552, 0.00020353)) * u + vec3(0.00489060, -0.00064431, 0.00486780)) * u + vec3(0.00042803, -0.00112037, 0.00175265)) * u + vec3(-0.00198887, -0.00095168, -0.00161295)) * u + vec3(-0.00098219, -0.00037879, -0.00071426)) * u + vec3(-0.00015630, -0.00004813, 0.00003294));
    y += psi4 * (((((((vec3(-0.00298720, 0.00134805, 0.00273087) * u + vec3(-0.00217998, 0.00076766, 0.00449770)) * u + vec3(0.00472633, -0.00144874, 0.01614515)) * u + vec3(-0.00198310, -0.01289099, 0.00483748)) * u + vec3(-0.00856529, -0.03101553, -0.06653021)) * u + vec3(0.01596912, 0.02571768, -0.02215303)) * u + vec3(0.03361385, 0.09506824, 0.10264200)) * u + vec3(-0.04165097, -0.07905034, -0.04174539));
    y += psi5 * (((((((vec3(-0.00332907, 0.00379479, -0.00205366) * u + vec3(-0.00414190, 0.00367654, -0.00469822)) * u + vec3(0.00464927, -0.00309572, 0.00519656)) * u + vec3(0.00539608, -0.00332549, 0.01541896)) * u + vec3(-0.00631771, -0.00969148, -0.00273352)) * u + vec3(-0.00439521, -0.00846565, -0.01554144)) * u + vec3(0.00657231, 0.00997758, -0.00053596)) * u + vec3(0.00472108, 0.00909927, 0.00468482));
    y += psi6 * (((((((vec3(0.00130095, -0.00051705, -0.00228885) * u + vec3(0.00147515, 0.00000979, -0.00104542)) * u + vec3(-0.00111884, 0.00195142, 0.00379753)) * u + vec3(-0.00076897, 0.00164781, 0.00119199)) * u + vec3(0.00083759, -0.00035947, -0.00171870)) * u + vec3(-0.00073887, -0.00160578, 0.00004439)) * u + vec3(-0.00158555, -0.00161443, 0.00023198)) * u + vec3(-0.00053474, -0.00059247, -0.00016314));
    y += psi7 * (((((((vec3(-0.00076399, 0.00204295, 0.00211607) * u + vec3(-0.00108608, 0.00389572, 0.00617710)) * u + vec3(-0.00037474, -0.00358653, 0.00140187)) * u + vec3(-0.00169136, -0.01337606, -0.01362596)) * u + vec3(-0.00037214, -0.00661139, -0.01329699)) * u + vec3(0.00972886, 0.01644946, 0.00905164)) * u + vec3(0.01443313, 0.02620541, 0.01873841)) * u + vec3(-0.02223085, -0.02554234, -0.01049869));
    y += psi8 * (((((((vec3(0.00099095, 0.00053729, 0.00046298) * u + vec3(0.00103603, 0.00359835, 0.00120835)) * u + vec3(-0.00142070, 0.00300066, 0.00141263)) * u + vec3(-0.00297294, -0.00540657, 0.00011154)) * u + vec3(-0.00292498, -0.00791356, -0.00257810)) * u + vec3(0.00037231, 0.00000810, -0.00218193)) * u + vec3(0.00413316, 0.00478564, 0.00076944)) * u + vec3(0.00234182, 0.00221228, 0.00093166));
    y = max(y, vec3(0.0));
    vec3 lin = y * y;
    return colorfulness > 0.0 ? huemanApplyColorfulness(lin, colorfulness) : lin;
}

vec3 skinToneLinearRgb(float cm, float bm, float ch) {
    return skinToneLinearRgb(cm, bm, ch, 1.0);
}

vec3 skinTone(float cm, float bm, float ch, float colorfulness) {
    vec3 lin = clamp(skinToneLinearRgb(cm, bm, ch, colorfulness), 0.0, 1.0);
    vec3 lo = 12.92 * lin;
    vec3 hi = 1.055 * pow(max(lin, vec3(1e-12)), vec3(1.0 / 2.4)) - 0.055;
    return clamp(mix(hi, lo, lessThanEqual(lin, vec3(0.0031308))), 0.0, 1.0);
}

vec3 skinTone(float cm, float bm, float ch) {
    return skinTone(cm, bm, ch, 1.0);
}
