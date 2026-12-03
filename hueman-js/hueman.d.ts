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

/**
 * Computes a human skin tone in linear sRGB.
 *
 * @param cm Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5]).
 * @param bm Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin).
 * @param ch Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1]).
 * @param colorfulness 2D display look in [0.0, 1.0] (0.0 = physically accurate; default: 1.0 = full look).
 * @param out Optional 3-element destination array or Float32Array.
 * @returns Linear sRGB triplet `[r, g, b]`.
 */
export function skinToneLinearRgb<T extends number[] | Float32Array = [number, number, number]>(
    cm: number,
    bm: number,
    ch: number,
    colorfulness?: number,
    out?: T
): T;

/**
 * Computes a human skin tone in gamma-encoded sRGB `[0.0, 1.0]`.
 *
 * @param cm Epidermal melanin in [0.0, 1.0] (remapped internally to volume fraction [0.0, 0.5]).
 * @param bm Melanin type blend in [0.0, 1.0] (1.0 = eumelanin, 0.0 = pheomelanin).
 * @param ch Dermal hemoglobin in [0.0, 1.0] (remapped internally to volume fraction [0.001, 0.1]).
 * @param colorfulness 2D display look in [0.0, 1.0] (0.0 = physically accurate; default: 1.0 = full look).
 * @param out Optional 3-element destination array or Float32Array.
 * @returns Gamma-encoded sRGB triplet `[r, g, b]`.
 */
export function skinTone<T extends number[] | Float32Array = [number, number, number]>(
    cm: number,
    bm: number,
    ch: number,
    colorfulness?: number,
    out?: T
): T;
