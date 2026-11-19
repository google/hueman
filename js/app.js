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

import { skinTone, skinToneLinearRgb } from './hueman.js';

const RANGES = {
  cm: { min: 0.001, max: 0.5, step: 0.001 },
  bm: { min: 0.0, max: 1.0, step: 0.01 },
  ch: { min: 0.001, max: 0.1, step: 0.001 },
  colorfulness: { min: 0.0, max: 1.0, step: 0.01 },
};

const state = {
  cm: 0.06,
  bm: 0.7,
  ch: 0.03,
  // 2D display look (0 = physically accurate, 1 = full look for flat UI swatches)
  colorfulness: 1.0,
  plane: 'cm-ch',
  callLang: 'kotlin',
};

const scratchSrgb = new Float32Array(3);
const scratchLin = new Float32Array(3);

const form = document.getElementById('picker-form');
const sliders = {
  cm: document.getElementById('slider-cm'),
  bm: document.getElementById('slider-bm'),
  ch: document.getElementById('slider-ch'),
  colorfulness: document.getElementById('slider-colorfulness'),
};
const outputs = {
  cm: document.getElementById('val-cm'),
  bm: document.getElementById('val-bm'),
  ch: document.getElementById('val-ch'),
  colorfulness: document.getElementById('val-colorfulness'),
};
const strips = {
  cm: document.getElementById('strip-cm'),
  bm: document.getElementById('strip-bm'),
  ch: document.getElementById('strip-ch'),
  colorfulness: document.getElementById('strip-colorfulness'),
};

const presetChips = Array.from(document.querySelectorAll('.preset-chip'));
const planeRadios = Array.from(document.querySelectorAll('input[name="slice-plane"]'));
const langRadios = Array.from(document.querySelectorAll('input[name="call-lang"]'));
const inspectButtons = Array.from(document.querySelectorAll('[data-load-cm]'));

const sliceCanvas = document.getElementById('slice-canvas');
const sliceAxisLabel = document.getElementById('slice-axis-label');
const swatchFlat = document.getElementById('swatch-flat');
const swatchHexOverlay = document.getElementById('swatch-hex-overlay');
const swatchSubOverlay = document.getElementById('swatch-sub-overlay');
const sphereCanvas = document.getElementById('sphere-canvas');
const previewSwatchDot = document.getElementById('preview-swatch-dot');
const previewHexCode = document.getElementById('preview-hex-code');

const readoutHex = document.getElementById('readout-hex');
const readoutRgb = document.getElementById('readout-rgb');
const readoutLinear = document.getElementById('readout-linear');
const liveCallFilename = document.getElementById('live-call-filename');
const liveCallCode = document.getElementById('live-call-code');

const exampleCanvases = Array.from(document.querySelectorAll('canvas[data-sweep]'));

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function quantize(v, { min, max, step }) {
  const clamped = clamp(v, min, max);
  const steps = Math.round((clamped - min) / step);
  const snapped = min + steps * step;
  return Number(clamp(snapped, min, max).toFixed(6));
}

function toHexByte(c01) {
  const n = Math.round(clamp(c01, 0, 1) * 255);
  return n.toString(16).padStart(2, '0').toUpperCase();
}

function formatHex(r, g, b) {
  return `#${toHexByte(r)}${toHexByte(g)}${toHexByte(b)}`;
}

function linearChannelToSrgb(c) {
  const clamped = c < 0.0 ? 0.0 : c > 1.0 ? 1.0 : c;
  return clamped <= 0.0031308
    ? 12.92 * clamped
    : Math.min(1.0, 1.055 * Math.pow(clamped, 1.0 / 2.4) - 0.055);
}

function syncSliderControlProps(key) {
  const input = sliders[key];
  const val = state[key];
  input.value = String(val);
  input.style.setProperty('--attr-min', input.min || '0');
  input.style.setProperty('--attr-max', input.max || '1');
  input.style.setProperty('--control-value', String(val));

  if (key === 'cm') {
    const pct = `${(val * 100).toFixed(1)}%`;
    outputs.cm.textContent = `${val.toFixed(3)} (${pct})`;
    input.setAttribute('aria-valuetext', `${val.toFixed(3)} (${pct} melanin)`);
  } else if (key === 'bm') {
    outputs.bm.textContent = val.toFixed(2);
    const desc = val < 0.35 ? 'pheomelanin-rich' : val > 0.65 ? 'eumelanin-rich' : 'balanced blend';
    input.setAttribute('aria-valuetext', `${val.toFixed(2)} (${desc})`);
  } else if (key === 'ch') {
    const pct = `${(val * 100).toFixed(1)}%`;
    outputs.ch.textContent = `${val.toFixed(3)} (${pct})`;
    input.setAttribute('aria-valuetext', `${val.toFixed(3)} (${pct} hemoglobin)`);
  } else if (key === 'colorfulness') {
    outputs.colorfulness.textContent = val.toFixed(2);
    const desc = val <= 0.0 ? 'physically accurate' : val >= 1.0 ? 'full 2D display look' : 'partial 2D display look';
    input.setAttribute('aria-valuetext', `${val.toFixed(2)} (${desc})`);
  }
}

function populatePresetSwatches() {
  for (const chip of presetChips) {
    const cm = Number(chip.dataset.cm);
    const bm = Number(chip.dataset.bm);
    const ch = Number(chip.dataset.ch);
    skinTone(cm, bm, ch, state.colorfulness, scratchSrgb);
    const swatch = chip.querySelector('.color-swatch');
    if (swatch) {
      swatch.style.backgroundColor = formatHex(scratchSrgb[0], scratchSrgb[1], scratchSrgb[2]);
    }
  }
}

function syncPresetPressedState() {
  for (const chip of presetChips) {
    const matches =
      Math.abs(Number(chip.dataset.cm) - state.cm) < 1e-4 &&
      Math.abs(Number(chip.dataset.bm) - state.bm) < 1e-3 &&
      Math.abs(Number(chip.dataset.ch) - state.ch) < 1e-4;
    chip.setAttribute('aria-pressed', matches ? 'true' : 'false');
  }
}

function renderSliderStrips() {
  const keys = ['cm', 'bm', 'ch', 'colorfulness'];
  for (const key of keys) {
    const canvas = strips[key];
    if (!canvas) continue;
    const width = Math.max(96, Math.min(320, Math.round(canvas.clientWidth || 200)));
    if (canvas.width !== width || canvas.height !== 1) {
      canvas.width = width;
      canvas.height = 1;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) continue;
    const img = ctx.createImageData(width, 1);
    const data = img.data;
    const { min, max } = RANGES[key];

    for (let x = 0; x < width; x++) {
      const t = x / (width - 1);
      const v = min + t * (max - min);
      const cm = key === 'cm' ? v : state.cm;
      const bm = key === 'bm' ? v : state.bm;
      const ch = key === 'ch' ? v : state.ch;
      const col = key === 'colorfulness' ? v : state.colorfulness;
      skinTone(cm, bm, ch, col, scratchSrgb);
      const idx = x * 4;
      data[idx] = Math.round(scratchSrgb[0] * 255);
      data[idx + 1] = Math.round(scratchSrgb[1] * 255);
      data[idx + 2] = Math.round(scratchSrgb[2] * 255);
      data[idx + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
}

function getPlaneAxes(plane) {
  if (plane === 'cm-bm') {
    return { xKey: 'cm', yKey: 'bm', label: 'cm \u00D7 bm (click or drag)' };
  }
  if (plane === 'bm-ch') {
    return { xKey: 'bm', yKey: 'ch', label: 'bm \u00D7 ch (click or drag)' };
  }
  return { xKey: 'cm', yKey: 'ch', label: 'cm \u00D7 ch (click or drag)' };
}

const offscreenSlice = document.createElement('canvas');

function renderSliceCanvas() {
  if (!sliceCanvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = Math.max(180, Math.round(sliceCanvas.clientWidth || 320));
  const cssH = Math.max(140, Math.round(sliceCanvas.clientHeight || 220));
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (sliceCanvas.width !== targetW || sliceCanvas.height !== targetH) {
    sliceCanvas.width = targetW;
    sliceCanvas.height = targetH;
  }

  const gridW = 144;
  const gridH = 104;
  if (offscreenSlice.width !== gridW || offscreenSlice.height !== gridH) {
    offscreenSlice.width = gridW;
    offscreenSlice.height = gridH;
  }

  const { xKey, yKey, label } = getPlaneAxes(state.plane);
  sliceAxisLabel.textContent = label;

  const xRange = RANGES[xKey];
  const yRange = RANGES[yKey];
  const offCtx = offscreenSlice.getContext('2d');
  const img = offCtx.createImageData(gridW, gridH);
  const data = img.data;

  for (let py = 0; py < gridH; py++) {
    // Top of canvas = max y, bottom = min y
    const ty = 1 - py / (gridH - 1);
    const yVal = yRange.min + ty * (yRange.max - yRange.min);
    for (let px = 0; px < gridW; px++) {
      const tx = px / (gridW - 1);
      const xVal = xRange.min + tx * (xRange.max - xRange.min);
      const cm = xKey === 'cm' ? xVal : yKey === 'cm' ? yVal : state.cm;
      const bm = xKey === 'bm' ? xVal : yKey === 'bm' ? yVal : state.bm;
      const ch = xKey === 'ch' ? xVal : yKey === 'ch' ? yVal : state.ch;
      skinTone(cm, bm, ch, state.colorfulness, scratchSrgb);
      const idx = (py * gridW + px) * 4;
      data[idx] = Math.round(scratchSrgb[0] * 255);
      data[idx + 1] = Math.round(scratchSrgb[1] * 255);
      data[idx + 2] = Math.round(scratchSrgb[2] * 255);
      data[idx + 3] = 255;
    }
  }
  offCtx.putImageData(img, 0, 0);

  const ctx = sliceCanvas.getContext('2d');
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(offscreenSlice, 0, 0, targetW, targetH);

  // Draw crosshair reticle at current coordinates
  const normX = (state[xKey] - xRange.min) / (xRange.max - xRange.min);
  const normY = 1 - (state[yKey] - yRange.min) / (yRange.max - yRange.min);
  const cx = clamp(normX, 0, 1) * targetW;
  const cy = clamp(normY, 0, 1) * targetH;
  const r = 7.5 * dpr;

  ctx.beginPath();
  ctx.arc(cx, cy, r + 1.5 * dpr, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
  ctx.lineWidth = 2.5 * dpr;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2 * dpr;
  ctx.stroke();

  // Subtle axis labels in corners
  ctx.font = `600 ${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  const pad = 8 * dpr;
  const drawPillLabel = (text, x, y, align, baseline) => {
    ctx.textAlign = align;
    const metrics = ctx.measureText(text);
    const w = metrics.width + 10 * dpr;
    const h = 18 * dpr;
    const rx = align === 'right' ? x - w : x;
    const ry = baseline === 'bottom' ? y - h : y;
    ctx.fillStyle = 'rgba(20, 20, 23, 0.62)';
    ctx.beginPath();
    ctx.roundRect(rx, ry, w, h, 4 * dpr);
    ctx.fill();
    ctx.fillStyle = '#f8f9fa';
    const textHeight = metrics.actualBoundingBoxAscent + metrics.actualBoundingBoxDescent;
    const textY = ry + (h - textHeight) * 0.5 + metrics.actualBoundingBoxAscent;
    ctx.fillText(text, align === 'right' ? x - 5 * dpr : x + 5 * dpr, textY);
  };

  drawPillLabel(`\u2191 ${yKey}`, pad, pad, 'left', 'top');
  drawPillLabel(`${xKey} \u2192`, targetW - pad, targetH - pad, 'right', 'bottom');
  ctx.restore();

  sliceCanvas.setAttribute(
    'aria-label',
    `Interactive 2D skin tone slice over ${xKey} and ${yKey}; current ${xKey}=${state[xKey]}, ${yKey}=${state[yKey]}`
  );
}

function renderSphereCanvas(linR, linG, linB) {
  if (!sphereCanvas) return;
  const size = 184;
  if (sphereCanvas.width !== size || sphereCanvas.height !== size) {
    sphereCanvas.width = size;
    sphereCanvas.height = size;
  }
  const ctx = sphereCanvas.getContext('2d');
  const img = ctx.createImageData(size, size);
  const data = img.data;

  const cx = size * 0.5;
  const cy = size * 0.5;
  const radius = size * 0.39;
  const invR = 1 / radius;

  // Normalized key light direction (-0.34, -0.38, 0.86)
  const lx = -0.34;
  const ly = -0.38;
  const lz = 0.8602325;
  // Half-vector between view (0, 0, 1) and light
  const hNorm = Math.hypot(lx, ly, lz + 1);
  const hx = lx / hNorm;
  const hy = ly / hNorm;
  const hz = (lz + 1) / hNorm;
  const vDotH = hz;

  // Unpolarized dielectric Fresnel at half-angle (eta = 1.4)
  const g2 = 1.4 * 1.4 - 1 + vDotH * vDotH;
  const g = Math.sqrt(Math.max(g2, 1e-8));
  const t1 = (g - vDotH) / (g + vDotH);
  const t2 = (vDotH * (g + vDotH) - 1) / (vDotH * (g - vDotH) + 1);
  const fresnel = 0.5 * t1 * t1 * (1 + t2 * t2);
  const sigma2 = 0.35 * 0.35;

  // Subtle subsurface red terminator wrap scaled by dermal blood vs melanin masking
  const wrapStrength = 0.16 * (1 - 0.55 * Math.min(1, state.cm * 3));

  for (let py = 0; py < size; py++) {
    const dy = (py + 0.5 - cy) * invR;
    for (let px = 0; px < size; px++) {
      const dx = (px + 0.5 - cx) * invR;
      const r2 = dx * dx + dy * dy;
      const dist = Math.sqrt(r2);
      const edgeAlpha = clamp((1 - dist) * radius * 0.85 + 0.5, 0, 1);
      const idx = (py * size + px) * 4;
      if (edgeAlpha <= 0) {
        data[idx + 3] = 0;
        continue;
      }

      const clampedR2 = r2 < 0.999 ? r2 : 0.999;
      const nz = Math.sqrt(1 - clampedR2);
      const nx = dx;
      const ny = dy;

      const nDotL = nx * lx + ny * ly + nz * lz;
      const direct = Math.max(0, nDotL);
      // Subsurface wrap across terminator (red scatters deepest in dermis)
      const wrapR = Math.max(0, (nDotL + 0.38) / 1.38);
      const wrapG = Math.max(0, (nDotL + 0.18) / 1.18);
      const wrapB = Math.max(0, (nDotL + 0.08) / 1.08);
      const ambient = 0.16 + 0.06 * (-ny * 0.5 + 0.5);

      const diffR = ambient + (1 - ambient) * ((1 - wrapStrength) * direct + wrapStrength * wrapR);
      const diffG = ambient + (1 - ambient) * ((1 - wrapStrength * 0.5) * direct + wrapStrength * 0.5 * wrapG);
      const diffB = ambient + (1 - ambient) * ((1 - wrapStrength * 0.25) * direct + wrapStrength * 0.25 * wrapB);

      // Torrance-Sparrow Beckmann microfacet lobe (rho_s = 1.0, plain Fresnel, as calibrated)
      let spec = 0;
      if (direct > 0 && nz > 0.02) {
        const nDotH = Math.max(1e-4, nx * hx + ny * hy + nz * hz);
        const nh2 = nDotH * nDotH;
        const tan2 = (1 - nh2) / nh2;
        const beckmannD = Math.exp(-tan2 / sigma2) / (Math.PI * sigma2 * nh2 * nh2);
        const geomG = Math.min(1, (2 * nDotH * nz) / vDotH, (2 * nDotH * direct) / vDotH);
        spec = (1.0 * fresnel * beckmannD * geomG) / (4 * nz) * 0.72;
      }

      const sr = linearChannelToSrgb(linR * diffR * 1.08 + spec);
      const sg = linearChannelToSrgb(linG * diffG * 1.08 + spec);
      const sb = linearChannelToSrgb(linB * diffB * 1.08 + spec);

      data[idx] = Math.round(sr * 255);
      data[idx + 1] = Math.round(sg * 255);
      data[idx + 2] = Math.round(sb * 255);
      data[idx + 3] = Math.round(edgeAlpha * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
}

function appendToken(parent, cls, text) {
  if (!cls) {
    parent.append(document.createTextNode(text));
    return;
  }
  const span = document.createElement('span');
  span.className = cls;
  span.textContent = text;
  parent.append(span);
}

function renderLiveCodeSnippet() {
  const codeEl = liveCallCode?.querySelector('code');
  if (!codeEl) return;
  codeEl.textContent = '';

  const cmStr = state.cm.toFixed(3);
  const bmStr = state.bm.toFixed(2);
  const chStr = state.ch.toFixed(3);
  // colorfulness defaults to 1.0 in every implementation: only emit it when it differs
  const hasColorfulness = Math.abs(state.colorfulness - 1.0) > 1e-3;
  const colStr = state.colorfulness.toFixed(2);

  if (state.callLang === 'kotlin') {
    liveCallFilename.textContent = 'Kotlin';
    appendToken(codeEl, 'tok-kw', 'val');
    appendToken(codeEl, '', ' srgb = ');
    appendToken(codeEl, 'tok-fn', 'skinTone');
    appendToken(codeEl, '', '(cm = ');
    appendToken(codeEl, 'tok-num', `${cmStr}f`);
    appendToken(codeEl, '', ', bm = ');
    appendToken(codeEl, 'tok-num', `${bmStr}f`);
    appendToken(codeEl, '', ', ch = ');
    appendToken(codeEl, 'tok-num', `${chStr}f`);
    if (hasColorfulness) {
      appendToken(codeEl, '', ', colorfulness = ');
      appendToken(codeEl, 'tok-num', `${colStr}f`);
    }
    appendToken(codeEl, '', ')');
  } else if (state.callLang === 'cpp') {
    liveCallFilename.textContent = 'C++';
    appendToken(codeEl, 'tok-kw', 'auto');
    appendToken(codeEl, '', ' srgb = hueman::');
    appendToken(codeEl, 'tok-fn', 'skinTone');
    appendToken(codeEl, '', '(');
    appendToken(codeEl, 'tok-num', `${cmStr}f`);
    appendToken(codeEl, '', ', ');
    appendToken(codeEl, 'tok-num', `${bmStr}f`);
    appendToken(codeEl, '', ', ');
    appendToken(codeEl, 'tok-num', `${chStr}f`);
    if (hasColorfulness) {
      appendToken(codeEl, '', ', ');
      appendToken(codeEl, 'tok-num', `${colStr}f`);
    }
    appendToken(codeEl, '', ');');
  } else if (state.callLang === 'glsl') {
    liveCallFilename.textContent = 'GLSL';
    appendToken(codeEl, 'tok-kw', 'vec3');
    appendToken(codeEl, '', ' srgb = ');
    appendToken(codeEl, 'tok-fn', 'skinTone');
    appendToken(codeEl, '', '(');
    appendToken(codeEl, 'tok-num', cmStr);
    appendToken(codeEl, '', ', ');
    appendToken(codeEl, 'tok-num', bmStr);
    appendToken(codeEl, '', ', ');
    appendToken(codeEl, 'tok-num', chStr);
    if (hasColorfulness) {
      appendToken(codeEl, '', ', ');
      appendToken(codeEl, 'tok-num', colStr);
    }
    appendToken(codeEl, '', ');');
  } else {
    liveCallFilename.textContent = 'JavaScript';
    appendToken(codeEl, 'tok-kw', 'const');
    appendToken(codeEl, '', ' srgb = ');
    appendToken(codeEl, 'tok-fn', 'skinTone');
    appendToken(codeEl, '', '(');
    appendToken(codeEl, 'tok-num', cmStr);
    appendToken(codeEl, '', ', ');
    appendToken(codeEl, 'tok-num', bmStr);
    appendToken(codeEl, '', ', ');
    appendToken(codeEl, 'tok-num', chStr);
    if (hasColorfulness) {
      appendToken(codeEl, '', ', ');
      appendToken(codeEl, 'tok-num', colStr);
    }
    appendToken(codeEl, '', ');');
  }
}

let framePending = false;

function renderPickerNow() {
  framePending = false;

  skinToneLinearRgb(state.cm, state.bm, state.ch, state.colorfulness, scratchLin);
  skinTone(state.cm, state.bm, state.ch, state.colorfulness, scratchSrgb);

  const hex = formatHex(scratchSrgb[0], scratchSrgb[1], scratchSrgb[2]);
  const r255 = Math.round(scratchSrgb[0] * 255);
  const g255 = Math.round(scratchSrgb[1] * 255);
  const b255 = Math.round(scratchSrgb[2] * 255);

  swatchFlat.style.backgroundColor = hex;
  // WCAG 2.1 contrast check using linear relative luminance
  const relLum =
    0.2126 * clamp(scratchLin[0], 0, 1) +
    0.7152 * clamp(scratchLin[1], 0, 1) +
    0.0722 * clamp(scratchLin[2], 0, 1);
  const darkContrast = (relLum + 0.05) / (0.012 + 0.05);
  const lightContrast = (1.0 + 0.05) / (relLum + 0.05);
  swatchFlat.style.color = darkContrast >= lightContrast ? '#141417' : '#f8f9fa';

  swatchHexOverlay.textContent = hex;
  swatchSubOverlay.textContent = `sRGB (${r255}, ${g255}, ${b255})`;
  previewSwatchDot.style.backgroundColor = hex;
  previewHexCode.textContent = hex;

  readoutHex.textContent = hex;
  readoutRgb.textContent = `rgb(${r255}, ${g255}, ${b255})`;
  readoutLinear.textContent = `${scratchLin[0].toFixed(4)}, ${scratchLin[1].toFixed(4)}, ${scratchLin[2].toFixed(4)}`;

  renderSliderStrips();
  renderSliceCanvas();
  renderSphereCanvas(scratchLin[0], scratchLin[1], scratchLin[2]);
  renderLiveCodeSnippet();
  if (lastPresetColorfulness !== state.colorfulness) {
    // Preset swatches and example sweeps depend on the display colorfulness
    lastPresetColorfulness = state.colorfulness;
    populatePresetSwatches();
    renderAllExamples();
  }
}

let lastPresetColorfulness = null;

function schedulePickerRender() {
  if (!framePending) {
    framePending = true;
    requestAnimationFrame(renderPickerNow);
  }
}

function applyParameters({ cm, bm, ch, colorfulness, plane }) {
  if (cm !== undefined) state.cm = quantize(cm, RANGES.cm);
  if (bm !== undefined) state.bm = quantize(bm, RANGES.bm);
  if (ch !== undefined) state.ch = quantize(ch, RANGES.ch);
  if (colorfulness !== undefined) state.colorfulness = quantize(colorfulness, RANGES.colorfulness);
  if (plane) {
    state.plane = plane;
    for (const r of planeRadios) {
      r.checked = r.value === state.plane;
    }
  }

  syncSliderControlProps('cm');
  syncSliderControlProps('bm');
  syncSliderControlProps('ch');
  syncSliderControlProps('colorfulness');
  syncPresetPressedState();
  schedulePickerRender();
}

form?.addEventListener('submit', (e) => e.preventDefault());

for (const key of ['cm', 'bm', 'ch', 'colorfulness']) {
  sliders[key].addEventListener('input', () => {
    state[key] = quantize(Number(sliders[key].value), RANGES[key]);
    syncSliderControlProps(key);
    syncPresetPressedState();
    schedulePickerRender();
  });
}

for (const radio of planeRadios) {
  radio.addEventListener('change', () => {
    if (radio.checked) {
      state.plane = radio.value;
      schedulePickerRender();
    }
  });
}

for (const radio of langRadios) {
  radio.addEventListener('change', () => {
    if (radio.checked) {
      state.callLang = radio.value;
      renderLiveCodeSnippet();
    }
  });
}

for (const chip of presetChips) {
  chip.addEventListener('click', () => {
    applyParameters({
      cm: Number(chip.dataset.cm),
      bm: Number(chip.dataset.bm),
      ch: Number(chip.dataset.ch),
    });
  });
}

for (const btn of inspectButtons) {
  btn.addEventListener('click', () => {
    applyParameters({
      cm: Number(btn.dataset.loadCm),
      bm: Number(btn.dataset.loadBm),
      ch: Number(btn.dataset.loadCh),
      plane: btn.dataset.loadPlane || state.plane,
    });
    sliders.cm.focus();
    document.getElementById('picker')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
}

// Interactive pointer picking on the 2D parameter map canvas
let draggingSlice = false;

function pickFromSliceEvent(event) {
  const rect = sliceCanvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const tx = clamp((event.clientX - rect.left) / rect.width, 0, 1);
  const ty = 1 - clamp((event.clientY - rect.top) / rect.height, 0, 1);
  const { xKey, yKey } = getPlaneAxes(state.plane);
  const xRange = RANGES[xKey];
  const yRange = RANGES[yKey];
  applyParameters({
    [xKey]: xRange.min + tx * (xRange.max - xRange.min),
    [yKey]: yRange.min + ty * (yRange.max - yRange.min),
  });
}

sliceCanvas?.addEventListener('pointerdown', (event) => {
  if (event.button !== 0 && event.pointerType === 'mouse') return;
  draggingSlice = true;
  sliceCanvas.setPointerCapture(event.pointerId);
  pickFromSliceEvent(event);
});

sliceCanvas?.addEventListener('pointermove', (event) => {
  if (!draggingSlice) return;
  pickFromSliceEvent(event);
});

sliceCanvas?.addEventListener('pointerup', () => {
  draggingSlice = false;
});

sliceCanvas?.addEventListener('pointercancel', () => {
  draggingSlice = false;
});

// Static parameter sweep example canvases
function renderExampleSweepCanvas(canvas) {
  const sweep = canvas.dataset.sweep;
  const baseCm = Number(canvas.dataset.cm || '0.06');
  const baseBm = Number(canvas.dataset.bm || '0.7');
  const baseCh = Number(canvas.dataset.ch || '0.03');
  const minV = Number(canvas.dataset.min);
  const maxV = Number(canvas.dataset.max);

  const width = Math.max(160, Math.min(420, Math.round(canvas.clientWidth || 280)));
  if (canvas.width !== width || canvas.height !== 1) {
    canvas.width = width;
    canvas.height = 1;
  }
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(width, 1);
  const data = img.data;

  for (let x = 0; x < width; x++) {
    const t = x / (width - 1);
    const v = minV + t * (maxV - minV);
    const cm = sweep === 'cm' ? v : baseCm;
    const bm = sweep === 'bm' ? v : baseBm;
    const ch = sweep === 'ch' ? v : baseCh;
    const col = sweep === 'colorfulness' ? v : state.colorfulness;
    skinTone(cm, bm, ch, col, scratchSrgb);
    const idx = x * 4;
    data[idx] = Math.round(scratchSrgb[0] * 255);
    data[idx + 1] = Math.round(scratchSrgb[1] * 255);
    data[idx + 2] = Math.round(scratchSrgb[2] * 255);
    data[idx + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function renderAllExamples() {
  for (const canvas of exampleCanvases) {
    renderExampleSweepCanvas(canvas);
  }
}

// Initial render
populatePresetSwatches();
applyParameters(state);
renderPickerNow();
renderAllExamples();

if ('ResizeObserver' in window) {
  let resizePending = false;
  const observer = new ResizeObserver(() => {
    if (!resizePending) {
      resizePending = true;
      requestAnimationFrame(() => {
        resizePending = false;
        renderPickerNow();
        renderAllExamples();
      });
    }
  });
  if (sliceCanvas) observer.observe(sliceCanvas);
}

// Accessible Copy Buttons (Invoker Commands + click fallback + VoiceOver repeat support)
const tipTimers = new WeakMap();
let lastCopyMessage = '';

function legacyCopyFallback(text) {
  const field = Object.assign(document.createElement('textarea'), { value: text });
  field.setAttribute('readonly', '');
  field.style.cssText = 'position:fixed;inset-block-start:0;opacity:0';
  document.body.append(field);
  field.select();
  try {
    return document.execCommand('copy');
  } finally {
    field.remove();
  }
}

function reportCopyResult(button, ok) {
  const tip = button.nextElementSibling;
  if (!tip) return;

  clearTimeout(tipTimers.get(button));
  button.removeAttribute('data-copied');
  button.removeAttribute('data-failed');

  let message = ok ? 'Copied' : 'Copy failed';
  // Append unvoiced NBSP when repeating identical text so VoiceOver announces repeats
  if (message === lastCopyMessage) {
    message += '\u00A0';
  }
  lastCopyMessage = message;

  tip.textContent = '';
  void button.offsetWidth;
  button.setAttribute(ok ? 'data-copied' : 'data-failed', '');
  tip.dataset.visible = '';
  requestAnimationFrame(() => {
    tip.textContent = message;
  });

  const timer = setTimeout(() => {
    button.removeAttribute('data-copied');
    button.removeAttribute('data-failed');
    delete tip.dataset.visible;
    tip.textContent = '';
  }, 1800);
  tipTimers.set(button, timer);
}

async function copyFromTarget(button, target) {
  if (!button || !target) return;
  const text = target.matches('input, textarea')
    ? target.value
    : (target.innerText ?? target.textContent ?? '').trim();
  if (!text) return;

  try {
    await navigator.clipboard.writeText(text);
    reportCopyResult(button, true);
  } catch {
    if (legacyCopyFallback(text)) {
      reportCopyResult(button, true);
    } else {
      reportCopyResult(button, false);
    }
  }
}

if ('CommandEvent' in window) {
  document.addEventListener(
    'command',
    (event) => {
      if (event.command.startsWith('--copy')) {
        copyFromTarget(event.source, event.target);
      }
    },
    true
  );
} else {
  document.addEventListener('click', (event) => {
    const button = event.target.closest('button[command^="--copy"]');
    if (!button) return;
    const target = document.getElementById(button.getAttribute('commandfor'));
    if (target) {
      copyFromTarget(button, target);
    }
  });
}
