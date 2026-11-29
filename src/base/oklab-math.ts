import { clamp, UINT8_MAX } from "@xprite/lighter";
import type { Rgba } from "./types/index.js";

export type Oklab = readonly [number, number, number];

const SRGB_TO_LINEAR = Float64Array.from({ length: UINT8_MAX + 1 }, (_, v) => {
  const c = v / UINT8_MAX;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});

function linearToSrgbByte(linear: number): number {
  const c = Math.max(0, Math.min(1, linear));
  const encoded = c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
  return clamp(Math.round(encoded * UINT8_MAX), 0, UINT8_MAX);
}

/** Convert 8-bit sRGB channels to Björn Ottosson's perceptual Oklab (L, a, b). */
export function rgbToOklab(r: number, g: number, b: number): Oklab {
  const lr = SRGB_TO_LINEAR[r & UINT8_MAX];
  const lg = SRGB_TO_LINEAR[g & UINT8_MAX];
  const lb = SRGB_TO_LINEAR[b & UINT8_MAX];

  const l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
  const m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
  const s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);

  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

/** Convert Oklab (L, a, b) back to 8-bit sRGB channels. */
export function oklabToRgb(L: number, a: number, b: number, alpha = UINT8_MAX): Rgba {
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.291485548 * b;

  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;

  const lr = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  const lg = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  const lb = -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s;

  return [
    linearToSrgbByte(lr),
    linearToSrgbByte(lg),
    linearToSrgbByte(lb),
    alpha,
  ];
}

/**
 * Reflection-symmetric round-half-away-from-zero (`symRound(-0.5) === -1`, `symRound(0.5) === 1`).
 * Eliminates the signed half-step asymmetry of JS `Math.round` in mirrored wind/ray quantization.
 */
export function symRound(value: number): number {
  if (value === 0) return 0;
  return value > 0 ? Math.floor(value + 0.5) : -Math.floor(-value + 0.5);
}
