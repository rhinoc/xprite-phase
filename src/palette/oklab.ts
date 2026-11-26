import { clamp, UINT8_MAX } from "@xprite/lighter";
import type { LayerGBuffer25D, Rgba } from "../base/types.js";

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
 * Shift a single RGB color in Oklab space according to `shift = [deltaL, chromaScale, hueTargetRad, hueBlend]`
 * scaled by `amount in [0, 1]`.
 */
export function shiftColorOklab(
  r: number,
  g: number,
  b: number,
  shift: readonly [number, number, number, number],
  amount: number,
): Rgba {
  if (amount <= 0.001) return [r, g, b, UINT8_MAX];
  const [L0, a0, b0] = rgbToOklab(r, g, b);
  const [deltaL, chromaScale, hueTarget, hueBlend] = shift;

  const L = clamp(L0 + deltaL * amount, 0, 1);
  const c0 = Math.hypot(a0, b0);
  const cScaled = c0 * (1 - amount + amount * chromaScale);
  const curA = c0 > 1e-5 ? (a0 / c0) * cScaled : 0;
  const curB = c0 > 1e-5 ? (b0 / c0) * cScaled : 0;

  // Stronger chroma rotation for biome shifts (e.g. arid desert sun-bleaching, rainy night cooling, volcanic scorching)
  const targetChroma = (0.048 + 0.032 * hueBlend) * amount * hueBlend;
  const ta = Math.cos(hueTarget) * targetChroma;
  const tb = Math.sin(hueTarget) * targetChroma;
  const blendFactor = Math.min(0.82, amount * hueBlend * (0.45 + 0.35 * hueBlend));

  return oklabToRgb(
    L,
    curA * (1 - blendFactor) + ta,
    curB * (1 - blendFactor) + tb,
  );
}

const LAYER_PALETTE_CACHE = new WeakMap<
  readonly LayerGBuffer25D[],
  readonly number[]
>();

function extractUniqueSceneColors(layers: readonly LayerGBuffer25D[]): readonly number[] {
  const cached = LAYER_PALETTE_CACHE.get(layers);
  if (cached) return cached;
  const seen = new Set<number>();
  for (const layer of layers) {
    const data = layer.pixels.data;
    const fg = layer.foreground;
    for (let i = 0; i < fg.length; i++) {
      if (!fg[i]) continue;
      const at = i * 4;
      seen.add((data[at] << 16) | (data[at + 1] << 8) | data[at + 2]);
    }
  }
  const list = [...seen];
  LAYER_PALETTE_CACHE.set(layers, list);
  return list;
}

/**
 * Build a Palette-Conserving Lookup Table for a set of layers.
 * Every unique RGB color in the original artwork is mapped to a discrete Oklab-adapted base color
 * plus 3 discrete quantized point-light steps, ensuring 100% palette discipline (zero continuous gradient noise).
 */
export function createOklabPaletteLut(
  layers: readonly LayerGBuffer25D[],
  shift: readonly [number, number, number, number],
  amount: number,
  torchColor: Rgba,
): {
  gradeBase(r: number, g: number, b: number): number;
  gradeLit(packedRgb: number, band: 0 | 1 | 2 | 3): number;
} {
  const baseMap = new Map<number, number>();
  const litBands = [
    new Map<number, number>(),
    new Map<number, number>(),
    new Map<number, number>(),
  ];
  const [tL, ta, tb] = rgbToOklab(torchColor[0], torchColor[1], torchColor[2]);
  const bandGains = [0.16, 0.36, 0.62] as const;
  const uniqueColors = extractUniqueSceneColors(layers);

  for (let i = 0; i < uniqueColors.length; i++) {
    const key = uniqueColors[i];
    const r = (key >>> 16) & UINT8_MAX;
    const g = (key >>> 8) & UINT8_MAX;
    const b = key & UINT8_MAX;

    const shifted = shiftColorOklab(r, g, b, shift, amount);
    const shiftedKey = (shifted[0] << 16) | (shifted[1] << 8) | shifted[2];
    baseMap.set(key, shiftedKey);

    const [sL, sa, sb] = rgbToOklab(shifted[0], shifted[1], shifted[2]);
    for (let band = 0; band < 3; band++) {
      const gain = bandGains[band];
      const litRgb = oklabToRgb(
        clamp(sL + tL * gain * 0.28, 0, 1),
        sa + ta * gain * 0.35,
        sb + tb * gain * 0.35,
      );
      litBands[band].set(
        shiftedKey,
        (litRgb[0] << 16) | (litRgb[1] << 8) | litRgb[2],
      );
    }
  }

  return {
    gradeBase(r: number, g: number, b: number): number {
      const key = (r << 16) | (g << 8) | b;
      return baseMap.get(key) ?? key;
    },
    gradeLit(packedRgb: number, band: 0 | 1 | 2 | 3): number {
      if (band === 0) return packedRgb;
      const mapped = litBands[band - 1].get(packedRgb);
      if (mapped !== undefined) return mapped;
      const r = (packedRgb >>> 16) & UINT8_MAX;
      const g = (packedRgb >>> 8) & UINT8_MAX;
      const b = packedRgb & UINT8_MAX;
      const [sL, sa, sb] = rgbToOklab(r, g, b);
      const gain = bandGains[band - 1];
      const litRgb = oklabToRgb(
        clamp(sL + tL * gain * 0.28, 0, 1),
        sa + ta * gain * 0.35,
        sb + tb * gain * 0.35,
      );
      return (litRgb[0] << 16) | (litRgb[1] << 8) | litRgb[2];
    },
  };
}

/**
 * Harmonize a 5-tone material overlay ramp with the input artwork's shadow Oklab hue and contrast span.
 */
export function synthesizeAdaptiveRamp(
  layers: readonly LayerGBuffer25D[],
  baseRamp: readonly [Rgba, Rgba, Rgba, Rgba, Rgba],
): [Rgba, Rgba, Rgba, Rgba, Rgba] {
  let darkA = 0,
    darkB = 0,
    darkCount = 0;
  for (const layer of layers) {
    const data = layer.pixels.data;
    for (let i = 0; i < layer.foreground.length; i++) {
      if (!layer.foreground[i]) continue;
      if (layer.luminance[i] < layer.minLuminance + layer.luminanceRange * 0.35) {
        const at = i * 4;
        const [, a, b] = rgbToOklab(data[at], data[at + 1], data[at + 2]);
        darkA += a;
        darkB += b;
        darkCount++;
      }
    }
  }
  if (darkCount === 0) return [...baseRamp];
  const meanA = darkA / darkCount;
  const meanB = darkB / darkCount;

  return baseRamp.map((tone, idx) => {
    const [L, a, b] = rgbToOklab(tone[0], tone[1], tone[2]);
    // Keep top snow tones pure and only blend a subtle 8% shadow hue into the deepest shadow tones
    const blend = idx >= 3 ? 0 : (1 - idx / 3) * 0.08;
    return oklabToRgb(L, a * (1 - blend) + meanA * blend, b * (1 - blend) + meanB * blend);
  }) as unknown as [Rgba, Rgba, Rgba, Rgba, Rgba];
}
