import { clamp, UINT8_MAX } from "@xprite/lighter";
import { oklabToRgb, rgbToOklab, type Oklab } from "../base/oklab-math.js";
import type { LayerGBuffer25D, Rgba } from "../base/types/index.js";

export { oklabToRgb, rgbToOklab, type Oklab };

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
  glowColor: Rgba,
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
  const [glowL, glowA, glowB] = rgbToOklab(glowColor[0], glowColor[1], glowColor[2]);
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
        clamp(sL + glowL * gain * 0.28, 0, 1),
        sa + glowA * gain * 0.35,
        sb + glowB * gain * 0.35,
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
        clamp(sL + glowL * gain * 0.28, 0, 1),
        sa + glowA * gain * 0.35,
        sb + glowB * gain * 0.35,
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
