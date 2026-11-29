import {
  LightingMapRegionMode,
  paintedLightSignal as computePaintedLightSignal,
  segmentLightingMapSource,
} from "@xprite/lighter";
import { exactEuclideanDistanceTransform } from "../base/edt.js";
import {
  LayerRole,
  type ClusterRegion,
  type PixelBuffer,
  type SceneLayerInput,
} from "../base/types/index.js";

export const MIN_LUMINANCE_RANGE = 0.04;

export function wrapAngleDeg(angle: number): number {
  return ((Math.round(angle) % 360) + 360) % 360;
}

export interface FlatLayerGeometryResult {
  readonly fg: Uint8Array;
  readonly foregroundArea: number;
  readonly lum: Float32Array;
  readonly minLum: number;
  readonly maxLum: number;
  readonly lumRange: number;
  readonly labels: Int32Array;
  readonly clusters: ClusterRegion[];
  readonly thinOutline: Uint8Array;
  readonly silhouetteDistance: Float32Array;
  readonly paintedSignal: Float32Array;
  readonly estimatedLightAngle: null;
  readonly estimatedLightFit: number;
  readonly effectiveLightAngle: number | null;
  readonly heightField: Float32Array;
  readonly normalMap: PixelBuffer;
}

/**
 * Fast flat-terrain / backdrop geometry path for `Backdrop`, `Ground`, `Water`, and `Path` layers,
 * including real dark outline and exact EDT extraction for `Path` layers (bridges, piers, framed roads).
 */
export function reconstructFlatLayerGeometry(
  input: SceneLayerInput,
  role: LayerRole,
  normalZ: Float32Array,
  geomNormalZ: Float32Array,
  optionPaintedLightAngle?: number,
): FlatLayerGeometryResult {
  const { width, height, data } = input.pixels;
  const count = width * height;

  const segmented = segmentLightingMapSource(input.pixels, LightingMapRegionMode.ExactRgb);
  const fg = segmented.fg;
  const foregroundArea = segmented.foregroundArea;
  const lum = segmented.lum;
  const minLum = Number.isFinite(segmented.lo) ? segmented.lo : 0;
  const maxLum = Number.isFinite(segmented.hi) ? segmented.hi : 1;
  const lumRange = Math.max(MIN_LUMINANCE_RANGE, maxLum - minLum);
  const labels = segmented.labels;
  const clusters: ClusterRegion[] = [];
  const thinOutline = new Uint8Array(count);
  const silhouetteDistance =
    role === LayerRole.Path && foregroundArea > 0
      ? exactEuclideanDistanceTransform(width, height, (i) => !fg[i])
      : new Float32Array(count);
  const paintedSignal =
    role !== LayerRole.Backdrop && foregroundArea > 0
      ? computePaintedLightSignal(width, height, fg, foregroundArea, lum)
      : new Float32Array(count);

  if (role === LayerRole.Path && foregroundArea > 0 && lumRange >= 0.12) {
    // Extract real dark structural outlines on Path layers (bridges, piers, framed stone paths)
    // so exterior outline lifting uses the artwork's actual ink color instead of a fallback navy!
    const darkCut = Math.min(0.24, minLum + 0.22 * lumRange);
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!fg[i] || lum[i] > darkCut) continue;
        const l = lum[i];
        const bordersAirOrLight =
          x === 0 ||
          x === width - 1 ||
          y === 0 ||
          y === height - 1 ||
          !fg[i - 1] ||
          !fg[i + 1] ||
          !fg[i - width] ||
          !fg[i + width] ||
          lum[i - 1] > l + 0.08 ||
          lum[i + 1] > l + 0.08 ||
          lum[i - width] > l + 0.08 ||
          lum[i + width] > l + 0.08;
        if (bordersAirOrLight) {
          thinOutline[i] = 1;
        }
      }
    }
  }

  const flatCustomAngle = input.paintedLightAngle ?? optionPaintedLightAngle;
  const effectiveLightAngle =
    typeof flatCustomAngle === "number" && Number.isFinite(flatCustomAngle)
      ? wrapAngleDeg(flatCustomAngle)
      : null;
  const heightField = new Float32Array(count);

  const nmData = new Uint8ClampedArray(count * 4);
  for (let i = 0; i < count; i++) {
    if (!fg[i]) continue;
    const normL = (lum[i] - minLum) / lumRange;
    heightField[i] =
      1.2 * (0.55 * normL + 0.45 * Math.max(0, Math.min(1, 0.5 + paintedSignal[i] * 2.2)));
    normalZ[i] = 1;
    geomNormalZ[i] = 1;
    const at = i * 4;
    nmData[at] = 128;
    nmData[at + 1] = 128;
    nmData[at + 2] = 255;
    nmData[at + 3] = data[at + 3];
  }

  return {
    fg,
    foregroundArea,
    lum,
    minLum,
    maxLum,
    lumRange,
    labels,
    clusters,
    thinOutline,
    silhouetteDistance,
    paintedSignal,
    estimatedLightAngle: null,
    estimatedLightFit: 0,
    effectiveLightAngle,
    heightField,
    normalMap: { width, height, data: nmData },
  };
}
