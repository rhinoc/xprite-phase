import { exactEuclideanDistanceTransform } from "../base/edt.js";
import { boxMeanSeparable } from "../base/integral-image.js";
import { LayerRole, type LayerGBuffer25D } from "../base/types/index.js";
import { accumulateGroundFootprint } from "./footprint.js";

export interface TerrainAndShorelineMasks {
  readonly groundMask: Uint8Array;
  readonly groundSupportEdge: Uint8Array;
  readonly waterMask: Uint8Array;
  readonly pathMask: Float32Array;
  readonly shoreDistance: Float32Array;
  readonly maxShoreDistance: number;
  readonly footprintStrength: Float32Array;
  readonly contactAo: Float32Array;
}

/**
 * Resolve Z-ordered terrain occupancy (`groundMask`, `waterMask`, `groundSupportEdge`),
 * deduplicated trodden `pathMask`, 2.5D object ground footprints / contact AO, and joint
 * inner+outer shoreline Exact Euclidean Distance Transform (`shoreDistance`).
 */
export function computeTerrainAndShorelineMasks(
  layers: readonly LayerGBuffer25D[],
  enabled: boolean,
  toroidal: boolean,
): TerrainAndShorelineMasks {
  const width = layers[0].width;
  const height = layers[0].height;
  const count = width * height;

  const contactAo = new Float32Array(count);
  let pathMask: Float32Array = new Float32Array(count);
  const groundMask = new Uint8Array(count);
  const waterMask = new Uint8Array(count);
  const waterPropMask = new Uint8Array(count);
  const footprintStrength = new Float32Array(count);

  // Resolve all terrain masks in strict ascending `zIndex` order (matching painter's order on ties!).
  const orderedVisible = layers
    .filter((l) => l.visible)
    .sort((a, b) => a.zIndex - b.zIndex);
  const topGroundZ = new Float64Array(count).fill(-Infinity);
  const topGroundOrder = new Int32Array(count).fill(-1);
  const topGroundLayerIdx = new Int32Array(count).fill(-1);
  const topWaterZ = new Float64Array(count).fill(-Infinity);
  const topWaterOrder = new Int32Array(count).fill(-1);

  for (let oi = 0; oi < orderedVisible.length; oi++) {
    const layer = orderedVisible[oi];
    if (layer.role === LayerRole.Ground) {
      const z = layer.zIndex;
      for (let i = 0; i < count; i++) {
        if (layer.foreground[i]) {
          groundMask[i] = 1;
          if (z >= topGroundZ[i]) {
            topGroundZ[i] = z;
            topGroundOrder[i] = oi;
            topGroundLayerIdx[i] = oi;
          }
        }
      }
    } else if (layer.role === LayerRole.Water) {
      const z = layer.zIndex;
      for (let i = 0; i < count; i++) {
        if (layer.foreground[i] && z >= topWaterZ[i]) {
          topWaterZ[i] = z;
          topWaterOrder[i] = oi;
        }
      }
    }
  }
  for (let i = 0; i < count; i++) {
    // Exposed water exists wherever the topmost Water layer is NOT visually covered by a higher-Z
    // (or later equal-Z) Ground layer, matching `evaluateSceneFrame` Z compositing!
    if (topWaterOrder[i] >= 0 && topWaterOrder[i] > topGroundOrder[i]) {
      waterMask[i] = 1;
    }
  }

  // Geometric ground-surface support edge (1 where air above meets solid non-water ground below,
  // e.g. side-view floor/platform edge; never fires across a full-canvas top-down ground projection!)
  const groundSupportEdge = new Uint8Array(count);
  for (let y = 2; y < height - 1; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (
        !groundMask[(y - 2) * width + x] &&
        groundMask[(y + 1) * width + x] === 1 &&
        !waterMask[(y + 1) * width + x]
      ) {
        groundSupportEdge[i] = 1;
      }
    }
  }

  const mergedRawPath = new Uint8Array(count);
  let hasAnyPath = false;
  const lowerPropLayers: LayerGBuffer25D[] = [];

  for (let oi = 0; oi < orderedVisible.length; oi++) {
    const layer = orderedVisible[oi];
    if (layer.role === LayerRole.Path) {
      const pData = layer.pixels.data;
      for (let i = 0; i < count; i++) {
        if (!layer.foreground[i]) continue;
        // Over-water bridges/piers/stepping-stones (Path layer above Water layer) act as inner water obstacles
        if (waterMask[i] && oi > topWaterOrder[i]) {
          waterPropMask[i] = 1;
        }
        // General cross-layer background deduplication (zero color hardcodes):
        // If an unsplit 16x16 road autotile includes background ground pixels in its corners that match
        // the underlying Ground layer color at the same pixel, exclude them from the path mask.
        const gIdx = topGroundLayerIdx[i];
        if (gIdx >= 0 && topGroundZ[i] <= layer.zIndex) {
          const groundData = orderedVisible[gIdx].pixels.data;
          const at = i * 4;
          const diff =
            Math.abs(pData[at] - groundData[at]) +
            Math.abs(pData[at + 1] - groundData[at + 1]) +
            Math.abs(pData[at + 2] - groundData[at + 2]);
          if (diff <= 14) continue;
        }
        mergedRawPath[i] = 1;
        hasAnyPath = true;
      }
      // Elevated Path slabs (not resting on Ground) also project 2.5D shelter footprints when coupled
      if (enabled) {
        let hasElevatedPath = false;
        for (let i = 0; i < count; i++) {
          if (layer.foreground[i] && !groundMask[i]) {
            hasElevatedPath = true;
            break;
          }
        }
        if (hasElevatedPath) {
          accumulateGroundFootprint(layer, footprintStrength, contactAo);
        }
      }
    } else if (layer.role === LayerRole.WaterProp) {
      for (let i = 0; i < count; i++) {
        // Only WaterProps at or above the topmost visible Water layer cut inner shorelines!
        if (layer.foreground[i] && waterMask[i] && oi >= topWaterOrder[i]) {
          waterPropMask[i] = 1;
        }
      }
      if (enabled) {
        accumulateGroundFootprint(layer, footprintStrength, contactAo);
      }
    } else if (layer.role === LayerRole.Prop) {
      lowerPropLayers.push(layer);
      if (enabled) {
        accumulateGroundFootprint(layer, footprintStrength, contactAo);
      }
    } else if (layer.role === LayerRole.Canopy) {
      if (enabled) {
        accumulateGroundFootprint(layer, footprintStrength, contactAo, lowerPropLayers);
      }
    }
  }

  // Merge all visible Path contributions before EDT and single-pass smoothing (strictly order-independent!)
  if (hasAnyPath) {
    const roadEdgeDist = exactEuclideanDistanceTransform(width, height, (i) => !mergedRawPath[i]);
    let maxRoadHalfW = 4.0;
    for (let i = 0; i < count; i++) {
      if (mergedRawPath[i] && roadEdgeDist[i] > maxRoadHalfW) {
        maxRoadHalfW = roadEdgeDist[i];
      }
    }
    const roadScale = Math.max(4.5, Math.min(11.0, maxRoadHalfW * 0.85));
    for (let i = 0; i < count; i++) {
      if (!mergedRawPath[i]) continue;
      const d = roadEdgeDist[i];
      pathMask[i] = Math.min(0.88, 0.16 + 0.72 * Math.min(1.0, d / roadScale));
    }
    pathMask = boxMeanSeparable(pathMask, width, height, 1, toroidal);
  }

  // O(N) Meijster Exact Euclidean Distance Transform (with periodic toroidal wrapping when enabled):
  // Separate main land-bank distance (`landShoreDist`) from inner rock/bridge-piling distance (`propShoreDist`)
  // so small rocks or bridge posts in the water nucleate a tight, realistic 2-5px collar rather than giant 35px radar circles!
  const landShoreDist = exactEuclideanDistanceTransform(
    width,
    height,
    (i) => !waterMask[i],
    toroidal,
  );
  const hasWaterProps = enabled && waterPropMask.some((v) => v === 1);
  const propShoreDist = hasWaterProps
    ? exactEuclideanDistanceTransform(
        width,
        height,
        (i) => waterPropMask[i] === 1,
        toroidal,
      )
    : null;

  const shoreDistance = new Float32Array(count);
  let maxShoreDistance = 1.0;
  for (let i = 0; i < count; i++) {
    if (waterMask[i] && (!enabled || !waterPropMask[i])) {
      const dLand = landShoreDist[i];
      const pDist = propShoreDist ? propShoreDist[i] : dLand;
      const dProp = pDist <= 1.5 ? pDist : 1.5 + (pDist - 1.5) * 2.8;
      const d = Math.min(dLand, dProp);
      shoreDistance[i] = d;
      if (d > maxShoreDistance && d < 1e4) {
        maxShoreDistance = d;
      }
    } else {
      shoreDistance[i] = 0;
    }
  }

  return {
    groundMask,
    groundSupportEdge,
    waterMask,
    pathMask,
    shoreDistance,
    maxShoreDistance,
    footprintStrength,
    contactAo,
  };
}
