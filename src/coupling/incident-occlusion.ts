import { positiveMod } from "../base/hash.js";
import { symRound } from "../base/oklab-math.js";
import {
  LayerRole,
  SceneProjection,
  type LayerGBuffer25D,
} from "../base/types/index.js";
import { resolveIncidentSnowSlope } from "./wind.js";

function isSolidOccluderRole(role: LayerRole): boolean {
  return (
    role === LayerRole.Prop ||
    role === LayerRole.Canopy ||
    role === LayerRole.WaterProp ||
    role === LayerRole.Path
  );
}

/**
 * Resolve scene projection (`SideView` vs `TopDown`) and compute per-layer directional incident
 * occlusion in strictly O(L * W * H) total time.
 */
export function computeLayerIncidentOcclusion(
  layers: readonly LayerGBuffer25D[],
  groundMask: Uint8Array,
  waterMask: Uint8Array,
  projection: SceneProjection,
  windAngleDeg: number,
  windStrength: number,
  enabled: boolean,
  toroidal: boolean,
): {
  readonly projection: SceneProjection.SideView | SceneProjection.TopDown;
  readonly layerIncidentOcclusion: readonly Float32Array[];
  readonly sideViewMaxOccluderZ: Float64Array | null;
} {
  const width = layers[0].width;
  const height = layers[0].height;
  const count = width * height;

  // Resolve scene projection: explicit caller choice wins; `Auto` infers `TopDown` when declared
  // Ground/Water forms a continuous terrain plane reaching the top viewport edge, else `SideView`.
  let resolvedProjection: SceneProjection.SideView | SceneProjection.TopDown;
  if (projection === SceneProjection.SideView || projection === SceneProjection.TopDown) {
    resolvedProjection = projection;
  } else {
    let terrainPx = 0;
    let topRowTerrainPx = 0;
    for (let i = 0; i < count; i++) {
      if (groundMask[i] || waterMask[i]) {
        terrainPx++;
        if (i < width) topRowTerrainPx++;
      }
    }
    resolvedProjection =
      terrainPx >= count * 0.5 && topRowTerrainPx >= width * 0.5
        ? SceneProjection.TopDown
        : SceneProjection.SideView;
  }

  // Per-layer directional incident occlusion in strictly O(L * W * H) total (eliminating O(L^2) rescans!):
  // Solid physical occluders include ALL strictly higher-Z `Prop`, `Canopy`, `WaterProp`, and `Path` layers.
  // - In `SideView`: compute the transported highest-Z solid occluder depth map ONCE, then compare
  //   `sideViewMaxOccluderZ[i] > targetLayer.zIndex` per receiver in O(1).
  // - In `TopDown`: sweep descending Z groups, merging each occluder mask once into `higherMask`.
  const slopeX = resolveIncidentSnowSlope(windAngleDeg, windStrength);

  let sideViewMaxOccluderZ: Float64Array | null = null;
  if (enabled && resolvedProjection === SceneProjection.SideView) {
    const maxZMap = new Float64Array(count).fill(-Infinity);
    let anySolid = false;
    for (const layer of layers) {
      if (!layer.visible || !isSolidOccluderRole(layer.role)) continue;
      const z = layer.zIndex;
      for (let i = 0; i < count; i++) {
        if (layer.foreground[i] && z > maxZMap[i]) {
          maxZMap[i] = z;
          anySolid = true;
        }
      }
    }
    if (anySolid) {
      for (let y = 1; y < height; y++) {
        const shift = symRound(slopeX * y) - symRound(slopeX * (y - 1));
        const row = y * width;
        const prevRow = (y - 1) * width;
        for (let x = 0; x < width; x++) {
          const upX = toroidal ? positiveMod(x + shift, width) : x + shift;
          if (upX >= 0 && upX < width) {
            const prevZ = maxZMap[prevRow + upX];
            if (prevZ > maxZMap[row + x]) maxZMap[row + x] = prevZ;
          }
        }
      }
      sideViewMaxOccluderZ = maxZMap;
    }
  }

  const layerIncidentOcclusion: Float32Array[] = layers.map(() => new Float32Array(count));
  if (enabled) {
    if (resolvedProjection === SceneProjection.SideView) {
      if (sideViewMaxOccluderZ) {
        for (let lIdx = 0; lIdx < layers.length; lIdx++) {
          const targetLayer = layers[lIdx];
          if (targetLayer.role === LayerRole.Backdrop) continue;
          const occ = layerIncidentOcclusion[lIdx];
          const targetZ = targetLayer.zIndex;
          for (let i = 0; i < count; i++) {
            if (targetLayer.foreground[i] && sideViewMaxOccluderZ[i] > targetZ) {
              occ[i] = 1.0;
            }
          }
        }
      }
    } else {
      const indicesDesc = layers
        .map((_, idx) => idx)
        .sort((a, b) => layers[b].zIndex - layers[a].zIndex);
      const higherMask = new Uint8Array(count);
      let hasHigher = false;
      const dist = new Uint8Array(count);
      let distDirty = true;

      for (let gi = 0; gi < indicesDesc.length; ) {
        const groupZ = layers[indicesDesc[gi]].zIndex;
        let gj = gi;
        while (gj < indicesDesc.length && layers[indicesDesc[gj]].zIndex === groupZ) gj++;

        if (hasHigher) {
          for (let k = gi; k < gj; k++) {
            const lIdx = indicesDesc[k];
            const targetLayer = layers[lIdx];
            if (targetLayer.role === LayerRole.Backdrop) continue;
            const occ = layerIncidentOcclusion[lIdx];
            const isFlatReceiver =
              targetLayer.role === LayerRole.Ground || targetLayer.role === LayerRole.Path;
            if (isFlatReceiver) {
              for (let i = 0; i < count; i++) {
                if (targetLayer.foreground[i] && higherMask[i]) occ[i] = 1.0;
              }
            } else {
              if (distDirty) {
                dist.fill(255);
                for (let x = 0; x < width; x++) {
                  if (higherMask[x]) dist[x] = 0;
                }
                for (let y = 1; y < height; y++) {
                  const shift = symRound(slopeX * y) - symRound(slopeX * (y - 1));
                  const row = y * width;
                  const prevRow = (y - 1) * width;
                  for (let x = 0; x < width; x++) {
                    if (higherMask[row + x]) {
                      dist[row + x] = 0;
                      continue;
                    }
                    const upX = toroidal ? positiveMod(x + shift, width) : x + shift;
                    if (upX >= 0 && upX < width) {
                      const pd = dist[prevRow + upX];
                      if (pd < 6) dist[row + x] = pd + 1;
                    }
                  }
                }
                distDirty = false;
              }
              for (let i = 0; i < count; i++) {
                if (!targetLayer.foreground[i]) continue;
                const d = dist[i];
                if (d === 0) occ[i] = 1.0;
                else if (d <= 6) occ[i] = Math.max(0.25, 1.0 - d / 7.0);
              }
            }
          }
        }

        for (let k = gi; k < gj; k++) {
          const other = layers[indicesDesc[k]];
          if (!other.visible || !isSolidOccluderRole(other.role)) continue;
          let added = false;
          for (let i = 0; i < count; i++) {
            if (other.foreground[i] && !higherMask[i]) {
              higherMask[i] = 1;
              added = true;
            }
          }
          if (added) {
            hasHigher = true;
            distDirty = true;
          }
        }
        gi = gj;
      }
    }
  }

  return {
    projection: resolvedProjection,
    layerIncidentOcclusion,
    sideViewMaxOccluderZ,
  };
}
