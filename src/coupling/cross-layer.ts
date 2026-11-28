import { exactEuclideanDistanceTransform } from "../base/edt.js";
import { positiveMod } from "../base/hash.js";
import { boxMeanSeparable } from "../base/integral-image.js";
import { symRound } from "../base/oklab-math.js";
import {
  LayerRole,
  SceneProjection,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
} from "../base/types.js";

const RAD_PER_DEGREE = Math.PI / 180;

/**
 * Project each 8-connected object's 2.5D vertical sprite silhouette onto the 2D ground plane (Z = 0).
 *
 * In 2.5D top-down oblique pixel art, `y_screen = Y_world - Z_world`:
 * the upper crown of a tree or roof of a tower is drawn at small `y_screen` because of its height `Z_world`,
 * NOT because it touches the ground behind the object.
 * Projecting each pixel `(x, y)` of component `c` (with base `y_max`) down to:
 *   `y_ground = round(y_max - footprintRatio * (y_max - y))`
 * anchors all wind shelter and contact AO strictly to the object's ground footprint around its base!
 */
function accumulateGroundFootprint(
  layer: LayerGBuffer25D,
  footprintStrength: Float32Array,
  contactAo: Float32Array,
): void {
  const { width, height, foreground } = layer;
  const count = width * height;
  const compMap = new Int32Array(count).fill(-1);
  const compMinY: number[] = [];
  const compMaxY: number[] = [];
  const queue = new Int32Array(count);

  for (let i = 0; i < count; i++) {
    if (!foreground[i] || compMap[i] >= 0) continue;
    const cid = compMaxY.length;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = i;
    compMap[i] = cid;
    let minY = (i / width) | 0;
    let maxY = minY;

    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cx = cur % width;
      const cy = (cur / width) | 0;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          if (foreground[ni] && compMap[ni] < 0) {
            compMap[ni] = cid;
            queue[qTail++] = ni;
          }
        }
      }
    }
    compMinY.push(minY);
    compMaxY.push(maxY);
  }

  // Also compute column-local bottom base `localBaseY` for wide tiled forest strips (> 110px tall)
  const localBaseY = new Int16Array(count);
  for (let x = 0; x < width; x++) {
    let curBase = height - 1;
    for (let y = height - 1; y >= 0; y--) {
      const i = y * width + x;
      if (!foreground[i]) {
        curBase = Math.max(0, y - 1);
      } else {
        if (y === height - 1 || !foreground[(y + 1) * width + x]) {
          curBase = y;
        }
        localBaseY[i] = curBase;
      }
    }
  }

  const isCanopy = layer.role === LayerRole.Canopy;
  // Ground depth of the footprint relative to sprite height:
  // A tall 2.5D tree/tower extends mostly in +Z; its ground-plane depth is ~24% of its vertical sprite height.
  const footprintDepthRatio = isCanopy ? 0.24 : 0.18;
  const baseWeight = isCanopy ? 0.92 : 0.78;

  // Smooth transition between component-global base and column-local base across tall multi-tree groves
  // (eliminates any sudden shadow-anchor jump at a hardcoded height cutoff!)
  const mergedGroveMinH = Math.max(52, Math.round(height * 0.28));
  const mergedGroveMaxH = Math.max(84, Math.round(height * 0.45));
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      const cSpanY = compMaxY[cid] - compMinY[cid] + 1;
      const groveBlend = Math.max(
        0,
        Math.min(1, (cSpanY - mergedGroveMinH) / Math.max(12, mergedGroveMaxH - mergedGroveMinH)),
      );
      const baseY = compMaxY[cid] * (1 - groveBlend) + localBaseY[i] * groveBlend;
      const elevPx = Math.max(0, baseY - y);

      // Ignore the very top narrow spire/sword-tip pixels (top 25% of tall sprites) so thin tips don't widen the ground footprint
      if (cSpanY > 24 && elevPx > cSpanY * 0.75) continue;

      const groundY = Math.min(
        height - 1,
        Math.max(0, Math.round(baseY - footprintDepthRatio * elevPx)),
      );
      const gIdx = groundY * width + x;
      // Pixels closer to the lower boughs / base contribute strongest to ground shelter
      const elevAtten = 1.0 - Math.min(0.65, (elevPx / Math.max(12, cSpanY)) * 0.65);
      const strength = baseWeight * elevAtten;
      if (strength > footprintStrength[gIdx]) {
        footprintStrength[gIdx] = strength;
      }

      // Ground contact AO right around every grounded object's actual local base contact
      // (skip airborne/floating layers where `grounded === false`!)
      if (layer.grounded !== false) {
        const localElev = Math.max(0, localBaseY[i] - y);
        if (localElev <= 4) {
          const aoBase = isCanopy ? 0.34 : 0.32;
          const aoY = Math.min(height - 1, localBaseY[i]);
          const a0 = aoY * width + x;
          if (aoBase > contactAo[a0]) contactAo[a0] = aoBase;
          if (aoY + 1 < height) {
            const a1 = (aoY + 1) * width + x;
            if (aoBase * 0.85 > contactAo[a1]) contactAo[a1] = aoBase * 0.85;
          }
          if (aoY + 2 < height) {
            const a2 = (aoY + 2) * width + x;
            if (aoBase * 0.55 > contactAo[a2]) contactAo[a2] = aoBase * 0.55;
          }
        }
      }
    }
  }
}

/**
 * Compute Cross-Layer 2.5D Spatial Coupling across the layer stack:
 * 1. Ground-Plane Projected 2.5D Wind/Light Shelter (`shelter`) cast from the 2.5D ground footprints
 *    of Canopy & Prop layers onto lower layers, smoothed in O(N) via separable integral box filter.
 * 2. Cross-layer Ground Contact Ambient Occlusion (`contactAo`) around object bases.
 * 3. Cross-layer Shoreline Exact Euclidean Distance Field (`shoreDistance`) in O(N) via Meijster EDT,
 *    treating `WaterProp` layers (e.g. rocks, shrines, piers inside water) as inner shorelines.
 */
export const DEFAULT_WIND_STRENGTH = 0.35;
export const DEFAULT_WIND_SCATTER = 0.68;

/**
 * Resolve the unified dimensionless horizontal-to-vertical incoming precipitation slope (`dx / dy`)
 * from meteorological incoming azimuth (`windAngleDeg`: 0 = from right, 90 = vertical, 135 = from top-left)
 * and dimensionless `windStrength` in [0, 1] (`0` = strict calm vertical fall).
 */
export function resolveIncidentSnowSlope(
  windAngleDeg: number,
  windStrength = DEFAULT_WIND_STRENGTH,
): number {
  const w = Math.max(
    0,
    Math.min(1, Number.isFinite(windStrength) ? windStrength : DEFAULT_WIND_STRENGTH),
  );
  const cosW = Math.cos(windAngleDeg * RAD_PER_DEGREE);
  if (w <= 1e-4 || Math.abs(cosW) <= 1e-5) return 0;
  return 1.05 * w * cosW;
}

export function computeCrossLayerCoupling(
  layers: readonly LayerGBuffer25D[],
  windAngleDeg: number,
  enabled = true,
  toroidal = false,
  projection: SceneProjection = SceneProjection.Auto,
  windStrength = DEFAULT_WIND_STRENGTH,
): CrossLayerCoupling {
  const width = layers[0].width;
  const height = layers[0].height;
  const count = width * height;

  let shelter: Float32Array = new Float32Array(count);
  let contactAo: Float32Array = new Float32Array(count);
  let pathMask: Float32Array = new Float32Array(count);
  const groundMask = new Uint8Array(count);
  const waterMask = new Uint8Array(count);
  const waterPropMask = new Uint8Array(count);
  const footprintStrength = new Float32Array(count);

  // Resolve all terrain masks in strict ascending `zIndex` order so results are invariant to input array order!
  const orderedVisible = layers
    .filter((l) => l.visible)
    .sort((a, b) => a.zIndex - b.zIndex);
  const topGroundZ = new Float64Array(count).fill(-Infinity);
  const topGroundLayerIdx = new Int32Array(count).fill(-1);
  const topWaterZ = new Float64Array(count).fill(-Infinity);

  for (let oi = 0; oi < orderedVisible.length; oi++) {
    const layer = orderedVisible[oi];
    if (layer.role === LayerRole.Ground) {
      const z = layer.zIndex;
      for (let i = 0; i < count; i++) {
        if (layer.foreground[i]) {
          groundMask[i] = 1;
          if (z >= topGroundZ[i]) {
            topGroundZ[i] = z;
            topGroundLayerIdx[i] = oi;
          }
        }
      }
    } else if (layer.role === LayerRole.Water) {
      const z = layer.zIndex;
      for (let i = 0; i < count; i++) {
        if (layer.foreground[i] && z >= topWaterZ[i]) {
          topWaterZ[i] = z;
        }
      }
    }
  }
  for (let i = 0; i < count; i++) {
    // Exposed water exists wherever a visible Water layer is NOT occluded by a strictly higher-Z Ground layer.
    if (topWaterZ[i] > -Infinity && !(topGroundZ[i] > topWaterZ[i])) {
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

  for (const layer of orderedVisible) {
    if (layer.role === LayerRole.Path) {
      const pData = layer.pixels.data;
      for (let i = 0; i < count; i++) {
        if (!layer.foreground[i]) continue;
        // Over-water bridges/piers/stepping-stones (Path layer above Water layer) act as inner water obstacles
        if (waterMask[i] && layer.zIndex > topWaterZ[i]) {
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
        if (layer.foreground[i]) {
          waterPropMask[i] = 1;
        }
      }
      if (enabled) {
        accumulateGroundFootprint(layer, footprintStrength, contactAo);
      }
    } else if (layer.role === LayerRole.Prop || layer.role === LayerRole.Canopy) {
      if (enabled) {
        accumulateGroundFootprint(layer, footprintStrength, contactAo);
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

  if (enabled) {
    // Scale horizontal shelter ray direction and length continuously with `windStrength`
    // (0 = strict calm vertical overhead shelter, 0.35 = full default wind shelter, zero discontinuity near 0!)
    const effW = Math.max(
      0,
      Math.min(1, Number.isFinite(windStrength) ? windStrength : DEFAULT_WIND_STRENGTH),
    );
    const windScale = Math.min(1, effW / DEFAULT_WIND_STRENGTH);
    const rad = windAngleDeg * RAD_PER_DEGREE;
    const rawWx = windScale <= 1e-4 ? 0 : Math.cos(rad) * windScale;
    const rawWy = windScale <= 1e-4 ? -1 : -Math.sin(rad) * windScale - (1 - windScale);
    const rLen = Math.hypot(rawWx, rawWy) || 1;
    const wx = rawWx / rLen;
    const wy = rawWy / rLen;
    const minDim = Math.min(width, height);
    const baseSteps = Math.max(6, Math.min(24, Math.round(minDim * 0.047)));
    const raymarchSteps = Math.max(4, Math.round(baseSteps * (0.45 + 0.55 * windScale)));
    const shelterSmoothRadius = Math.max(2, Math.min(6, Math.round(minDim * 0.012)));

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        let sh = footprintStrength[i] * 0.85;
        for (let step = 1; step <= raymarchSteps; step++) {
          let sx = symRound(x + wx * step);
          let sy = symRound(y + wy * step);
          if (toroidal) {
            sx = positiveMod(sx, width);
            sy = positiveMod(sy, height);
          } else if (sx < 0 || sx >= width || sy < 0 || sy >= height) {
            break;
          }
          const fs = footprintStrength[sy * width + sx];
          if (fs > 0.15) {
            const atten = 1.0 - step / (raymarchSteps + 1);
            sh = Math.max(sh, fs * atten * 0.9);
          }
        }
        shelter[i] = sh;
      }
    }

    // O(N) separable integral box mean filter for soft penumbra on both shelter and contactAo
    shelter = boxMeanSeparable(shelter, width, height, shelterSmoothRadius, toroidal);
    contactAo = boxMeanSeparable(contactAo, width, height, Math.max(1, shelterSmoothRadius - 1), toroidal);
  }

  // O(N) Meijster Exact Euclidean Distance Transform:
  // Separate main land-bank distance (`landShoreDist`) from inner rock/bridge-piling distance (`propShoreDist`)
  // so small rocks or bridge posts in the water nucleate a tight, realistic 2-5px collar rather than giant 35px radar circles!
  const landShoreDist = exactEuclideanDistanceTransform(width, height, (i) => !waterMask[i]);
  const hasWaterProps = enabled && waterPropMask.some((v) => v === 1);
  const propShoreDist = hasWaterProps
    ? exactEuclideanDistanceTransform(width, height, (i) => waterPropMask[i] === 1)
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

  // Per-layer directional incident occlusion in strictly O(W * H) per target layer!
  // Solid physical occluders include ALL strictly higher-Z `Prop`, `Canopy`, `WaterProp`, and `Path` layers.
  // - In `SideView`: exact O(N) Bresenham parallel-ray transport top-to-bottom along the unified incoming
  //   gravity+wind direction `(slopeX, -1)` with zero arbitrary distance cutoff or fade-out!
  // - In `TopDown`: direct overhead overlap (`higherMask[i] === 1`) + tight 6px local overhang umbra
  //   on object layers (never casting unbounded vertical stripes across a 2D top-down ground map!).
  const slopeX = resolveIncidentSnowSlope(windAngleDeg, windStrength);
  const isSolidOccluderRole = (role: LayerRole): boolean =>
    role === LayerRole.Prop ||
    role === LayerRole.Canopy ||
    role === LayerRole.WaterProp ||
    role === LayerRole.Path;

  const layerIncidentOcclusion: Float32Array[] = layers.map((targetLayer) => {
    const occ = new Float32Array(count);
    if (!enabled || targetLayer.role === LayerRole.Backdrop) return occ;
    const higherMask = new Uint8Array(count);
    let hasHigher = false;
    for (const other of layers) {
      if (
        !other.visible ||
        other.zIndex <= targetLayer.zIndex ||
        !isSolidOccluderRole(other.role)
      ) {
        continue;
      }
      for (let i = 0; i < count; i++) {
        if (other.foreground[i]) {
          higherMask[i] = 1;
          hasHigher = true;
        }
      }
    }
    if (!hasHigher) return occ;

    if (resolvedProjection === SceneProjection.SideView) {
      // Exact O(W * H) Bresenham parallel-ray transport (zero per-pixel vertical raymarch loop!)
      const blocked = new Uint8Array(count);
      for (let x = 0; x < width; x++) {
        blocked[x] = higherMask[x];
      }
      for (let y = 1; y < height; y++) {
        const shift = symRound(slopeX * y) - symRound(slopeX * (y - 1));
        const row = y * width;
        const prevRow = (y - 1) * width;
        for (let x = 0; x < width; x++) {
          if (higherMask[row + x]) {
            blocked[row + x] = 1;
            continue;
          }
          let upX = x + shift;
          if (toroidal) {
            upX = positiveMod(upX, width);
            blocked[row + x] = blocked[prevRow + upX];
          } else if (upX >= 0 && upX < width) {
            blocked[row + x] = blocked[prevRow + upX];
          }
        }
      }
      for (let i = 0; i < count; i++) {
        if (targetLayer.foreground[i] && blocked[i]) {
          occ[i] = 1.0;
        }
      }
    } else {
      // TopDown oblique projection: direct overhead overlap + bounded local overhang umbra (no map-spanning stripes)
      const isFlatReceiver =
        targetLayer.role === LayerRole.Ground || targetLayer.role === LayerRole.Path;
      if (isFlatReceiver) {
        for (let i = 0; i < count; i++) {
          if (targetLayer.foreground[i] && higherMask[i]) {
            occ[i] = 1.0;
          }
        }
      } else {
        // Bounded 6-row O(N) transport for immediate overhanging canopies/eaves directly above a Prop/WaterProp
        const dist = new Uint8Array(count).fill(255);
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
        for (let i = 0; i < count; i++) {
          if (!targetLayer.foreground[i]) continue;
          const d = dist[i];
          if (d === 0) occ[i] = 1.0;
          else if (d <= 6) occ[i] = Math.max(0.25, 1.0 - d / 7.0);
        }
      }
    }
    return occ;
  });

  // Precompute cached O(W * H) SideView highest-Z solid occluder depth map along the incoming fall ray
  // in-place using a single Float64Array (exact for negative, fractional, sparse, and large zIndex values;
  // zero per-frame allocation during animated evaluation).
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

  return {
    width,
    height,
    shelter,
    contactAo,
    pathMask,
    groundMask,
    groundSupportEdge,
    waterMask,
    shoreDistance,
    maxShoreDistance,
    projection: resolvedProjection,
    layerIncidentOcclusion,
    sideViewMaxOccluderZ,
  };
}
