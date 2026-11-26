import { exactEuclideanDistanceTransform } from "../base/edt.js";
import { positiveMod } from "../base/hash.js";
import { boxMeanSeparable } from "../base/integral-image.js";
import {
  LayerRole,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
} from "../base/types.js";

const RAD_PER_DEGREE = Math.PI / 180;
const RAYMARCH_STEPS = 12;
const SHELTER_SMOOTH_RADIUS = 3;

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

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      const cSpanY = compMaxY[cid] - compMinY[cid] + 1;
      const baseY = cSpanY <= 110 ? compMaxY[cid] : localBaseY[i];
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

      // Ground contact AO right around the object's base contact (elevPx <= 6)
      if (elevPx <= 6) {
        const aoBase = isCanopy ? 0.45 : 0.38;
        if (aoBase > contactAo[gIdx]) contactAo[gIdx] = aoBase;
        if (groundY + 1 < height) {
          const g1 = (groundY + 1) * width + x;
          if (aoBase * 0.85 > contactAo[g1]) contactAo[g1] = aoBase * 0.85;
        }
        if (groundY + 2 < height) {
          const g2 = (groundY + 2) * width + x;
          if (aoBase * 0.5 > contactAo[g2]) contactAo[g2] = aoBase * 0.5;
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
export function computeCrossLayerCoupling(
  layers: readonly LayerGBuffer25D[],
  windAngleDeg: number,
  enabled = true,
  toroidal = false,
): CrossLayerCoupling {
  const width = layers[0].width;
  const height = layers[0].height;
  const count = width * height;

  let shelter: Float32Array = new Float32Array(count);
  let contactAo: Float32Array = new Float32Array(count);
  let pathMask: Float32Array = new Float32Array(count);
  const waterMask = new Uint8Array(count);
  const waterPropMask = new Uint8Array(count);
  const footprintStrength = new Float32Array(count);

  const groundLayer = layers.find((l) => l.visible && l.role === LayerRole.Ground);
  const groundData = groundLayer ? groundLayer.pixels.data : null;
  const waterLayer = layers.find((l) => l.visible && l.role === LayerRole.Water);
  const waterZ = waterLayer ? waterLayer.zIndex : -1;

  for (const layer of layers) {
    if (!layer.visible) continue;
    if (layer.role === LayerRole.Water) {
      for (let i = 0; i < count; i++) {
        // If a higher-Z Ground layer covers this water pixel (e.g. Tiny Swords grass island L1 over ocean L0),
        // it is land, not exposed water!
        if (
          layer.foreground[i] &&
          !(groundLayer && groundLayer.zIndex > layer.zIndex && groundLayer.foreground[i])
        ) {
          waterMask[i] = 1;
        }
      }
    }
  }

  for (const layer of layers) {
    if (!layer.visible) continue;
    if (layer.role === LayerRole.Path) {
      const pData = layer.pixels.data;
      const rawPath = new Uint8Array(count);
      const isOverWaterPath = layer.zIndex > waterZ;
      for (let i = 0; i < count; i++) {
        if (!layer.foreground[i]) continue;
        // Over-water bridges/piers/stepping-stones (Path layer above Water layer) act as inner water obstacles
        if (isOverWaterPath && waterMask[i]) {
          waterPropMask[i] = 1;
        }
        // General cross-layer background deduplication (zero color hardcodes):
        // If an unsplit 16x16 road autotile includes background ground pixels in its corners that match
        // the underlying Ground layer color at the same pixel, exclude them from the path mask.
        if (groundData && groundLayer && groundLayer.foreground[i]) {
          const at = i * 4;
          const diff =
            Math.abs(pData[at] - groundData[at]) +
            Math.abs(pData[at + 1] - groundData[at + 1]) +
            Math.abs(pData[at + 2] - groundData[at + 2]);
          if (diff <= 14) continue;
        }
        rawPath[i] = 1;
      }
      // Compute O(N) exact Euclidean distance from the road edge so road shoulders have low pathMask (0.18..0.45)
      // allowing snowdrifts to encroach onto road edges at Stage 2/3, while only the trodden center spine has 0.85!
      const roadEdgeDist = exactEuclideanDistanceTransform(width, height, (i) => !rawPath[i]);
      for (let i = 0; i < count; i++) {
        if (!rawPath[i]) continue;
        const d = roadEdgeDist[i];
        pathMask[i] = Math.min(0.88, 0.16 + 0.13 * d);
      }
      pathMask = boxMeanSeparable(pathMask, width, height, 1, toroidal);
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

  if (enabled) {
    const rad = windAngleDeg * RAD_PER_DEGREE;
    const wx = Math.cos(rad);
    const wy = -Math.sin(rad); // screen Y points down

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        let sh = footprintStrength[i] * 0.85;
        for (let step = 1; step <= RAYMARCH_STEPS; step++) {
          let sx = Math.round(x + wx * step);
          let sy = Math.round(y + wy * step);
          if (toroidal) {
            sx = positiveMod(sx, width);
            sy = positiveMod(sy, height);
          } else if (sx < 0 || sx >= width || sy < 0 || sy >= height) {
            break;
          }
          const fs = footprintStrength[sy * width + sx];
          if (fs > 0.15) {
            const atten = 1.0 - step / (RAYMARCH_STEPS + 1);
            sh = Math.max(sh, fs * atten * 0.9);
          }
        }
        shelter[i] = sh;
      }
    }

    // O(N) separable integral box mean filter for soft penumbra on both shelter and contactAo
    shelter = boxMeanSeparable(shelter, width, height, SHELTER_SMOOTH_RADIUS, toroidal);
    contactAo = boxMeanSeparable(contactAo, width, height, 1, toroidal);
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

  return {
    width,
    height,
    shelter,
    contactAo,
    pathMask,
    waterMask,
    shoreDistance,
    maxShoreDistance,
  };
}
