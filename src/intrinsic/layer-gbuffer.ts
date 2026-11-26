import {
  assertPixelBuffer,
  createNormalMapGenerator,
  LightingMapRegionMode,
  NormalMapPreset,
  paintedLightSignal as computePaintedLightSignal,
  segmentLightingMapSource,
  UINT8_MAX,
} from "@xprite/lighter";
import {
  LayerRole,
  type ClusterRegion,
  type LayerGBuffer25D,
  type Rgba,
  type SceneLayerInput,
} from "../base/types.js";

const DEFAULT_OUTLINE_COLOR: Rgba = [32, 34, 46, 255];
const MIN_LUMINANCE_RANGE = 0.04;
const CLUMP_LUMINANCE_JUMP = 0.11;
const CLUMP_NORMAL_Y_THRESHOLD = 0.3;
const CLUMP_CAVITY_THRESHOLD = 0.2;
const LEDGE_NORMAL_Y_THRESHOLD = 0.24;
const MIN_ADAPTIVE_CAP = 1.6;
const MAX_ADAPTIVE_CAP = 4.8;
const MAX_LEDGE_RUN = 99;

function presetForRole(role: LayerRole): NormalMapPreset {
  switch (role) {
    case LayerRole.Ground:
    case LayerRole.Water:
    case LayerRole.Path:
      return NormalMapPreset.Terrain;
    case LayerRole.Canopy:
    case LayerRole.Prop:
    case LayerRole.WaterProp:
    case LayerRole.Auto:
      return NormalMapPreset.Object;
  }
}

function inferLayerRole(input: SceneLayerInput): LayerRole {
  if (input.role && input.role !== LayerRole.Auto) return input.role;
  const idLower = `${input.id} ${input.name ?? ""}`.toLowerCase();
  if (
    idLower.includes("water") &&
    (idLower.includes("prop") || idLower.includes("rock") || idLower.includes("shrine"))
  ) {
    return LayerRole.WaterProp;
  }
  if (
    idLower.includes("water") ||
    idLower.includes("pond") ||
    idLower.includes("lake") ||
    idLower.includes("ocean")
  ) {
    return LayerRole.Water;
  }
  if (idLower.includes("path") || idLower.includes("road") || idLower.includes("bridge")) {
    return LayerRole.Path;
  }
  if (
    idLower.includes("canopy") ||
    idLower.includes("foliage") ||
    idLower.includes("tree") ||
    idLower.includes("roof")
  ) {
    return LayerRole.Canopy;
  }
  if (
    idLower.includes("ground") ||
    idLower.includes("floor") ||
    idLower.includes("grass") ||
    idLower.includes("terrain")
  ) {
    return LayerRole.Ground;
  }
  const { width, height, data } = input.pixels;
  const count = width * height;
  let opaque = 0;
  for (let i = 0; i < count; i++) {
    if (data[i * 4 + 3] > 0) opaque++;
  }
  return opaque >= count * 0.92 ? LayerRole.Ground : LayerRole.Prop;
}

/**
 * Reconstruct the 2.5D Intrinsic G-Buffer for a single layer directly from `@xprite/lighter`'s
 * native Float32 `generateGeometry()` output (avoiding duplicate segmentation, distance fields,
 * and 8-bit normal quantization loss).
 */
export function reconstructLayerGBuffer25D(
  input: SceneLayerInput,
  index = 0,
): LayerGBuffer25D {
  assertPixelBuffer(input.pixels, `layer(${input.id}).pixels`);
  const { width, height, data } = input.pixels;
  const count = width * height;
  const role = inferLayerRole(input);
  const isFlatRole =
    role === LayerRole.Ground || role === LayerRole.Water || role === LayerRole.Path;

  let fg: Uint8Array;
  let foregroundArea: number;
  let lum: Float32Array;
  let minLum: number;
  let maxLum: number;
  let lumRange: number;
  let labels: Int32Array;
  let clusters: ClusterRegion[];
  let thinOutline: Uint8Array;
  let silhouetteDistance: Float32Array;
  let paintedSignal: Float32Array;
  let estimatedLightAngle: number | null;
  let heightField: Float32Array;
  let normalMap: LayerGBuffer25D["normalMap"];
  const normalX = new Float32Array(count);
  const normalY = new Float32Array(count);
  const normalZ = new Float32Array(count);

  if (isFlatRole) {
    // Fast flat-terrain path for Ground, Water, and Path layers
    const segmented = segmentLightingMapSource(input.pixels, LightingMapRegionMode.ExactRgb);
    fg = segmented.fg;
    foregroundArea = segmented.foregroundArea;
    lum = segmented.lum;
    minLum = Number.isFinite(segmented.lo) ? segmented.lo : 0;
    maxLum = Number.isFinite(segmented.hi) ? segmented.hi : 1;
    lumRange = Math.max(MIN_LUMINANCE_RANGE, maxLum - minLum);
    labels = segmented.labels;
    clusters = [];
    thinOutline = new Uint8Array(count);
    silhouetteDistance = new Float32Array(count);
    paintedSignal =
      foregroundArea > 0
        ? computePaintedLightSignal(width, height, fg, foregroundArea, lum)
        : new Float32Array(count);
    estimatedLightAngle = null;
    heightField = new Float32Array(count);

    const nmData = new Uint8ClampedArray(count * 4);
    for (let i = 0; i < count; i++) {
      if (!fg[i]) continue;
      const normL = (lum[i] - minLum) / lumRange;
      heightField[i] =
        1.2 * (0.55 * normL + 0.45 * Math.max(0, Math.min(1, 0.5 + paintedSignal[i] * 2.2)));
      normalZ[i] = 1;
      const at = i * 4;
      nmData[at] = 128;
      nmData[at + 1] = 128;
      nmData[at + 2] = 255;
      nmData[at + 3] = data[at + 3];
    }
    normalMap = { width, height, data: nmData };
  } else {
    // Full 2.5D Intrinsic Geometry directly from @xprite/lighter's native Float32 buffers!
    const geom = createNormalMapGenerator(input.pixels).generateGeometry({
      preset: presetForRole(role),
      shapeStrength: 110,
      normalStrength: 100,
      smoothing: 2,
      facets: 35,
      mergeOutlines: true,
      paintedLightInfluence: 65,
    });

    const seg = geom.segmented;
    fg = seg.fg;
    foregroundArea = seg.foregroundArea;
    lum = seg.lum;
    minLum = Number.isFinite(seg.lo) ? seg.lo : 0;
    maxLum = Number.isFinite(seg.hi) ? seg.hi : 1;
    lumRange = Math.max(MIN_LUMINANCE_RANGE, maxLum - minLum);
    labels = seg.labels;
    thinOutline = geom.thinOutline;
    silhouetteDistance = geom.silhouetteDistance;
    paintedSignal = geom.lightSignal;
    estimatedLightAngle = geom.paintedLight?.angle ?? null;
    heightField = geom.heightField;
    normalMap = geom.normalMap;

    clusters = seg.clusters.map((raw, id) => {
      let minX = width,
        maxX = 0,
        minY = height,
        maxY = 0,
        sumX = 0,
        sumY = 0;
      for (const p of raw.pixels) {
        const px = p % width;
        const py = (p / width) | 0;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
        sumX += px;
        sumY += py;
      }
      const len = Math.max(1, raw.pixels.length);
      return {
        id,
        pixels: raw.pixels,
        luminance: raw.value,
        minX,
        maxX,
        minY,
        maxY,
        centroidX: sumX / len,
        centroidY: sumY / len,
        spanY: Math.max(1, maxY - minY + 1),
      };
    });

    // Blend @xprite/lighter's native Float32 faceted directions with local height relief gradient
    const dirs = geom.directions;
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!fg[i]) continue;
        const hC = heightField[i];
        const hL = x > 0 && fg[i - 1] ? heightField[i - 1] : hC;
        const hR = x < width - 1 && fg[i + 1] ? heightField[i + 1] : hC;
        const hU = y > 0 && fg[i - width] ? heightField[i - width] : hC;
        const hD = y < height - 1 && fg[i + width] ? heightField[i + width] : hC;
        const gx = -(hR - hL) * 1.1;
        const gy = (hD - hU) * 1.1;
        const bx = 0.6 * dirs[i * 3] + 0.4 * gx;
        const by = 0.6 * dirs[i * 3 + 1] + 0.4 * gy;
        const bz = 0.6 * dirs[i * 3 + 2] + 0.4;
        const len = Math.hypot(bx, by, bz) || 1;
        normalX[i] = bx / len;
        normalY[i] = by / len;
        normalZ[i] = bz / len;
      }
    }
  }

  // Extract dominant dark outline color from thinOutline mask
  let outlineR = 0,
    outlineG = 0,
    outlineB = 0,
    outlineCount = 0;
  for (let i = 0; i < count; i++) {
    if (thinOutline[i]) {
      const at = i * 4;
      outlineR += data[at];
      outlineG += data[at + 1];
      outlineB += data[at + 2];
      outlineCount++;
    }
  }
  const dominantOutlineColor: Rgba =
    outlineCount > 0
      ? [
          Math.round(outlineR / outlineCount),
          Math.round(outlineG / outlineCount),
          Math.round(outlineB / outlineCount),
          UINT8_MAX,
        ]
      : DEFAULT_OUTLINE_COLOR;

  // Mean Curvature kappa = div(N) and Cavity Occlusion C(x, y)
  const curvature = new Float32Array(count);
  const cavity = new Float32Array(count);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!fg[i]) continue;
      const nL = x > 0 && fg[i - 1] ? normalX[i - 1] : normalX[i];
      const nR = x < width - 1 && fg[i + 1] ? normalX[i + 1] : normalX[i];
      const nU = y > 0 && fg[i - width] ? normalY[i - width] : normalY[i];
      const nD = y < height - 1 && fg[i + width] ? normalY[i + width] : normalY[i];
      const divN = (nR - nL - (nD - nU)) * 0.85;
      curvature[i] = Math.max(-1, Math.min(1, divN));
      const crevice = Math.max(0, -paintedSignal[i] * 3.1);
      cavity[i] = Math.max(0, Math.min(1, 0.55 * crevice + 0.45 * Math.max(0, -curvature[i])));
    }
  }

  // Compute 2.5D Surface Ledge Rows, Scale-Adaptive Cap Depth, and Particle Collision Ledges
  const ledgeRows = new Float32Array(count).fill(MAX_LEDGE_RUN);
  const maxCapDepth = new Float32Array(count).fill(3.0);
  const collisionLedge = new Uint8Array(count);

  for (let x = 0; x < width; x++) {
    let run = MAX_LEDGE_RUN;
    let currentCap = 3.0;
    for (let y = 0; y < height; y++) {
      const i = y * width + x;
      if (!fg[i]) {
        run = MAX_LEDGE_RUN;
        continue;
      }

      // Measure how many consecutive non-outline foreground pixels exist from `y` downward in this column
      let nonOutlineBelow = 0;
      for (let ky = y; ky < Math.min(height, y + 28); ky++) {
        const ki = ky * width + x;
        if (!fg[ki] || thinOutline[ki]) break;
        nonOutlineBelow++;
      }

      // Compute scale-adaptive cap depth from the largest cluster in the next 5px below the outline
      // (so a 1-2px top outline or anti-aliasing rim cluster never shrinks `maxCapDepth` to 2.4px!).
      let maxLocalSpan = clusters[labels[i]] ? clusters[labels[i]].spanY : 4;
      for (let ky = y + 1; ky <= Math.min(height - 1, y + 5); ky++) {
        const ki = ky * width + x;
        if (!fg[ki]) break;
        const cSpan = clusters[labels[ki]] ? clusters[labels[ki]].spanY : 4;
        if (cSpan > maxLocalSpan) maxLocalSpan = cSpan;
      }
      const effectiveSpan = Math.max(Math.min(24, nonOutlineBelow), Math.min(36, maxLocalSpan));
      const adaptiveD = Math.max(
        MIN_ADAPTIVE_CAP,
        Math.min(MAX_ADAPTIVE_CAP, 1.35 + Math.sqrt(effectiveSpan) * 0.58),
      );

      const topBoundary = y === 0 || !fg[i - width];
      // Crossing an internal top dark outline of a front dome/sprite overlapping in front of a back sprite:
      // Must span at least 5 columns horizontally (dx = -2..+2 within y-2..y) and have >= 11px of non-outline body below
      // so tiny 2-3px decorative dark leaf marks (like Mystic Woods' center leaf notch) never false-trigger!
      const hasOutlineNear = (colX: number): boolean => {
        if (colX < 0 || colX >= width) return false;
        for (let oy = Math.max(0, y - 2); oy <= Math.min(height - 1, y); oy++) {
          if (thinOutline[oy * width + colX] === 1) return true;
        }
        return false;
      };
      const internalTopOutline =
        !topBoundary &&
        y >= 1 &&
        thinOutline[i - width] === 1 &&
        thinOutline[i] === 0 &&
        nonOutlineBelow >= 11 &&
        hasOutlineNear(x - 1) &&
        hasOutlineNear(x + 1) &&
        hasOutlineNear(x - 2) &&
        hasOutlineNear(x + 2);

      // Crossing a horizontal/arched dark shadow valley between an upper clump and a lower clump:
      // Must span at least 5 columns horizontally (dx = -2..+2) so 1-3px decorative leaf dots or `v` marks
      // inside a tree crown never false-trigger, while true secondary domes/boughs (>= 8px wide) always trigger!
      const isDarkCreaseAboveAt = (colX: number): boolean => {
        if (colX < 0 || colX >= width || y < 3) return false;
        const idx1 = (y - 1) * width + colX;
        const idx2 = (y - 2) * width + colX;
        const idx3 = (y - 3) * width + colX;
        const vLum = Math.min(
          fg[idx1] ? lum[idx1] : 1,
          fg[idx2] ? lum[idx2] : 1,
          fg[idx3] ? lum[idx3] : 1,
        );
        const hasCav =
          (fg[idx1] === 1 && cavity[idx1] > CLUMP_CAVITY_THRESHOLD) ||
          (fg[idx2] === 1 && cavity[idx2] > CLUMP_CAVITY_THRESHOLD);
        return (
          lum[i] - vLum > CLUMP_LUMINANCE_JUMP ||
          (normalY[i] > CLUMP_NORMAL_Y_THRESHOLD && hasCav)
        );
      };
      const hasHorizontalValleyAbove =
        y >= 3 &&
        run >= 6 &&
        nonOutlineBelow >= 6 &&
        isDarkCreaseAboveAt(x) &&
        isDarkCreaseAboveAt(x - 1) &&
        isDarkCreaseAboveAt(x + 1) &&
        isDarkCreaseAboveAt(x - 2) &&
        isDarkCreaseAboveAt(x + 2);

      const internalClumpRidge =
        !topBoundary && (internalTopOutline || hasHorizontalValleyAbove);

      if (topBoundary || internalClumpRidge) {
        run = 0;
        currentCap = adaptiveD;
        if (!isFlatRole && (topBoundary || normalY[i] > LEDGE_NORMAL_Y_THRESHOLD)) {
          collisionLedge[i] = 1;
        }
      } else {
        run = Math.min(MAX_LEDGE_RUN, run + 1);
      }
      ledgeRows[i] = run;
      maxCapDepth[i] = currentCap;
    }
  }

  return {
    id: input.id,
    name: input.name ?? input.id,
    role,
    zIndex: input.zIndex ?? index,
    visible: input.visible ?? true,
    width,
    height,
    pixels: input.pixels,
    foreground: fg,
    foregroundArea,
    luminance: lum,
    minLuminance: minLum,
    maxLuminance: maxLum,
    luminanceRange: lumRange,
    labels,
    clusters,
    thinOutline,
    dominantOutlineColor,
    silhouetteDistance,
    paintedLightSignal: paintedSignal,
    estimatedLightAngle,
    heightField,
    normalX,
    normalY,
    normalZ,
    normalMap,
    curvature,
    cavity,
    ledgeRows,
    maxCapDepth,
    collisionLedge,
  };
}
