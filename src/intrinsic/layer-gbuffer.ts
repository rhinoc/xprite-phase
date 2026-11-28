import {
  assertPixelBuffer,
  createNormalMapGenerator,
  LightingMapRegionMode,
  NormalMapPreset,
  paintedLightSignal as computePaintedLightSignal,
  segmentLightingMapSource,
  UINT8_MAX,
} from "@xprite/lighter";
import { exactEuclideanDistanceTransform } from "../base/edt.js";
import { rgbToOklab } from "../base/oklab-math.js";
import {
  LayerRole,
  type ClusterRegion,
  type LayerGBuffer25D,
  type Rgba,
  type SceneLayerInput,
} from "../base/types.js";

const DEFAULT_OUTLINE_COLOR: Rgba = [32, 34, 46, 255];
const MIN_LUMINANCE_RANGE = 0.04;
const CLUMP_NORMAL_Y_THRESHOLD = 0.22;
const LEDGE_NORMAL_Y_THRESHOLD = 0.22;
const MIN_ADAPTIVE_CAP = 1.6;
const MAX_ADAPTIVE_CAP = 4.8;
const MAX_LEDGE_RUN = 99;

function presetForRole(role: LayerRole): NormalMapPreset {
  switch (role) {
    case LayerRole.Backdrop:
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

function wrapAngleDeg(angle: number): number {
  return ((Math.round(angle) % 360) + 360) % 360;
}

/**
 * Resolve `LayerRole` conservatively without guessing semantics from arbitrary layer IDs,
 * display names, or canvas occupancy:
 * - Explicit caller-declared roles (`Backdrop`, `Ground`, `Water`, `Path`, `WaterProp`, `Prop`, `Canopy`)
 *   are always honored verbatim.
 * - `LayerRole.Auto` / omitted roles fall back conservatively to `LayerRole.Prop` (2.5D upward-facing surface
 *   deposition only), NEVER assuming "fills the canvas = flat walkable Ground"!
 */
function inferLayerRole(input: SceneLayerInput): LayerRole {
  if (input.role && input.role !== LayerRole.Auto) return input.role;
  return LayerRole.Prop;
}

export interface ReconstructGBufferOptions {
  readonly paintedLightAngle?: number;
  readonly paintedLightInfluence?: number;
}

/**
 * Reconstruct the 2.5D Intrinsic G-Buffer for a single layer directly from `@xprite/lighter`'s
 * native Float32 `generateGeometry()` output (avoiding duplicate segmentation, distance fields,
 * and 8-bit normal quantization loss).
 */
export function reconstructLayerGBuffer25D(
  input: SceneLayerInput,
  index = 0,
  options: ReconstructGBufferOptions = {},
): LayerGBuffer25D {
  assertPixelBuffer(input.pixels, `layer(${input.id}).pixels`);
  const { width, height, data } = input.pixels;
  const count = width * height;
  if (input.phaseMask && input.phaseMask.length !== count) {
    throw new RangeError(
      `layer(${input.id}).phaseMask length (${input.phaseMask.length}) must match width * height (${count})`,
    );
  }
  const role = inferLayerRole(input);
  const isFlatRole =
    role === LayerRole.Backdrop ||
    role === LayerRole.Ground ||
    role === LayerRole.Water ||
    role === LayerRole.Path;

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
  let estimatedLightFit = 0;
  let effectiveLightAngle: number | null;
  let heightField: Float32Array;
  let normalMap: LayerGBuffer25D["normalMap"];
  const normalX = new Float32Array(count);
  const normalY = new Float32Array(count);
  const normalZ = new Float32Array(count);
  const geomNormalX = new Float32Array(count);
  const geomNormalY = new Float32Array(count);
  const geomNormalZ = new Float32Array(count);
  const pixL = new Float32Array(count);
  const pixA = new Float32Array(count);
  const pixB = new Float32Array(count);

  if (isFlatRole) {
    // Fast flat-terrain / backdrop path for Backdrop, Ground, Water, and Path layers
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
    silhouetteDistance =
      role === LayerRole.Path && foregroundArea > 0
        ? exactEuclideanDistanceTransform(width, height, (i) => !fg[i])
        : new Float32Array(count);
    paintedSignal =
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
    estimatedLightAngle = null;
    estimatedLightFit = 0;
    const flatCustomAngle = input.paintedLightAngle ?? options.paintedLightAngle;
    effectiveLightAngle =
      typeof flatCustomAngle === "number" && Number.isFinite(flatCustomAngle)
        ? wrapAngleDeg(flatCustomAngle)
        : null;
    heightField = new Float32Array(count);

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
    normalMap = { width, height, data: nmData };
  } else {
    // Full 2.5D Intrinsic Geometry directly from `@xprite/lighter`'s native Float32 buffers!
    // Pass custom painted-light GT when provided; omit `paintedLightAngle` when unset so `@xprite/lighter`
    // runs automatic contour-shading light estimation (with automatic fade-to-0 on flat/unlit sprites).
    const rawCustomAngle = input.paintedLightAngle ?? options.paintedLightAngle;
    const hasCustomAngle =
      typeof rawCustomAngle === "number" && Number.isFinite(rawCustomAngle);
    const wrappedCustomAngle = hasCustomAngle ? wrapAngleDeg(rawCustomAngle) : undefined;
    const rawInfluence = input.paintedLightInfluence ?? options.paintedLightInfluence;
    const paintedLightInfluence =
      typeof rawInfluence === "number" && Number.isFinite(rawInfluence)
        ? Math.max(0, Math.min(100, Math.round(rawInfluence)))
        : 60;

    const geom = createNormalMapGenerator(input.pixels).generateGeometry({
      preset: presetForRole(role),
      shapeStrength: 110,
      normalStrength: 100,
      smoothing: 2,
      facets: 65,
      mergeOutlines: true,
      invertY: false,
      paintedLightInfluence,
      includeContinuousDirections: true,
      ...(wrappedCustomAngle !== undefined ? { paintedLightAngle: wrappedCustomAngle } : {}),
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
    // Upgrade 4-connected L1 silhouette distance to exact isotropic Meijster Euclidean EDT
    silhouetteDistance =
      foregroundArea > 0
        ? exactEuclideanDistanceTransform(width, height, (i) => !fg[i])
        : new Float32Array(count);
    paintedSignal = geom.lightSignal;
    estimatedLightAngle = geom.paintedLight?.angle ?? null;
    estimatedLightFit = geom.paintedLight?.fit ?? 0;
    effectiveLightAngle =
      wrappedCustomAngle !== undefined ? wrappedCustomAngle : estimatedLightAngle;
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

    // Populate BOTH stylized cluster-quantized directions (`normalX/Y/Z`) AND continuous pre-quantization
    // geometric directions (`geomNormalX/Y/Z`) directly from `@xprite/lighter`.
    const dirs = geom.directions;
    const contDirs = geom.continuousDirections ?? dirs;
    for (let i = 0; i < count; i++) {
      if (!fg[i]) continue;
      const nx = dirs[i * 3];
      const ny = dirs[i * 3 + 1];
      const nz = dirs[i * 3 + 2];
      const len = Math.hypot(nx, ny, nz) || 1;
      normalX[i] = nx / len;
      normalY[i] = ny / len;
      normalZ[i] = nz / len;

      const gx = contDirs[i * 3];
      const gy = contDirs[i * 3 + 1];
      const gz = contDirs[i * 3 + 2];
      const gLen = Math.hypot(gx, gy, gz) || 1;
      geomNormalX[i] = gx / gLen;
      geomNormalY[i] = gy / gLen;
      geomNormalZ[i] = gz / gLen;
    }
  }

  // Precompute Oklab `(L, a, b)` once per non-Backdrop layer for downstream ground/prop analysis
  if (role !== LayerRole.Backdrop && foregroundArea > 0) {
    for (let i = 0; i < count; i++) {
      if (!fg[i]) continue;
      const at = i * 4;
      const [L, a, b] = rgbToOklab(data[at], data[at + 1], data[at + 2]);
      pixL[i] = L;
      pixA[i] = a;
      pixB[i] = b;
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

  // Mean Curvature kappa = div(geomN) on continuous pre-quantization normals (smooth interior curvature,
  // free of 1px facet-quantization spikes) and Cavity Occlusion C(x, y).
  const curvature = new Float32Array(count);
  const cavity = new Float32Array(count);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!fg[i]) continue;
      const nL = x > 0 && fg[i - 1] ? geomNormalX[i - 1] : geomNormalX[i];
      const nR = x < width - 1 && fg[i + 1] ? geomNormalX[i + 1] : geomNormalX[i];
      const nU = y > 0 && fg[i - width] ? geomNormalY[i - width] : geomNormalY[i];
      const nD = y < height - 1 && fg[i + width] ? geomNormalY[i + width] : geomNormalY[i];
      const divN = (nR - nL - (nD - nU)) * 1.35;
      curvature[i] = Math.max(-1, Math.min(1, divN));
      const crevice = Math.max(0, -paintedSignal[i] * 2.5);
      cavity[i] = Math.max(0, Math.min(1, 0.72 * Math.max(0, -curvature[i]) + 0.28 * crevice));
    }
  }

  // Compute 2.5D Surface Ledge Rows, Scale-Adaptive Cap Depth, and Particle Collision Ledges
  const ledgeRows = new Float32Array(count).fill(MAX_LEDGE_RUN);
  const maxCapDepth = new Float32Array(count).fill(3.0);
  const collisionLedge = new Uint8Array(count);

  // Detect full-bleed top camera crop (when >= 85% of top row y=0 is opaque, y=0 is the viewport edge, not open sky)
  let topRowFg = 0;
  for (let x = 0; x < width; x++) {
    if (fg[x]) topRowFg++;
  }
  const topBorderFullBleed = topRowFg >= width * 0.85;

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
        if (!fg[ki] || thinOutline[ki]) break;
        const cSpan = clusters[labels[ki]] ? clusters[labels[ki]].spanY : 4;
        if (cSpan > maxLocalSpan) maxLocalSpan = cSpan;
      }
      const effectiveSpan = Math.max(Math.min(24, nonOutlineBelow), Math.min(36, maxLocalSpan));
      const adaptiveD = Math.max(
        MIN_ADAPTIVE_CAP,
        Math.min(MAX_ADAPTIVE_CAP, 1.35 + Math.sqrt(effectiveSpan) * 0.58),
      );

      const topBoundary = (y === 0 && !topBorderFullBleed) || (y > 0 && !fg[i - width]);
      // Scale-adaptive internal top outline detection: adapts minimum body depth & horizontal span
      // to local sprite size so tiny 8-12px sprites trigger cleanly while large sprites ignore tiny 2-3px leaf marks!
      const minOutlineBody = Math.max(2, Math.min(8, Math.round(effectiveSpan * 0.25)));
      const outlineHalfSpan = effectiveSpan >= 14 ? 2 : 1;
      const hasOutlineNear = (colX: number): boolean => {
        if (colX < 0 || colX >= width) return false;
        for (let oy = Math.max(0, y - 2); oy <= Math.min(height - 1, y); oy++) {
          if (thinOutline[oy * width + colX] === 1) return true;
        }
        return false;
      };
      let wideOutlineSpan = true;
      for (let dx = -outlineHalfSpan; dx <= outlineHalfSpan; dx++) {
        if (dx !== 0 && !hasOutlineNear(x + dx)) {
          wideOutlineSpan = false;
          break;
        }
      }
      const internalTopOutline =
        !topBoundary &&
        y >= 1 &&
        thinOutline[i - width] === 1 &&
        thinOutline[i] === 0 &&
        normalY[i] > LEDGE_NORMAL_Y_THRESHOLD &&
        nonOutlineBelow >= minOutlineBody &&
        wideOutlineSpan;

      // Purely geometric horizontal concave-to-convex normal/curvature valley (zero raw albedo luminance jumps!)
      const minValleyRun = Math.max(3, Math.min(6, Math.round(effectiveSpan * 0.22)));
      const minValleyBody = Math.max(3, Math.min(6, Math.round(effectiveSpan * 0.22)));
      const isGeometricCreaseAboveAt = (colX: number): boolean => {
        if (colX < 0 || colX >= width || y < 3) return false;
        const curIdx = y * width + colX;
        if (!fg[curIdx] || normalY[curIdx] <= CLUMP_NORMAL_Y_THRESHOLD) return false;
        const idx1 = (y - 1) * width + colX;
        const idx2 = (y - 2) * width + colX;
        const hasConcaveCrease =
          (fg[idx1] === 1 && (curvature[idx1] < -0.10 || normalY[idx1] < -0.15)) ||
          (fg[idx2] === 1 && (curvature[idx2] < -0.10 || normalY[idx2] < -0.15));
        return hasConcaveCrease;
      };
      let wideValleySpan = isGeometricCreaseAboveAt(x);
      if (wideValleySpan) {
        for (let dx = -outlineHalfSpan; dx <= outlineHalfSpan; dx++) {
          if (dx !== 0 && !isGeometricCreaseAboveAt(x + dx)) {
            wideValleySpan = false;
            break;
          }
        }
      }
      const hasHorizontalValleyAbove =
        y >= 3 &&
        run >= minValleyRun &&
        nonOutlineBelow >= minValleyBody &&
        wideValleySpan;

      const nearFullBleedBorder =
        topBorderFullBleed && (y <= 4 || x <= 2 || x >= width - 3);
      const internalClumpRidge =
        !topBoundary &&
        !nearFullBleedBorder &&
        (internalTopOutline || hasHorizontalValleyAbove);

      if (topBoundary || internalClumpRidge) {
        run = 0;
        currentCap = adaptiveD;
        const canCatchParticle =
          (!isFlatRole && (topBoundary || normalY[i] > LEDGE_NORMAL_Y_THRESHOLD)) ||
          (topBoundary && (role === LayerRole.Path || (role === LayerRole.Ground && !topBorderFullBleed)));
        if (canCatchParticle) {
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
    grounded: input.grounded,
    phaseMask: input.phaseMask,
    width,
    height,
    pixels: input.pixels,
    foreground: fg,
    foregroundArea,
    luminance: lum,
    minLuminance: minLum,
    maxLuminance: maxLum,
    luminanceRange: lumRange,
    pixL,
    pixA,
    pixB,
    labels,
    clusters,
    thinOutline,
    dominantOutlineColor,
    silhouetteDistance,
    paintedLightSignal: paintedSignal,
    estimatedLightAngle,
    estimatedLightFit,
    effectiveLightAngle,
    heightField,
    normalX,
    normalY,
    normalZ,
    geomNormalX,
    geomNormalY,
    geomNormalZ,
    normalMap,
    curvature,
    cavity,
    ledgeRows,
    maxCapDepth,
    collisionLedge,
  };
}
