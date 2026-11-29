import {
  assertPixelBuffer,
  createNormalMapGenerator,
  NormalMapPreset,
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
} from "../base/types/index.js";
import {
  MIN_LUMINANCE_RANGE,
  reconstructFlatLayerGeometry,
  wrapAngleDeg,
} from "./flat-geometry.js";
import { computeCurvatureAndCavity, computeLedgeAndCapFields } from "./ledge-fields.js";

const DEFAULT_OUTLINE_COLOR: Rgba = [32, 34, 46, 255];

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
    const flat = reconstructFlatLayerGeometry(
      input,
      role,
      normalZ,
      geomNormalZ,
      options.paintedLightAngle,
    );
    fg = flat.fg;
    foregroundArea = flat.foregroundArea;
    lum = flat.lum;
    minLum = flat.minLum;
    maxLum = flat.maxLum;
    lumRange = flat.lumRange;
    labels = flat.labels;
    clusters = flat.clusters;
    thinOutline = flat.thinOutline;
    silhouetteDistance = flat.silhouetteDistance;
    paintedSignal = flat.paintedSignal;
    estimatedLightAngle = flat.estimatedLightAngle;
    estimatedLightFit = flat.estimatedLightFit;
    effectiveLightAngle = flat.effectiveLightAngle;
    heightField = flat.heightField;
    normalMap = flat.normalMap;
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
        maxY = 0;
      for (const p of raw.pixels) {
        const px = p % width;
        const py = (p / width) | 0;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
      }
      return {
        id,
        pixels: raw.pixels,
        luminance: raw.value,
        minX,
        maxX,
        minY,
        maxY,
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

  const { curvature, cavity } = computeCurvatureAndCavity(
    width,
    height,
    fg,
    geomNormalX,
    geomNormalY,
    paintedSignal,
  );
  const { ledgeRows, maxCapDepth, collisionLedge } = computeLedgeAndCapFields(
    width,
    height,
    role,
    isFlatRole,
    fg,
    thinOutline,
    labels,
    clusters,
    normalY,
    curvature,
  );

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
