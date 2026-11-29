import { LayerRole, type ClusterRegion } from "../base/types/index.js";

const CLUMP_NORMAL_Y_THRESHOLD = 0.22;
const LEDGE_NORMAL_Y_THRESHOLD = 0.22;
const MIN_ADAPTIVE_CAP = 1.6;
const MAX_ADAPTIVE_CAP = 4.8;
const MAX_LEDGE_RUN = 99;

/**
 * Mean Curvature kappa = div(geomN) on continuous pre-quantization normals (smooth interior curvature,
 * free of 1px facet-quantization spikes) and Cavity Occlusion C(x, y).
 */
export function computeCurvatureAndCavity(
  width: number,
  height: number,
  fg: Uint8Array,
  geomNormalX: Float32Array,
  geomNormalY: Float32Array,
  paintedSignal: Float32Array,
): {
  readonly curvature: Float32Array;
  readonly cavity: Float32Array;
} {
  const count = width * height;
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

  return { curvature, cavity };
}

/**
 * Compute 2.5D Surface Ledge Rows, Scale-Adaptive Cap Depth, and Particle Collision Ledges.
 */
export function computeLedgeAndCapFields(
  width: number,
  height: number,
  role: LayerRole,
  isFlatRole: boolean,
  fg: Uint8Array,
  thinOutline: Uint8Array,
  labels: Int32Array,
  clusters: readonly ClusterRegion[],
  normalY: Float32Array,
  curvature: Float32Array,
): {
  readonly ledgeRows: Float32Array;
  readonly maxCapDepth: Float32Array;
  readonly collisionLedge: Uint8Array;
} {
  const count = width * height;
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

  return { ledgeRows, maxCapDepth, collisionLedge };
}
