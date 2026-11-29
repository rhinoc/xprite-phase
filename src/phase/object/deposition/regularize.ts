import { smoothValueNoise2D } from "../../../base/hash.js";
import { PhaseMaskHint, type LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropCanopySurfaceIntrinsic } from "../surface/index.js";
import { windNormalAt, type DepositionWindParams } from "./geodesic-fields.js";
import { writeDirectArrival } from "./incident-visibility.js";

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Passes 5-7: Edge-preserving 3x3 Gaussian smoothing (`pRaw -> pSmooth`), universal morphological
 * pillow regularization (closing, spur pruning, fragment despeckle), and natural sky-fall arrival ranking.
 */
export function regularizeAndRankDeposition(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  incidentOcclusion: Float32Array,
  sameCompSelfOcc: Uint8Array,
  skyVis: Float32Array,
  pRaw: Float32Array,
  pIsWindCling: Uint8Array,
  isBasalDrift: Uint8Array,
  canAcceptPixel: (i: number) => boolean,
  wind: DepositionWindParams,
  useMorphology: boolean,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  salt: number,
): void {
  const { width, height, foreground, thinOutline, phaseMask } = layer;
  const {
    compMap,
    compMinY,
    compCrownMaxY,
    compPixels,
    topRun,
    localRowRunW,
    smoothNy,
    upperFacetMatch,
    compFoliageField,
    compApexTaper,
    validCapRimMask,
    seamShelf,
    structuralBarrier,
  } = intrinsic;
  const { windSideSign, dirFocus } = wind;
  const count = width * height;
  const isExposedThinShelf = (i: number): boolean => {
    if (!thinOutline[i]) return false;
    const py = (i / width) | 0;
    return py > 0 && !foreground[i - width] && py + 1 < height && !foreground[i + width];
  };
  const isProtectedRim = (i: number): boolean =>
    validCapRimMask[i] === 1 ||
    seamShelf[i] === 1 ||
    isExposedThinShelf(i) ||
    Boolean(phaseMask && phaseMask[i] === PhaseMaskHint.Catch);

  // Pass 5: Intra-Component Edge-Preserving 3x3 Gaussian Field Smoothing (`pRaw` -> `pSmooth`)
  const pSmooth = new Float32Array(count);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!canAcceptPixel(i) && !isBasalDrift[i] && !(phaseMask && phaseMask[i] === PhaseMaskHint.Catch))
        continue;
      if (
        isBasalDrift[i] ||
        seamShelf[i] === 1 ||
        isExposedThinShelf(i) ||
        (phaseMask && phaseMask[i] === PhaseMaskHint.Catch)
      ) {
        pSmooth[i] = pRaw[i];
        continue;
      }
      const cid = compMap[i];
      const foliage = cid >= 0 ? compFoliageField[cid] : 0;
      const apexTaper = cid >= 0 ? compApexTaper[cid] : 0;
      const ny = smoothNy[i];
      const centerW = lerp(4, lerp(9, 7, apexTaper), foliage);
      const horizW = lerp(2.0, lerp(2.0, 1.8, apexTaper), foliage);
      const vertW = lerp(2.0, lerp(0.4, 0.25, apexTaper), foliage);
      const diagW = lerp(1.0, lerp(0.4, 0.15, apexTaper), foliage);
      let sum = pRaw[i] * centerW;
      let wSum = centerW;
      for (let dy = -1; dy <= 1; dy++) {
        const nyIdx = y + dy;
        if (nyIdx < 0 || nyIdx >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nxIdx = x + dx;
          if (nxIdx < 0 || nxIdx >= width) continue;
          const ni = nyIdx * width + nxIdx;
          if (!canAcceptPixel(ni) || seamShelf[ni] === 1 || compMap[ni] !== cid) continue;
          if (Math.abs(smoothNy[ni] - ny) > 0.42) continue;
          const w = dy === 0 ? horizW : dx === 0 ? vertW : diagW;
          if (w <= 0) continue;
          sum += pRaw[ni] * w;
          wSum += w;
        }
      }
      pSmooth[i] = sum / wSum;
    }
  }

  // Pass 6: Universal Morphological Pillow Regularization (guarded by `useMorphology`)
  const active = new Uint8Array(count);
  const ACTIVE_CUT = 0.18;
  for (let i = 0; i < count; i++) {
    if (pSmooth[i] >= ACTIVE_CUT) active[i] = 1;
  }

  if (useMorphology) {
    // Pass 6a: Interior Pinhole, Concave-Notch, and Roof Texture/Shingle-Fleck Closing
    const closed = new Uint8Array(active);
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (active[i] || !foreground[i] || structuralBarrier[i] === 1) continue;
        if (phaseMask && phaseMask[i] === PhaseMaskHint.Exclude) continue;
        const cid = compMap[i];
        const apexTaper = cid >= 0 ? compApexTaper[cid] : 0;
        if (apexTaper >= 0.5) continue;
        if (skyVis[i] <= 0.01 || sameCompSelfOcc[i] || incidentOcclusion[i] >= 0.5) continue;
        if (smoothNy[i] < -0.24) continue;
        if (thinOutline[i]) {
          const vertBracket =
            smoothNy[i] >= 0.14 &&
            active[i - width] &&
            active[i + width] &&
            compMap[i - width] === cid &&
            compMap[i + width] === cid;
          const hLeftIdx =
            active[i - 1] && compMap[i - 1] === cid
              ? i - 1
              : x >= 2 && thinOutline[i - 1] && active[i - 2] && compMap[i - 2] === cid
                ? i - 2
                : -1;
          const hRightIdx =
            active[i + 1] && compMap[i + 1] === cid
              ? i + 1
              : x + 2 < width && thinOutline[i + 1] && active[i + 2] && compMap[i + 2] === cid
                ? i + 2
                : -1;
          const horizBracket =
            !vertBracket &&
            hLeftIdx >= 0 &&
            hRightIdx >= 0 &&
            upperFacetMatch[hLeftIdx] >= 0.48 &&
            upperFacetMatch[hRightIdx] >= 0.48;
          if (vertBracket || horizBracket) {
            closed[i] = 1;
            const pA = vertBracket ? pSmooth[i - width] : pSmooth[hLeftIdx];
            const pB = vertBracket ? pSmooth[i + width] : pSmooth[hRightIdx];
            pSmooth[i] = Math.max(ACTIVE_CUT + 0.08, 0.5 * (pA + pB));
          }
          continue;
        }
        if (pRaw[i] <= 0.04 && smoothNy[i] < 0.05) continue;
        let n4 = 0;
        let pSum = 0;
        for (const off of [-1, 1, -width, width]) {
          const ni = i + off;
          if (active[ni] && compMap[ni] === cid) {
            n4++;
            pSum += pSmooth[ni];
          }
        }
        if (n4 >= 3) {
          closed[i] = 1;
          pSmooth[i] = Math.max(ACTIVE_CUT + 0.04, pSum / n4);
        }
      }
    }
    active.set(closed);

    // Pass 6b: 2-Pass Spur & 1px Vertical-Stalactite / Sawtooth-Tooth Pruning
    for (let pass = 0; pass < 2; pass++) {
      const nextAct = new Uint8Array(active);
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const i = row + x;
          if (!active[i] || isBasalDrift[i]) continue;
          const cid = compMap[i];
          const isFoliated = cid >= 0 && compFoliageField[cid] >= 0.4;
          const onProtectedRim = (isFoliated && topRun[i] <= 3) || isProtectedRim(i);
          const lAct = active[i - 1] && compMap[i - 1] === cid ? 1 : 0;
          const rAct = active[i + 1] && compMap[i + 1] === cid ? 1 : 0;
          const uAct = active[i - width] && compMap[i - width] === cid ? 1 : 0;
          const dAct = active[i + width] && compMap[i + width] === cid ? 1 : 0;
          const n4 = lAct + rAct + uAct + dAct;

          if (n4 === 0 && localRowRunW[i] >= 3 && !onProtectedRim) {
            nextAct[i] = 0;
            continue;
          }
          if (n4 === 1 && localRowRunW[i] >= 5 && !isFoliated && !isProtectedRim(i)) {
            const isNarrowApex = !foreground[i - width] && localRowRunW[i] <= 5;
            if (!isNarrowApex) {
              nextAct[i] = 0;
              continue;
            }
          }
          if (
            !isFoliated &&
            !isProtectedRim(i) &&
            lAct === 0 &&
            rAct === 0 &&
            foreground[i - 1] &&
            foreground[i + 1] &&
            !thinOutline[i - 1] &&
            !thinOutline[i + 1] &&
            compMap[i - 1] === cid &&
            compMap[i + 1] === cid
          ) {
            nextAct[i] = 0;
          }
        }
      }
      active.set(nextAct);
    }

    // Pass 6c: 4-Connected Tiny Fragment Despeckle
    const visited = new Uint8Array(count);
    const bfsQ = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      if (!active[i] || visited[i]) continue;
      const cid = compMap[i];
      const foliage = cid >= 0 ? compFoliageField[cid] : 0;
      const apexTaper = cid >= 0 ? compApexTaper[cid] : 0;
      const compArea = cid >= 0 ? compPixels[cid].length : 0;
      let head = 0;
      let tail = 0;
      let touchesOuterRim = false;
      let touchesCapRim = false;
      bfsQ[tail++] = i;
      visited[i] = 1;
      while (head < tail) {
        const cur = bfsQ[head++];
        if (topRun[cur] <= 3) touchesOuterRim = true;
        if (isProtectedRim(cur) || isBasalDrift[cur]) touchesCapRim = true;
        const cx = cur % width;
        const cy = (cur / width) | 0;
        if (cx > 0 && active[cur - 1] && !visited[cur - 1]) {
          visited[cur - 1] = 1;
          bfsQ[tail++] = cur - 1;
        }
        if (cx < width - 1 && active[cur + 1] && !visited[cur + 1]) {
          visited[cur + 1] = 1;
          bfsQ[tail++] = cur + 1;
        }
        if (cy > 0 && active[cur - width] && !visited[cur - width]) {
          visited[cur - width] = 1;
          bfsQ[tail++] = cur - width;
        }
        if (cy < height - 1 && active[cur + width] && !visited[cur + width]) {
          visited[cur + width] = 1;
          bfsQ[tail++] = cur + width;
        }
      }
      const minCluster = touchesCapRim
        ? 1
        : foliage >= 0.4
          ? touchesOuterRim
            ? 1
            : apexTaper >= 0.5
              ? 3
              : 2
          : 4;
      if (compArea >= 80 && tail < minCluster) {
        for (let k = 0; k < tail; k++) active[bfsQ[k]] = 0;
      }
    }
  }

  // Pass 7: Write Natural Sky-Fall Temporal Arrival Ranks (`continuousRank`) & Discrete Stages (`stageMap`)
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!active[i]) continue;
      const cid = compMap[i];
      const cMinY = cid >= 0 ? compMinY[cid] : 0;
      const cSpanY = cid >= 0 ? Math.max(1, compCrownMaxY[cid] - cMinY + 1) : height;
      const relY = Math.max(0, Math.min(1, (y - cMinY) / cSpanY));
      const pNorm = Math.max(0, Math.min(1, (pSmooth[i] - ACTIVE_CUT) / (1.0 - ACTIVE_CUT)));

      if (isBasalDrift[i]) {
        const tau = Math.min(0.96, 0.72 + (1.0 - pNorm) * 0.24);
        writeDirectArrival(i, tau, stageMap, continuousRank);
        continue;
      }
      if (pIsWindCling[i]) {
        const tau = 0.28 + (1.0 - pNorm) * 0.66;
        writeDirectArrival(i, tau, stageMap, continuousRank);
        continue;
      }

      const clumpA = smoothValueNoise2D(x / 6.2, y / 5.4, 311 + salt);
      const clumpB = smoothValueNoise2D(x / 3.1, y / 2.8, 353 + salt);
      const skyClump = 0.65 * clumpA + 0.35 * clumpB;
      const clumpStretch = Math.max(0, Math.min(1, (skyClump - 0.18) / 0.64));
      const microReliefTerm = Math.max(0, Math.min(1, 0.5 + layer.paintedLightSignal[i] * 2.8));
      const verticalBias = relY * 0.22;
      const windEarly =
        windSideSign !== 0 && dirFocus > 0.001
          ? -Math.max(-0.07, Math.min(0.07, windNormalAt(intrinsic, i, windSideSign) * 0.15 * dirFocus))
          : 0;
      const edgeFeather = (1.0 - pNorm) * 0.30;

      // Smooth macro-noise balance so snow arrives organically without creating large
      // horizontal asymmetries across uniform flat/bevelled top decks.
      const rawScore =
        (1.0 - clumpStretch) * 0.44 +
        (1.0 - microReliefTerm) * 0.16 +
        verticalBias +
        edgeFeather +
        windEarly;
      const tau = 0.08 + rawScore * 0.88;
      writeDirectArrival(i, Math.max(0.06, Math.min(0.96, tau)), stageMap, continuousRank);
    }
  }
}
