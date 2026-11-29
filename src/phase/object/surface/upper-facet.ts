import { LayerRole, type LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropTopologyIntrinsic } from "../topology/index.js";

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

export interface UpperFacetsAndStemsResult {
  readonly hasDistinctLowerBody: Uint8Array;
  readonly upperFacetMatch: Float32Array;
  readonly compUpperFacetH: Uint16Array;
  readonly isNarrowSupportStem: Uint8Array;
  readonly compCrownMaxY: Int32Array;
  /** Continuous [0, 1] organic multi-lobe / tiered foliage crown relief field. */
  readonly compFoliageField: Float32Array;
  /** Continuous [0, 1] conical apex taper within a foliated crown. */
  readonly compApexTaper: Float32Array;
  /** Continuous [0, 1] unbroken curved 3D volume continuity (grounded, material-continuous dome/boulder). */
  readonly compCurvedVolume: Float32Array;
  readonly compLowerRawLum: Float32Array;
}

/**
 * Measure continuous skyline lobe prominence [0, 1] along the upper horizon of a crown.
 * Uses a 3-tap median filter to suppress 1px pixel-art roughness (straw/shingles) while
 * smoothly scoring genuine repeated organic lobes separated by prominent valleys.
 */
function measureLobedHorizonScore(
  layer: LayerGBuffer25D,
  compMap: Int32Array,
  cid: number,
  cMinX: number,
  cMaxX: number,
  cMinY: number,
  cMaxY: number,
): number {
  const { width, foreground } = layer;
  const spanX = cMaxX - cMinX + 1;
  if (spanX < 14) return 0;

  const rawTop: number[] = [];
  for (let x = cMinX; x <= cMaxX; x++) {
    let topY = -1;
    for (let y = cMinY; y <= cMaxY; y++) {
      const idx = y * width + x;
      if (foreground[idx] && compMap[idx] === cid) {
        topY = y;
        break;
      }
    }
    if (topY >= 0) rawTop.push(topY);
  }
  const n = rawTop.length;
  if (n < 14) return 0;

  const smoothTop = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    const a = rawTop[Math.max(0, k - 1)];
    const b = rawTop[k];
    const c = rawTop[Math.min(n - 1, k + 1)];
    smoothTop[k] = a + b + c - Math.min(a, b, c) - Math.max(a, b, c);
  }

  let travel = 0;
  let gentleSteps = 0;
  let sheerSteps = 0;
  let low = smoothTop[0];
  let high = smoothTop[0];
  const maxStep = Math.max(6, Math.round(spanX * 0.14));
  for (let k = 0; k < n; k++) {
    const v = smoothTop[k];
    if (v < low) low = v;
    if (v > high) high = v;
    if (k > 0) {
      const dy = Math.abs(v - smoothTop[k - 1]);
      if (dy <= maxStep) {
        travel += dy;
        if (dy >= 1 && dy <= 3) gentleSteps++;
        else if (dy >= 5) sheerSteps++;
      }
    }
  }
  const excess = travel - (2 * (high - low) - Math.abs(smoothTop[n - 1] - smoothTop[0]));
  const gentleGate = smoothstep(3.5, 6.5, gentleSteps) * smoothstep(1.2, 2.5, gentleSteps / Math.max(0.5, sheerSteps));
  const excessScore = smoothstep(4.5, 10.0, excess);

  const win = Math.max(3, Math.min(8, Math.round(n * 0.12)));
  let totalProminence = 0;
  let valleyCount = 0;
  let lastValley = -win;
  for (let k = 2; k < n - 2; k++) {
    if (k - lastValley < Math.max(3, Math.floor(win * 0.7))) continue;
    const yHere = smoothTop[k];
    let leftPeak = yHere;
    let rightPeak = yHere;
    for (let j = Math.max(0, k - win); j < k; j++) {
      if (smoothTop[j] < leftPeak) leftPeak = smoothTop[j];
    }
    for (let j = k + 1; j <= Math.min(n - 1, k + win); j++) {
      if (smoothTop[j] < rightPeak) rightPeak = smoothTop[j];
    }
    const prominence = Math.min(yHere - leftPeak, yHere - rightPeak);
    if (prominence >= 1.5) {
      totalProminence += prominence;
      valleyCount++;
      lastValley = k;
    }
  }
  const valleyScore = smoothstep(1.2, 2.2, valleyCount) * smoothstep(3.0, 6.0, totalProminence);
  return clamp01(gentleGate * excessScore * valleyScore);
}

/**
 * Per-component continuous 2.5D geometric analysis:
 * - Trunk-placement-invariant narrow support stem separation
 * - Oklab + Cluster-RAG upper-vs-lower material continuity (`upperFacetMatch`)
 * - Smooth continuous geometric descriptors (`compFoliageField`, `compApexTaper`, `compCurvedVolume`)
 *   with ZERO hard 0/1 morphological class switches.
 */
export function analyzeUpperFacetsAndStems(
  layer: LayerGBuffer25D,
  topo: PropTopologyIntrinsic,
): UpperFacetsAndStemsResult {
  const { width, height, foreground, luminance, thinOutline, labels } = layer;
  const {
    pixL,
    pixA,
    pixB,
    compMap,
    nextCid,
    compMinX,
    compMaxX,
    compMinY,
    compMaxY,
    compPixels,
    topRun,
    localRowRunW,
    clusterRag,
  } = topo;
  const count = width * height;

  const compClusters: number[][] = Array.from({ length: nextCid }, () => []);
  for (let c = 0; c < clusterRag.clusterCount; c++) {
    if (clusterRag.clusterArea[c] === 0 || clusterRag.clusterIsOutline[c]) continue;
    const ccid = clusterRag.clusterCompId[c];
    if (ccid >= 0 && ccid < nextCid) compClusters[ccid].push(c);
  }
  const clusterInUpperRag = new Uint8Array(clusterRag.clusterCount);
  const clusterSeamedLowerRag = new Uint8Array(clusterRag.clusterCount);

  const hasDistinctLowerBody = new Uint8Array(nextCid);
  const upperFacetMatch = new Float32Array(count).fill(1.0);
  const compUpperFacetH = new Uint16Array(nextCid);
  const isNarrowSupportStem = new Uint8Array(count);
  const compCrownMaxY = new Int32Array(nextCid);
  const compFoliageField = new Float32Array(nextCid);
  const compApexTaper = new Float32Array(nextCid);
  const compCurvedVolume = new Float32Array(nextCid);
  const compLowerRawLum = new Float32Array(nextCid);

  for (let cid = 0; cid < nextCid; cid++) {
    const cMinX = compMinX[cid];
    const cMaxX = compMaxX[cid];
    const cMinY = compMinY[cid];
    const cMaxY = compMaxY[cid];
    const cSpanX = Math.max(1, cMaxX - cMinX + 1);
    const fullSpanY = Math.max(1, cMaxY - cMinY + 1);
    const midX = (cMinX + cMaxX) * 0.5;
    compCrownMaxY[cid] = cMaxY;

    // 1. Measure full row spans and locate the widest main body row.
    const rowMinX = new Int32Array(fullSpanY).fill(width);
    const rowMaxX = new Int32Array(fullSpanY).fill(-1);
    const rowOccupiedW = new Int32Array(fullSpanY);
    for (const idx of compPixels[cid]) {
      const px = idx % width;
      const py = (idx / width) | 0;
      const ry = py - cMinY;
      if (px < rowMinX[ry]) rowMinX[ry] = px;
      if (px > rowMaxX[ry]) rowMaxX[ry] = px;
      rowOccupiedW[ry]++;
    }

    let maxRowW = 1;
    let widestRy = 0;
    for (let ry = 0; ry < fullSpanY; ry++) {
      const rw = rowMaxX[ry] >= rowMinX[ry] ? rowMaxX[ry] - rowMinX[ry] + 1 : 0;
      if (rw > maxRowW) {
        maxRowW = rw;
        widestRy = ry;
      }
    }

    // 2. Trunk-invariant narrow support stem separation BEFORE crown analysis.
    const widestY = cMinY + widestRy;
    if (fullSpanY >= 14 && maxRowW >= 14) {
      for (const idx of compPixels[cid]) {
        const py = (idx / width) | 0;
        if (py <= widestY) continue;
        const rw = localRowRunW[idx];
        if (rw <= 0) continue;
        const px = idx % width;
        let maxAboveW = rw;
        const maxProbe = Math.min(24, py - cMinY);
        for (let dy = 3; dy <= maxProbe; dy++) {
          const ai = (py - dy) * width + px;
          if (foreground[ai] && compMap[ai] === cid && localRowRunW[ai] > maxAboveW) {
            maxAboveW = localRowRunW[ai];
          }
        }
        const sharpLocalContract = maxAboveW >= 12 && rw <= maxAboveW * 0.34;
        const narrowUnderWideCrown = rw <= maxRowW * 0.32 && maxAboveW >= rw * 2.2;
        if (sharpLocalContract || narrowUnderWideCrown) {
          const rowOcc = rowOccupiedW[py - cMinY];
          if (rowOcc <= maxRowW * 0.44 || rw <= maxRowW * 0.24) {
            isNarrowSupportStem[idx] = 1;
          }
        }
      }
    }

    let crownMaxY = cMinY;
    for (const idx of compPixels[cid]) {
      if (isNarrowSupportStem[idx]) continue;
      const py = (idx / width) | 0;
      if (py > crownMaxY) crownMaxY = py;
    }
    if (crownMaxY <= cMinY) crownMaxY = cMaxY;
    compCrownMaxY[cid] = crownMaxY;

    // 3. Crown-scoped silhouette profile (strictly invariant to trunk existence/position)
    const cSpanY = Math.max(1, crownMaxY - cMinY + 1);
    let crownMaxRowW = 1;
    let crownWidestRy = 0;
    let inwardNotches = 0;
    let prevW = 0;
    const upperBandEnd = Math.max(1, Math.round(cSpanY * 0.22));
    const lowerBandStart = Math.round(cSpanY * 0.72);
    const lowerBandEnd = Math.round(cSpanY * 0.94);
    let topBandMaxW = 1;
    let botBandMaxW = 1;
    let botBandOccSum = 0;
    let botBandRows = 0;
    for (let ry = 0; ry < cSpanY; ry++) {
      const rw = rowMaxX[ry] >= rowMinX[ry] ? rowMaxX[ry] - rowMinX[ry] + 1 : 0;
      const occ = rowOccupiedW[ry];
      if (ry < upperBandEnd && rw > topBandMaxW) topBandMaxW = rw;
      if (ry >= lowerBandStart && ry <= lowerBandEnd) {
        if (rw > botBandMaxW) botBandMaxW = rw;
        botBandOccSum += occ;
        botBandRows++;
      }
      if (ry <= Math.round(cSpanY * 0.90) && rw > crownMaxRowW) {
        crownMaxRowW = rw;
        crownWidestRy = ry;
      }
      if (ry > 1 && ry <= Math.round(cSpanY * 0.85) && rw <= prevW - 2) inwardNotches++;
      prevW = rw;
    }
    const topTaper = topBandMaxW / Math.max(1, crownMaxRowW);
    const widestRelY = crownWidestRy / Math.max(1, cSpanY);
    const botBandMeanOcc = botBandRows > 0 ? botBandOccSum / botBandRows : 0;

    // 4. Oklab + Cluster-RAG upper-vs-lower facet material separation (crown-scoped)
    let upperLowerContrast = 0;
    if (cSpanY >= 12 && cSpanX >= 10) {
      let uL = 0,
        uA = 0,
        uB = 0,
        uCnt = 0;
      let lL = 0,
        lA = 0,
        lB = 0,
        lRawLum = 0,
        lCnt = 0;
      for (const idx of compPixels[cid]) {
        if (thinOutline[idx] || isNarrowSupportStem[idx]) continue;
        const px = idx % width;
        const py = (idx / width) | 0;
        const relY = (py - cMinY) / cSpanY;
        const sFrac = Math.abs(px - midX) / Math.max(1, cSpanX * 0.5);
        if (topRun[idx] >= 1 && topRun[idx] <= 6 && relY <= 0.44) {
          uL += pixL[idx];
          uA += pixA[idx];
          uB += pixB[idx];
          uCnt++;
        } else if (relY >= 0.60 && relY <= 0.92 && sFrac <= 0.55 && luminance[idx] >= 0.14) {
          lL += pixL[idx];
          lA += pixA[idx];
          lB += pixB[idx];
          lRawLum += luminance[idx];
          lCnt++;
        }
      }
      if (uCnt >= 6 && lCnt >= 6) {
        const meanUL = uL / uCnt;
        const meanUA = uA / uCnt;
        const meanUB = uB / uCnt;
        const meanLL = lL / lCnt;
        const meanLA = lA / lCnt;
        const meanLB = lB / lCnt;
        compLowerRawLum[cid] = lRawLum / lCnt;
        upperLowerContrast = Math.sqrt(
          0.28 * (meanUL - meanLL) ** 2 + (meanUA - meanLA) ** 2 + (meanUB - meanLB) ** 2,
        );
        if (upperLowerContrast > 0.055) {
          hasDistinctLowerBody[cid] = 1;
          const cList = compClusters[cid];
          if (cList.length > 0) {
            const cQueue: number[] = [];
            for (const c of cList) {
              const cRelY = (clusterRag.clusterMinY[c] - cMinY) / cSpanY;
              const cdU = Math.sqrt(
                0.24 * (clusterRag.clusterMeanL[c] - meanUL) ** 2 +
                  (clusterRag.clusterMeanA[c] - meanUA) ** 2 +
                  (clusterRag.clusterMeanB[c] - meanUB) ** 2,
              );
              const cdL = Math.sqrt(
                0.24 * (clusterRag.clusterMeanL[c] - meanLL) ** 2 +
                  (clusterRag.clusterMeanA[c] - meanLA) ** 2 +
                  (clusterRag.clusterMeanB[c] - meanLB) ** 2,
              );
              if (clusterRag.clusterTopSkyFrac[c] >= 0.25 && cRelY <= 0.44 && cdU <= cdL + 0.01) {
                clusterInUpperRag[c] = 1;
                cQueue.push(c);
              }
            }
            for (let qh = 0; qh < cQueue.length; qh++) {
              const cur = cQueue[qh];
              for (const edge of clusterRag.neighbors[cur]) {
                const nb = edge.to;
                if (clusterInUpperRag[nb] || clusterRag.clusterCompId[nb] !== cid) continue;
                const nbSpanX = Math.max(
                  1,
                  clusterRag.clusterMaxX[nb] - clusterRag.clusterMinX[nb] + 1,
                );
                const isBelowCur = clusterRag.clusterMinY[nb] > clusterRag.clusterMinY[cur];
                const isWideHorizSeam =
                  edge.vertical &&
                  (edge.seamed >= Math.max(3, nbSpanX * 0.45) ||
                    (isBelowCur && edge.seamed > 0 && clusterRag.clusterAboveSeamFrac[nb] >= 0.45));
                if (isWideHorizSeam) {
                  if (isBelowCur) {
                    clusterSeamedLowerRag[nb] = 1;
                  }
                  continue;
                }
                const nbRelY = (clusterRag.clusterMinY[nb] - cMinY) / cSpanY;
                if (nbRelY > 0.66) continue;
                const nbdU = Math.sqrt(
                  0.24 * (clusterRag.clusterMeanL[nb] - meanUL) ** 2 +
                    (clusterRag.clusterMeanA[nb] - meanUA) ** 2 +
                    (clusterRag.clusterMeanB[nb] - meanUB) ** 2,
                );
                const nbdL = Math.sqrt(
                  0.24 * (clusterRag.clusterMeanL[nb] - meanLL) ** 2 +
                    (clusterRag.clusterMeanA[nb] - meanLA) ** 2 +
                    (clusterRag.clusterMeanB[nb] - meanLB) ** 2,
                );
                const nbMatch = Math.max(0, Math.min(1, 0.5 + (nbdL - nbdU) / 0.045));
                const stepOklab = Math.sqrt(
                  0.24 * (clusterRag.clusterMeanL[nb] - clusterRag.clusterMeanL[cur]) ** 2 +
                    (clusterRag.clusterMeanA[nb] - clusterRag.clusterMeanA[cur]) ** 2 +
                    (clusterRag.clusterMeanB[nb] - clusterRag.clusterMeanB[cur]) ** 2,
                );
                if (
                  nbMatch >= 0.48 ||
                  (edge.seamed === 0 && stepOklab < 0.055 && clusterRag.clusterMeanGeomNy[nb] >= 0.04)
                ) {
                  clusterInUpperRag[nb] = 1;
                  cQueue.push(nb);
                }
              }
            }
          }

          const rowMatchCnt = new Int32Array(cSpanY);
          const rowTotCnt = new Int32Array(cSpanY);
          for (const idx of compPixels[cid]) {
            const dU = Math.sqrt(
              0.24 * (pixL[idx] - meanUL) ** 2 +
                (pixA[idx] - meanUA) ** 2 +
                (pixB[idx] - meanUB) ** 2,
            );
            const dL = Math.sqrt(
              0.24 * (pixL[idx] - meanLL) ** 2 +
                (pixA[idx] - meanLA) ** 2 +
                (pixB[idx] - meanLB) ** 2,
            );
            let m = Math.max(0, Math.min(1, 0.5 + (dL - dU) / 0.045));
            if (dU > 0.11) {
              m *= Math.max(0, 1.0 - (dU - 0.11) / 0.07);
            }
            const cId = labels[idx];
            if (cId >= 0 && cId < clusterRag.clusterCount && !thinOutline[idx]) {
              if (clusterInUpperRag[cId] === 1 && m >= 0.36) {
                m = Math.max(m, 0.62);
              } else if (clusterSeamedLowerRag[cId] === 1 && m < 0.72) {
                m = Math.min(m, 0.32);
              }
            }
            upperFacetMatch[idx] = m;
            if (!thinOutline[idx] && !isNarrowSupportStem[idx]) {
              const ry = ((idx / width) | 0) - cMinY;
              if (ry >= 0 && ry < cSpanY) {
                rowTotCnt[ry]++;
                if (m >= 0.52) rowMatchCnt[ry]++;
              }
            }
          }
          const maxFacetRy = Math.min(cSpanY - 1, Math.round(cSpanY * 0.66));
          let lastRoofRy = 0;
          let missStreak = 0;
          for (let ry = 0; ry <= maxFacetRy; ry++) {
            if (rowTotCnt[ry] === 0) continue;
            const frac = rowMatchCnt[ry] / rowTotCnt[ry];
            if (frac >= 0.44) {
              lastRoofRy = ry;
              missStreak = 0;
            } else {
              missStreak++;
              if (missStreak >= 2 && ry >= 4) break;
            }
          }
          compUpperFacetH[cid] = lastRoofRy;
        }
      }
    }

    // 5. Continuous [0, 1] geometric fields (NO binary 0/1 morphological switches!)
    // (a) `foliageField`: explicit Canopy = 1.0; otherwise smooth lobed-skyline or serrated-taper relief,
    //     continuously damped when a contrasting roof sits atop a straight full-width architectural wall.
    const lobeScore = measureLobedHorizonScore(layer, compMap, cid, cMinX, cMaxX, cMinY, crownMaxY);
    const serrationScore =
      smoothstep(14, 22, cSpanY) *
      smoothstep(0.64, 0.42, topTaper) *
      smoothstep(0.42, 0.64, widestRelY) *
      smoothstep(1.2, 3.0, inwardNotches);
    const matSplit = smoothstep(0.045, 0.085, upperLowerContrast);
    const straightBase =
      smoothstep(0.72, 0.88, botBandMaxW / Math.max(1, crownMaxRowW)) *
      smoothstep(0.60, 0.76, botBandMeanOcc / Math.max(1, crownMaxRowW)) *
      (crownMaxY >= cMaxY - 2 ? 1 : 0);
    const archWallDamp = matSplit * straightBase;

    const foliage =
      layer.role === LayerRole.Canopy
        ? 1.0
        : clamp01(Math.max(lobeScore, serrationScore) * (1.0 - archWallDamp));
    compFoliageField[cid] = foliage;

    // (b) `apexTaper`: smooth conical apex tapering within a foliated volume
    const apexTaper =
      foliage *
      smoothstep(16, 24, cSpanY) *
      smoothstep(0.64, 0.36, topTaper) *
      smoothstep(0.40, 0.62, widestRelY);
    compApexTaper[cid] = apexTaper;

    // (c) `curvedVolume`: smooth unbroken curved grounded volume continuity (replaces `compIsGroundedDome` cliff!)
    const groundedFactor = layer.grounded === false ? 0.0 : 1.0;
    const matContinuity = 1.0 - matSplit;
    const taperBell =
      smoothstep(0.88, 0.64, topTaper) * smoothstep(0.18, 0.38, topTaper);
    const baseFullness =
      smoothstep(0.62, 0.82, botBandMaxW / Math.max(1, crownMaxRowW)) *
      smoothstep(0.54, 0.74, botBandMeanOcc / Math.max(1, crownMaxRowW));
    const lowBroadFactor = smoothstep(0.44, 0.66, widestRelY);
    compCurvedVolume[cid] = clamp01(
      groundedFactor * (1.0 - foliage) * matContinuity * taperBell * baseFullness * lowBroadFactor,
    );

    // 6. Extend support stems cleanly to contrasting lower trunks & stem-crown junction rows
    if (hasDistinctLowerBody[cid] && fullSpanY >= 14 && maxRowW >= 14) {
      for (const idx of compPixels[cid]) {
        if (isNarrowSupportStem[idx]) continue;
        const py = (idx / width) | 0;
        const ry = py - cMinY;
        if (ry < Math.max(8, Math.round(fullSpanY * 0.48))) continue;
        const rw = localRowRunW[idx];
        if (rw <= 0 || rw > maxRowW * 0.44) continue;
        if (py > widestY && upperFacetMatch[idx] < 0.38) {
          isNarrowSupportStem[idx] = 1;
        }
      }
    }
    // Upward 2-row color continuity from an already-identified narrow stem so the exact row
    // where a contrasting vertical trunk meets an overlapping lower foliage lobe stays stem.
    for (let pass = 0; pass < 2; pass++) {
      for (let py = cMaxY - 1; py > widestY; py--) {
        const row = py * width;
        for (let px = cMinX; px <= cMaxX; px++) {
          const i = row + px;
          if (!foreground[i] || compMap[i] !== cid || isNarrowSupportStem[i] || thinOutline[i]) continue;
          const below = i + width;
          if (!isNarrowSupportStem[below]) continue;
          const dStem = Math.hypot(
            0.5 * (pixL[i] - pixL[below]),
            pixA[i] - pixA[below],
            pixB[i] - pixB[below],
          );
          if (dStem < 0.045 && (hasDistinctLowerBody[cid] === 0 || upperFacetMatch[i] < 0.35)) {
            isNarrowSupportStem[i] = 1;
          }
        }
      }
    }
  }

  return {
    hasDistinctLowerBody,
    upperFacetMatch,
    compUpperFacetH,
    isNarrowSupportStem,
    compCrownMaxY,
    compFoliageField,
    compApexTaper,
    compCurvedVolume,
    compLowerRawLum,
  };
}
