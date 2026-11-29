import type { LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropTopologyIntrinsic } from "../topology/index.js";
import type { UpperFacetsAndStemsResult } from "./upper-facet.js";

const W_GAUSS5 = [1, 2, 3, 2, 1];

export interface TieredShelvesAndRimsResult {
  readonly bandMeanLum: Float32Array;
  readonly bandStdLum: Float32Array;
  readonly tierRunMap: Float32Array;
  readonly validCapRimMask: Uint8Array;
}

/**
 * Geometric Primitive D: Broad Tiered / Stepped Internal Shelf Cushions &
 * Scale/Exposure-Adaptive Outlined Architectural Top-Cap Rims.
 *
 * Uses continuous `compFoliageField` and `compApexTaper` instead of binary morphological switches.
 */
export function analyzeTieredShelvesAndRims(
  layer: LayerGBuffer25D,
  topo: PropTopologyIntrinsic,
  facets: UpperFacetsAndStemsResult,
): TieredShelvesAndRimsResult {
  const {
    width,
    height,
    foreground,
    luminance,
    thinOutline,
    paintedLightSignal,
    normalY,
    curvature,
    collisionLedge,
    silhouetteDistance: silDist,
    labels,
  } = layer;
  const {
    compMap,
    nextCid,
    compMinY,
    compPixels,
    topRun,
    botRun,
    localRowRunW,
    localRowMidX,
    smoothNy,
    silNormalY,
    smoothLum,
    compMeanLum,
    compStdLum,
    clusterRag,
  } = topo;
  const {
    hasDistinctLowerBody,
    upperFacetMatch,
    isNarrowSupportStem,
    compCrownMaxY,
    compFoliageField,
    compApexTaper,
  } = facets;
  const count = width * height;

  const bandMeanLum = new Float32Array(count);
  const bandStdLum = new Float32Array(count).fill(0.04);

  for (let cid = 0; cid < nextCid; cid++) {
    const cMinY = compMinY[cid];
    const cSpanY = Math.max(1, compCrownMaxY[cid] - cMinY + 1);
    const rSum = new Float64Array(cSpanY);
    const rSum2 = new Float64Array(cSpanY);
    const rCnt = new Int32Array(cSpanY);
    let cSum = 0;
    let cSum2 = 0;
    let cTot = 0;
    for (const idx of compPixels[cid]) {
      if (thinOutline[idx] || isNarrowSupportStem[idx]) continue;
      const ry = ((idx / width) | 0) - cMinY;
      if (ry < 0 || ry >= cSpanY) continue;
      const sl = smoothLum[idx];
      rSum[ry] += sl;
      rSum2[ry] += sl * sl;
      rCnt[ry]++;
      cSum += sl;
      cSum2 += sl * sl;
      cTot++;
    }
    const crownMean = cTot > 0 ? cSum / cTot : compMeanLum[cid];
    const crownStd = cTot > 0 ? Math.sqrt(Math.max(0, cSum2 / cTot - crownMean * crownMean)) : compStdLum[cid];
    const winMean = new Float32Array(cSpanY);
    const winStd = new Float32Array(cSpanY);
    const halfWin = Math.max(6, Math.min(12, Math.round(cSpanY * 0.16)));
    for (let ry = 0; ry < cSpanY; ry++) {
      let s = 0,
        s2 = 0,
        c = 0;
      const k0 = Math.max(0, ry - halfWin);
      const k1 = Math.min(cSpanY - 1, ry + halfWin);
      for (let k = k0; k <= k1; k++) {
        s += rSum[k];
        s2 += rSum2[k];
        c += rCnt[k];
      }
      if (c >= 4) {
        const m = s / c;
        winMean[ry] = m;
        winStd[ry] = Math.sqrt(Math.max(0, s2 / c - m * m));
      } else {
        winMean[ry] = crownMean;
        winStd[ry] = crownStd;
      }
    }
    for (const idx of compPixels[cid]) {
      const ry = Math.max(0, Math.min(cSpanY - 1, ((idx / width) | 0) - cMinY));
      bandMeanLum[idx] = winMean[ry];
      bandStdLum[idx] = Math.max(0.025, winStd[ry]);
    }
  }

  const rawTierSeed = new Uint8Array(count);
  const rawTierStepsOut = new Uint8Array(count);
  const rawTierHasOutSeam = new Uint8Array(count);
  const rawCapRimSeed = new Uint8Array(count);

  for (let x = 0; x < width; x++) {
    let sawCrease = false;
    let prevCid = -1;
    for (let y = 1; y < height; y++) {
      const i = y * width + x;
      const cid = compMap[i];
      if (!foreground[i] || cid < 0 || cid !== prevCid) {
        sawCrease = false;
        prevCid = cid;
        continue;
      }
      const foliage = compFoliageField[cid];
      if (thinOutline[i]) {
        const isInternalCrease =
          foliage >= 0.4 &&
          y > 0 &&
          y + 1 < height &&
          foreground[i - width] === 1 &&
          foreground[i + width] === 1 &&
          compMap[i - width] === cid &&
          compMap[i + width] === cid;
        sawCrease = isInternalCrease;
        continue;
      }
      if (isNarrowSupportStem[i]) {
        sawCrease = false;
        continue;
      }

      const bMean = bandMeanLum[i];
      const bStd = bandStdLum[i];
      const sl = smoothLum[i];

      const aboveY = Math.max(0, y - 3);
      const above6Y = Math.max(0, y - 6);
      const probeX = localRowMidX[i];
      const aboveIdx = aboveY * width + probeX;
      const above6Idx = above6Y * width + probeX;
      const wNow = localRowRunW[i];
      const wUp3 = foreground[aboveIdx] && compMap[aboveIdx] === cid ? localRowRunW[aboveIdx] : 0;
      const wUp6 = foreground[above6Idx] && compMap[above6Idx] === cid ? localRowRunW[above6Idx] : wUp3;
      const prevSlope = Math.max(0, wUp3 - wUp6);
      const rowStepsOut = wNow > wUp3 + 2 && wNow - wUp3 > Math.max(2, prevSlope + 1);
      let stepsOutward = false;
      if (rowStepsOut) {
        if (topRun[i] <= 4 || silNormalY[i] >= 0.18) {
          stepsOutward = true;
        } else if (wUp3 > 0) {
          const midUp3 = localRowMidX[aboveIdx];
          const curL = probeX - wNow * 0.5;
          const curR = probeX + wNow * 0.5;
          const upL = midUp3 - wUp3 * 0.5;
          const upR = midUp3 + wUp3 * 0.5;
          const leftStep = upL - curL;
          const rightStep = curR - upR;
          if (leftStep >= 2 && x - curL <= Math.min(12, leftStep + 3)) stepsOutward = true;
          if (rightStep >= 2 && curR - x <= Math.min(12, rightStep + 3)) stepsOutward = true;
        }
      }
      const hasOutAbove =
        thinOutline[i - width] === 1 &&
        ((x > 0 && thinOutline[i - width - 1] === 1) ||
          (x < width - 1 && thinOutline[i - width + 1] === 1));

      const cSpanY = Math.max(1, compCrownMaxY[cid] - compMinY[cid] + 1);
      const maxCapH = Math.max(3, Math.min(6, Math.round(cSpanY * 0.055)));
      const lumScale = Math.max(0.50, Math.min(1.0, compMeanLum[cid] / 0.42));
      const capLumFloor = Math.max(0.24, Math.min(0.45, compMeanLum[cid] + 0.04));

      const hasOutAtUp1 =
        y >= 2 &&
        thinOutline[i - width] === 1 &&
        foreground[i - width * 2] === 1 &&
        compMap[i - width * 2] === cid;
      const hasOutAtUp2 =
        !hasOutAtUp1 &&
        y >= 3 &&
        thinOutline[i - width * 2] === 1 &&
        foreground[i - width * 3] === 1 &&
        compMap[i - width * 3] === cid &&
        luminance[i] >= luminance[i - width] + 0.10 * lumScale;
      const seamDy = hasOutAtUp1 ? 1 : hasOutAtUp2 ? 2 : 0;
      const seamIdx = seamDy > 0 ? i - width * seamDy : -1;
      const hasAnyOutSeamAbove =
        seamDy > 0 &&
        ((x > 0 &&
          (thinOutline[seamIdx - 1] === 1 ||
            thinOutline[seamIdx - width - 1] === 1 ||
            thinOutline[seamIdx + width - 1] === 1)) ||
          (x < width - 1 &&
            (thinOutline[seamIdx + 1] === 1 ||
              thinOutline[seamIdx - width + 1] === 1 ||
              thinOutline[seamIdx + width + 1] === 1)));
      let onFlaredCollar = false;
      const flareProbeA = Math.max(8, Math.round(cSpanY * 0.14));
      const flareProbeB = Math.max(14, Math.round(cSpanY * 0.25));
      if (foliage < 0.5 && y >= flareProbeB && botRun[i] >= 5) {
        const upAIdx = (y - flareProbeA) * width + probeX;
        const upBIdx = (y - flareProbeB) * width + probeX;
        const wUpA = foreground[upAIdx] && compMap[upAIdx] === cid ? localRowRunW[upAIdx] : wNow;
        const wUpB = foreground[upBIdx] && compMap[upBIdx] === cid ? localRowRunW[upBIdx] : wUpA;
        if (wNow >= wUpA + 3 && wUpA - wUpB <= 2) {
          onFlaredCollar = true;
        }
      }
      const hasSharpCollarStepAbove =
        onFlaredCollar &&
        y >= 2 &&
        foreground[i - width] === 1 &&
        compMap[i - width] === cid &&
        !thinOutline[i - width] &&
        luminance[i] - luminance[i - width] >= 0.16 * lumScale;

      if (
        foliage < 0.5 &&
        (hasAnyOutSeamAbove || hasSharpCollarStepAbove) &&
        botRun[i] >= 5 &&
        smoothNy[i] >= -0.35 &&
        luminance[i] >= capLumFloor
      ) {
        const capL = luminance[i];
        const aboveStartDy = seamDy > 0 ? seamDy + 1 : 1;
        let wallAboveSum = 0;
        let wallAboveCnt = 0;
        for (let dy = aboveStartDy; dy <= aboveStartDy + 6 && y - dy >= 0 && wallAboveCnt < 3; dy++) {
          const ui = (y - dy) * width + x;
          if (!foreground[ui] || compMap[ui] !== cid) break;
          if (!thinOutline[ui]) {
            wallAboveSum += luminance[ui];
            wallAboveCnt++;
          }
        }
        const wallAboveL = wallAboveCnt > 0 ? wallAboveSum / wallAboveCnt : 1.0;

        let capH = 1;
        let hitBottomBound = false;
        const dropDelta = 0.12 * lumScale;
        for (let dy = 1; dy <= maxCapH && y + dy < height; dy++) {
          const bi = (y + dy) * width + x;
          if (!foreground[bi] || compMap[bi] !== cid || thinOutline[bi] || luminance[bi] <= capL - dropDelta) {
            hitBottomBound = true;
            break;
          }
          capH++;
        }
        if (!hitBottomBound && y + maxCapH + 1 < height) {
          const bExtra = (y + maxCapH + 1) * width + x;
          if (!foreground[bExtra] || compMap[bExtra] !== cid || thinOutline[bExtra] || luminance[bExtra] <= capL - dropDelta) {
            hitBottomBound = true;
          }
        }

        let faceBelowSum = 0;
        let faceBelowCnt = 0;
        for (let dy = capH + 1; dy <= capH + 6 && y + dy < height && faceBelowCnt < 3; dy++) {
          const by = y + dy;
          const bi = by * width + x;
          if (!foreground[bi] || compMap[bi] !== cid) break;
          if (!thinOutline[bi]) {
            faceBelowSum += luminance[bi];
            faceBelowCnt++;
          } else {
            let sideSum = 0;
            let sideCnt = 0;
            if (x > 0 && foreground[bi - 1] && compMap[bi - 1] === cid && !thinOutline[bi - 1]) {
              sideSum += luminance[bi - 1];
              sideCnt++;
            }
            if (x + 1 < width && foreground[bi + 1] && compMap[bi + 1] === cid && !thinOutline[bi + 1]) {
              sideSum += luminance[bi + 1];
              sideCnt++;
            }
            if (sideCnt > 0) {
              faceBelowSum += sideSum / sideCnt;
              faceBelowCnt++;
            }
          }
        }
        const faceBelowL = faceBelowCnt > 0 ? faceBelowSum / faceBelowCnt : 0;

        const isFramedTopCap =
          wallAboveCnt >= 2 &&
          faceBelowCnt >= 2 &&
          hitBottomBound &&
          capH <= maxCapH &&
          capL >= wallAboveL + 0.14 * lumScale &&
          capL >= faceBelowL + 0.08 * lumScale &&
          faceBelowL >= Math.max(0.12, 0.24 * lumScale);

        const isFlaredCollarShoulder =
          !isFramedTopCap &&
          onFlaredCollar &&
          wallAboveCnt >= 2 &&
          capL >= wallAboveL + 0.14 * lumScale &&
          silDist[i] <= Math.max(6.0, maxCapH * 2.0) &&
          hitBottomBound &&
          capH <= maxCapH;

        if (isFlaredCollarShoulder) {
          rawCapRimSeed[i] = 1;
        } else if (isFramedTopCap) {
          const seedC = labels[i];
          if (
            seedC < 0 ||
            seedC >= clusterRag.clusterCount ||
            clusterRag.clusterEnclosedInset[seedC] === 0
          ) {
            rawCapRimSeed[i] = 1;
          }
        }
      }

      const onDistinctLowerWall =
        foliage < 0.4 &&
        hasDistinctLowerBody[cid] === 1 &&
        upperFacetMatch[i] < 0.38 &&
        !stepsOutward &&
        !hasOutAbove;

      const isFramedHorizontalLedge =
        hasOutAbove && stepsOutward && smoothNy[i] >= 0.08 && sl >= bMean + 0.05 * bStd;
      const rawLumAbove1 =
        y >= 1 && foreground[i - width] && compMap[i - width] === cid && !thinOutline[i - width]
          ? luminance[i - width]
          : luminance[i];
      const rawLumAbove2 =
        y >= 2 && foreground[i - width * 2] && compMap[i - width * 2] === cid && !thinOutline[i - width * 2]
          ? luminance[i - width * 2]
          : rawLumAbove1;
      const minRawLumAbove = Math.min(rawLumAbove1, rawLumAbove2);
      const below5Y = Math.min(height - 1, y + 5);
      const below5Idx = below5Y * width + probeX;
      const hasBelow5 = foreground[below5Idx] && compMap[below5Idx] === cid;
      const wDown5 = hasBelow5 ? localRowRunW[below5Idx] : wNow;
      let hasOutwardBulgeBelow = false;
      if (hasBelow5 && wDown5 - wNow > Math.max(3, prevSlope + 2)) {
        if (topRun[i] <= 4 || silNormalY[i] >= 0.18) {
          hasOutwardBulgeBelow = true;
        } else {
          const midDown5 = localRowMidX[below5Idx];
          const curL = probeX - wNow * 0.5;
          const curR = probeX + wNow * 0.5;
          const downL = midDown5 - wDown5 * 0.5;
          const downR = midDown5 + wDown5 * 0.5;
          const leftBulge = curL - downL;
          const rightBulge = downR - curR;
          if (leftBulge >= 2 && x - curL <= Math.min(12, leftBulge + 3)) hasOutwardBulgeBelow = true;
          if (rightBulge >= 2 && curR - x <= Math.min(12, rightBulge + 3)) hasOutwardBulgeBelow = true;
        }
      }
      const hasTrueSilhouetteProtrusion =
        stepsOutward || (hasOutwardBulgeBelow && silDist[i] <= Math.max(8, cSpanY * 0.14));
      const isProtrudingSubStructureRim =
        foliage < 0.5 &&
        !hasOutAbove &&
        (y === 0 || !thinOutline[i - width]) &&
        hasTrueSilhouetteProtrusion &&
        botRun[i] >= 4 &&
        smoothNy[i] >= -0.28 &&
        luminance[i] >= 0.28 * lumScale &&
        ((minRawLumAbove < 0.24 * lumScale && luminance[i] - minRawLumAbove >= 0.08 * lumScale) ||
          (collisionLedge[i] === 1 && minRawLumAbove < 0.26 * lumScale && luminance[i] - minRawLumAbove >= 0.05 * lumScale));

      // Smoothly interpolated crease & tier thresholds driven by `foliage`
      // Never seed interior tiers on a strongly downward-facing underside (`smoothNy < -0.15 && silNormalY < -0.20`).
      const isUnderside = smoothNy[i] < -0.15 && silNormalY[i] < -0.20;
      const tierLumThreshold = bMean + (0.04 - 0.07 * foliage) * bStd;
      const minTierNy = -0.05 - 0.37 * foliage;
      const tierNyOk =
        !isUnderside &&
        botRun[i] >= 4 &&
        (smoothNy[i] >= minTierNy || (foliage >= 0.4 && silNormalY[i] >= 0.10));
      const isCreaseHere =
        sl < bMean - (0.12 - 0.01 * foliage) * bStd ||
        (foliage < 0.5 && smoothNy[i] < -0.05) ||
        (curvature[i] < -0.06 - 0.01 * foliage && sl < bMean);

      if (isProtrudingSubStructureRim) {
        rawTierSeed[i] = 1;
        rawTierStepsOut[i] = 1;
        sawCrease = false;
      } else if (isCreaseHere) {
        sawCrease = true;
      } else if (
        isFramedHorizontalLedge ||
        (collisionLedge[i] === 1 && normalY[i] >= 0.14 && stepsOutward) ||
        (foliage >= 0.4 &&
          botRun[i] >= 4 &&
          topRun[i] >= 1 &&
          topRun[i] <= 3 &&
          silNormalY[i] >= 0.18 &&
          sl >= bMean - 0.08 * bStd) ||
        ((!hasOutAbove || foliage >= 0.4) &&
          !onDistinctLowerWall &&
          sawCrease &&
          sl >= tierLumThreshold &&
          tierNyOk &&
          (foliage >= 0.35 || stepsOutward))
      ) {
        rawTierSeed[i] = 1;
        if (stepsOutward) rawTierStepsOut[i] = 1;
        if (hasOutAbove) rawTierHasOutSeam[i] = 1;
        sawCrease = false;
      }
    }
  }

  const validTierSeed = new Uint8Array(count);
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    let x = 0;
    while (x < width) {
      if (!rawTierSeed[row + x]) {
        x++;
        continue;
      }
      const cid = compMap[row + x];
      const foliage = compFoliageField[cid];
      const start = x;
      let stepsOut = 0;
      let outSeam = 0;
      let lumSum = 0;
      let cnt = 0;
      while (x < width) {
        const idx = row + x;
        if (rawTierSeed[idx] && compMap[idx] === cid) {
          if (rawTierStepsOut[idx]) stepsOut++;
          if (rawTierHasOutSeam[idx]) outSeam++;
          lumSum += smoothLum[idx];
          cnt++;
          x++;
        } else if (
          x + 1 < width &&
          rawTierSeed[idx + 1] &&
          compMap[idx + 1] === cid &&
          foreground[idx] &&
          !thinOutline[idx]
        ) {
          x++;
        } else {
          break;
        }
      }
      const runW = x - start;
      const midIdx = row + ((start + x) >> 1);
      const rowSpanW = Math.max(1, localRowRunW[midIdx]);
      const avgLum = cnt > 0 ? lumSum / cnt : 0;

      let isEnclosedBrightInset = false;
      if (stepsOut === 0) {
        const midCluster = labels[midIdx];
        if (
          midCluster >= 0 &&
          midCluster < clusterRag.clusterCount &&
          clusterRag.clusterEnclosedInset[midCluster] === 1
        ) {
          isEnclosedBrightInset = true;
        }
      }
      if (!isEnclosedBrightInset && stepsOut === 0 && outSeam < 4 && runW < rowSpanW * 0.45) {
        const leftProbeX = Math.max(0, start - 3);
        const rightProbeX = Math.min(width - 1, x + 2);
        const li = row + leftProbeX;
        const ri = row + rightProbeX;
        if (
          foreground[li] &&
          foreground[ri] &&
          compMap[li] === cid &&
          compMap[ri] === cid &&
          smoothLum[li] < avgLum - 0.14 &&
          smoothLum[ri] < avgLum - 0.14 &&
          Math.abs(smoothNy[li]) < 0.12 &&
          Math.abs(smoothNy[ri]) < 0.12
        ) {
          isEnclosedBrightInset = true;
        }
      }

      const isBroadOrStepped =
        stepsOut >= 2 ||
        outSeam >= 5 ||
        (foliage >= 0.35 && runW >= 3 && (runW >= rowSpanW * 0.18 || runW >= 5)) ||
        (runW >= 4 && (runW >= rowSpanW * 0.28 || runW >= 9));

      if (isBroadOrStepped && !isEnclosedBrightInset) {
        for (let rx = start; rx < x; rx++) {
          const pi = row + rx;
          if (!foreground[pi] || thinOutline[pi] || isNarrowSupportStem[pi]) continue;
          if (!rawTierStepsOut[pi] && foliage < 0.4) {
            const pc = labels[pi];
            if (pc >= 0 && pc < clusterRag.clusterCount) {
              if (clusterRag.clusterEnclosedInset[pc] === 1) continue;
              if (
                clusterRag.clusterTopSkyFrac[pc] < 0.15 &&
                clusterRag.clusterAboveMeanLum[pc] >= 0 &&
                Math.abs(clusterRag.clusterMeanGeomNy[pc]) < 0.14 &&
                (clusterRag.clusterBelowMeanLum[pc] >= clusterRag.clusterMeanLum[pc] - 0.035 ||
                  clusterRag.clusterMeanLum[pc] < compMeanLum[cid])
              ) {
                continue;
              }
            }
          }
          validTierSeed[pi] = 1;
        }
      }
    }
  }

  const validCapRimMask = new Uint8Array(count);
  for (let c = 0; c < clusterRag.clusterCount; c++) {
    if (
      clusterRag.clusterArea[c] < 4 ||
      clusterRag.clusterIsOutline[c] ||
      clusterRag.clusterEnclosedInset[c] === 1
    ) {
      continue;
    }
    const cid = clusterRag.clusterCompId[c];
    if (cid < 0 || compFoliageField[cid] >= 0.5) continue;
    const cSpanY = Math.max(1, compCrownMaxY[cid] - compMinY[cid] + 1);
    const maxCapH = Math.max(3, Math.min(6, Math.round(cSpanY * 0.055)));
    const spanX = clusterRag.clusterMaxX[c] - clusterRag.clusterMinX[c] + 1;
    const spanY = clusterRag.clusterMaxY[c] - clusterRag.clusterMinY[c] + 1;
    if (spanX < 4 || spanY > maxCapH + 1) continue;
    const aboveL = clusterRag.clusterAboveMeanLum[c];
    const belowL = clusterRag.clusterBelowMeanLum[c];
    if (aboveL < 0 || belowL < 0) continue;
    const lumScale = Math.max(0.50, Math.min(1.0, compMeanLum[cid] / 0.42));
    const capLumFloor = Math.max(0.24, Math.min(0.45, compMeanLum[cid] + 0.04));
    const cLum = clusterRag.clusterMeanLum[c];
    if (
      clusterRag.clusterAboveSeamFrac[c] >= 0.45 &&
      clusterRag.clusterBelowSeamFrac[c] >= 0.35 &&
      cLum >= capLumFloor &&
      cLum >= aboveL + 0.14 * lumScale &&
      cLum >= belowL + 0.08 * lumScale &&
      belowL >= Math.max(0.12, 0.24 * lumScale) &&
      clusterRag.clusterMeanGeomNy[c] >= -0.35
    ) {
      const cPixels = layer.clusters[c]?.pixels;
      if (cPixels) {
        for (let k = 0; k < cPixels.length; k++) {
          const pi = cPixels[k];
          if (foreground[pi] && !thinOutline[pi] && !isNarrowSupportStem[pi] && botRun[pi] >= 4) {
            validCapRimMask[pi] = 1;
            validTierSeed[pi] = 1;
          }
        }
      }
    }
  }
  {
    const rimVis = new Uint8Array(count);
    const rimQ = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      if (!rawCapRimSeed[i] || rimVis[i]) continue;
      const cid = compMap[i];
      const cSpanY = Math.max(1, compCrownMaxY[cid] - compMinY[cid] + 1);
      const maxCapFill = Math.max(2, Math.min(5, Math.round(cSpanY * 0.045)));
      const lumScale = Math.max(0.50, Math.min(1.0, compMeanLum[cid] / 0.42));
      let head = 0;
      let tail = 0;
      rimQ[tail++] = i;
      rimVis[i] = 1;
      let minRx = i % width;
      let maxRx = minRx;
      while (head < tail) {
        const cur = rimQ[head++];
        const cx = cur % width;
        const cy = (cur / width) | 0;
        if (cx < minRx) minRx = cx;
        if (cx > maxRx) maxRx = cx;
        for (let dy = -2; dy <= 2; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -2; dx <= 2; dx++) {
            if (dx === 0 && dy === 0) continue;
            if (Math.abs(dx) === 2 && Math.abs(dy) === 2) continue;
            const nx = cx + dx;
            if (nx < 0 || nx >= width) continue;
            const ni = ny * width + nx;
            if (rawCapRimSeed[ni] && !rimVis[ni] && compMap[ni] === cid) {
              rimVis[ni] = 1;
              rimQ[tail++] = ni;
            }
          }
        }
      }
      const spanX = maxRx - minRx + 1;
      if (tail >= 4 && spanX >= 4) {
        for (let k = 0; k < tail; k++) {
          const si = rimQ[k];
          const sx = si % width;
          const sy = (si / width) | 0;
          const seedL = luminance[si];
          validCapRimMask[si] = 1;
          validTierSeed[si] = 1;
          for (let dy = 1; dy <= maxCapFill && sy + dy < height; dy++) {
            const bi = (sy + dy) * width + sx;
            if (
              !foreground[bi] ||
              compMap[bi] !== cid ||
              thinOutline[bi] ||
              isNarrowSupportStem[bi] ||
              luminance[bi] < seedL - 0.10 * lumScale
            ) {
              break;
            }
            validCapRimMask[bi] = 1;
          }
        }
      }
    }
  }

  const rawTierRun = new Float32Array(count).fill(999);
  for (let x = 0; x < width; x++) {
    let tRun = 999;
    let prevCid = -1;
    for (let y = 0; y < height; y++) {
      const i = y * width + x;
      const cid = compMap[i];
      if (!foreground[i] || cid < 0 || cid !== prevCid || thinOutline[i] || isNarrowSupportStem[i]) {
        tRun = 999;
        prevCid = cid;
        continue;
      }
      if (validTierSeed[i]) {
        tRun = 0;
      } else if (tRun < 999) {
        const bMean = bandMeanLum[i];
        const bStd = bandStdLum[i];
        const foliage = compFoliageField[cid];
        const taper = compApexTaper[cid];
        const minContNy = -0.06 - 0.42 * foliage;
        const nyContOk =
          botRun[i] >= (foliage >= 0.4 ? 1 : 4) &&
          (smoothNy[i] >= minContNy || (foliage < 0.4 && tRun < 3.5 && smoothNy[i] >= -0.28));
        const maxShallowRun = 2 + 2 * taper;
        const enteredDarkRecess =
          foliage < 0.4 &&
          luminance[i] < 0.22 &&
          (luminance[i] < luminance[i - width] * 0.65 || smoothLum[i] < bMean - 0.5 * bStd);
        const contLumOk = enteredDarkRecess
          ? false
          : foliage >= 0.4
            ? (tRun < 2 &&
                (smoothLum[i] >= bMean + (0.02 - 0.08 * taper) * bStd || (taper > 0.4 && luminance[i] >= 0.30)) &&
                paintedLightSignal[i] >= -0.015) ||
              (taper > 0.35 &&
                tRun < maxShallowRun &&
                smoothLum[i] >= bMean + 0.04 * bStd &&
                paintedLightSignal[i] >= -0.002 &&
                Math.abs(luminance[i] - luminance[i - width]) < 0.025)
            : smoothLum[i] >= bMean - 0.10 * bStd || tRun < 2 || (tRun < 3.5 && smoothLum[i] >= 0.26);
        if (nyContOk && contLumOk) {
          tRun = Math.min(999, tRun + 1);
        } else {
          tRun = 999;
        }
      }
      rawTierRun[i] = tRun;
    }
  }

  const tierRunMap = new Float32Array(count).fill(999);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i] || thinOutline[i] || isNarrowSupportStem[i]) continue;
      const cid = compMap[i];
      let sum = 0;
      let wSum = 0;
      for (let dx = -2; dx <= 2; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= width) continue;
        const ni = row + nx;
        if (foreground[ni] && compMap[ni] === cid && rawTierRun[ni] < 20) {
          const w = W_GAUSS5[dx + 2];
          sum += w * rawTierRun[ni];
          wSum += w;
        }
      }
      if (rawTierRun[i] < 20) {
        tierRunMap[i] = wSum > 0 ? 0.55 * rawTierRun[i] + 0.45 * (sum / wSum) : rawTierRun[i];
      } else if (wSum >= 6) {
        tierRunMap[i] = sum / wSum + 0.8;
      }
    }
  }

  return { bandMeanLum, bandStdLum, tierRunMap, validCapRimMask };
}
