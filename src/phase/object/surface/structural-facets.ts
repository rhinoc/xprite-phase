import type { LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropTopologyIntrinsic } from "../topology/index.js";
import type { UpperFacetsAndStemsResult } from "./upper-facet.js";

export interface StructuralFacetsResult {
  /** 1 on flat/bevelled open-sky top decks and recessed upper parapet decks. */
  readonly hasLowerFacadeSeam: Uint8Array;
  /** 1 on scale-invariant seam-bounded projecting shelves / slanted eaves. */
  readonly seamShelf: Uint8Array;
  /** 1 on structural return-edge / under-eave shadow barriers & embedded front-facing inset interiors. */
  readonly structuralBarrier: Uint8Array;
}

function chromaDist(layer: LayerGBuffer25D, a: number, b: number): number {
  return Math.hypot(layer.pixA[a] - layer.pixA[b], layer.pixB[a] - layer.pixB[b]);
}

function differsPigment(layer: LayerGBuffer25D, a: number, b: number): boolean {
  const minC = Math.min(
    Math.hypot(layer.pixA[a], layer.pixB[a]),
    Math.hypot(layer.pixA[b], layer.pixB[b]),
  );
  return chromaDist(layer, a, b) > 0.036 + 0.42 * minC;
}

function differsMaterial(layer: LayerGBuffer25D, a: number, b: number): boolean {
  if (differsPigment(layer, a, b)) return true;
  const dL = layer.pixL[a] - layer.pixL[b];
  const dA = layer.pixA[a] - layer.pixA[b];
  const dB = layer.pixB[a] - layer.pixB[b];
  return Math.hypot(0.55 * dL, dA, dB) > 0.065;
}

function isDarkStructuralBoundary(layer: LayerGBuffer25D, idx: number, refLum: number): boolean {
  if (layer.thinOutline[idx] === 1) return true;
  const lum = layer.luminance[idx];
  if (lum < 0.16 && (refLum <= 0 || lum < refLum * 0.52)) return true;
  return refLum > 0 && ((lum < 0.22 && lum < refLum * 0.68) || (lum < 0.26 && lum < refLum * 0.58));
}

/**
 * Unified, scale-invariant 2D structural-facet analysis with zero asset-specific templates:
 * 1. Open-sky flat/bevelled top decks, bright upper decks above shaded shafts, & recessed parapet decks (`hasLowerFacadeSeam`).
 * 2. Pattern-invariant seam-bounded projecting shelves / slanted eaves (`seamShelf` + under-eave `structuralBarrier`).
 * 3. Embedded front-facing enclosed facets (`structuralBarrier` below their sky-exposed upper crest).
 */
export function analyzeStructuralFacets(
  layer: LayerGBuffer25D,
  topo: PropTopologyIntrinsic,
  facets: UpperFacetsAndStemsResult,
): StructuralFacetsResult {
  const { width, height, foreground, luminance, thinOutline, labels } = layer;
  const {
    rawComp,
    numRaw,
    rawArea,
    rawMinX,
    rawMaxX,
    rawMinY,
    rawMaxY,
    rawSumL,
    rawStdLum,
    rawOwnerCid,
    compMap,
    nextCid,
    compMinX,
    compMaxX,
    compMinY,
    compPixels,
    compMeanLum,
    smoothLum,
    topRun,
    botRun,
    topBorderFullBleed,
    croppedTopCol,
    silNormalY,
    clusterRag,
  } = topo;
  const {
    hasDistinctLowerBody,
    upperFacetMatch,
    compLowerRawLum,
    compCrownMaxY,
    compFoliageField,
  } = facets;
  const count = width * height;

  const hasLowerFacadeSeam = new Uint8Array(count);
  const seamShelf = new Uint8Array(count);
  const structuralBarrier = new Uint8Array(count);

  // =========================================================================
  // 1A. Open-sky flat/bevelled top decks & seam-bounded upper slabs (`rawComp`)
  // =========================================================================
  for (let r = 0; r < numRaw; r++) {
    const rW = rawMaxX[r] - rawMinX[r] + 1;
    const rH = rawMaxY[r] - rawMinY[r] + 1;
    if (rW < 6 || rH < 2 || rawArea[r] < 12) continue;
    const fillRatio = rawArea[r] / Math.max(1, rW * rH);
    if (fillRatio < 0.45 || rawStdLum[r] > 0.16) continue;

    const ownerCid = rawOwnerCid[r];
    if (ownerCid < 0 || compFoliageField[ownerCid] >= 0.5) continue;
    const cMinY = compMinY[ownerCid];
    const cSpanY = Math.max(1, compCrownMaxY[ownerCid] - cMinY + 1);
    const cSpanX = Math.max(1, compMaxX[ownerCid] - compMinX[ownerCid] + 1);

    let topSkyCols = 0;
    let botSeamOverSolidCols = 0;
    let minTopY = height;
    let maxTopY = 0;
    for (let x = rawMinX[r]; x <= rawMaxX[r]; x++) {
      let colTop = -1;
      let colBot = -1;
      for (let y = rawMinY[r]; y <= rawMaxY[r]; y++) {
        if (rawComp[y * width + x] === r) {
          if (colTop < 0) colTop = y;
          colBot = y;
        }
      }
      if (colTop < 0) continue;
      if (colTop < minTopY) minTopY = colTop;
      if (colTop > maxTopY) maxTopY = colTop;

      const isCropped = topBorderFullBleed || croppedTopCol[x] === 1;
      if (
        !isCropped &&
        (colTop === 0 ||
          !foreground[(colTop - 1) * width + x] ||
          (colTop >= 2 && thinOutline[(colTop - 1) * width + x] && !foreground[(colTop - 2) * width + x]))
      ) {
        topSkyCols++;
      }

      if (
        colBot + 1 < height &&
        foreground[(colBot + 1) * width + x] &&
        thinOutline[(colBot + 1) * width + x]
      ) {
        let lowerSolid = 0;
        for (let ly = colBot + 2; ly <= Math.min(height - 1, colBot + 14); ly++) {
          const li = ly * width + x;
          if (foreground[li] && !thinOutline[li]) lowerSolid++;
        }
        if (lowerSolid >= 3) botSeamOverSolidCols++;
      }
    }

    const topFlatness = maxTopY - minTopY;
    const openSkyFlatDeck =
      topSkyCols >= rW * 0.65 &&
      botSeamOverSolidCols >= rW * 0.68 &&
      topFlatness <= Math.max(6, Math.round(rH * 0.45));

    if (openSkyFlatDeck) {
      const rawMeanL = rawSumL[r] / Math.max(1, rawArea[r]);
      let belowLumSum = 0;
      let belowLumW = 0;
      for (let x = rawMinX[r]; x <= rawMaxX[r]; x++) {
        const by0 = rawMaxY[r] + 2;
        const by1 = Math.min(height - 1, rawMaxY[r] + 10);
        for (let y = by0; y <= by1; y++) {
          const bi = y * width + x;
          if (foreground[bi] && !thinOutline[bi] && compMap[bi] === ownerCid) {
            belowLumSum += luminance[bi];
            belowLumW++;
          }
        }
      }
      const belowMeanL = belowLumW > 0 ? belowLumSum / belowLumW : rawMeanL;
      const isThinDeck = rH <= Math.max(5, Math.round(cSpanY * 0.16));
      if (rH > cSpanY * 0.30 && rawMeanL < belowMeanL + 0.04) {
        continue;
      }
      if (!isThinDeck && rH > cSpanY * 0.48 && rawMeanL < belowMeanL - 0.02) {
        continue;
      }
    }

    let recessedUpperDeck = false;
    if (!openSkyFlatDeck && botSeamOverSolidCols >= rW * 0.52 && fillRatio >= 0.48 && rW >= 10 && rH >= 4) {
      const rawMeanL = rawSumL[r] / Math.max(1, rawArea[r]);
      const lowerRefL = compLowerRawLum[ownerCid] > 0 ? compLowerRawLum[ownerCid] : compMeanLum[ownerCid];
      const inUpperRecessedBand =
        rW >= cSpanX * 0.34 &&
        rawMinY[r] <= cMinY + cSpanY * 0.32 &&
        rawMaxY[r] <= cMinY + cSpanY * 0.52;
      if (inUpperRecessedBand) {
        const brighterDeck =
          rawMeanL >= lowerRefL + 0.065 && rawMeanL >= compMeanLum[ownerCid] + 0.04;
        if (brighterDeck) {
          recessedUpperDeck = true;
        }
      }
    }

    if (openSkyFlatDeck || recessedUpperDeck) {
      for (let y = rawMinY[r]; y <= rawMaxY[r]; y++) {
        const row = y * width;
        for (let x = rawMinX[r]; x <= rawMaxX[r]; x++) {
          if (rawComp[row + x] === r) hasLowerFacadeSeam[row + x] = 1;
        }
      }
    }
  }

  // =========================================================================
  // 1B. Bright flat/crenellated top deck above a shaded vertical shaft separated
  //     by an outlined eave/parapet seam (pure top-down photometric geometry).
  // =========================================================================
  for (let cid = 0; cid < nextCid; cid++) {
    if (compFoliageField[cid] >= 0.5) continue;
    const cMinY = compMinY[cid];
    const cSpanY = Math.max(1, compCrownMaxY[cid] - cMinY + 1);
    const cSpanX = Math.max(1, compMaxX[cid] - compMinX[cid] + 1);
    if (cSpanY < 20 || cSpanX < 14) continue;

    const topBandY = cMinY + Math.round(cSpanY * 0.22);
    let topMinX = width;
    let topMaxX = -1;
    for (const idx of compPixels[cid]) {
      const py = (idx / width) | 0;
      if (py <= topBandY) {
        const px = idx % width;
        if (px < topMinX) topMinX = px;
        if (px > topMaxX) topMaxX = px;
      }
    }
    const topSpanW = topMaxX >= topMinX ? topMaxX - topMinX + 1 : 0;
    if (topSpanW < cSpanX * 0.65) continue;

    let shaftSum = 0;
    let shaftCnt = 0;
    let upperBrightCnt = 0;
    let upperTotalCnt = 0;
    const midX = (compMinX[cid] + compMaxX[cid]) * 0.5;
    for (const idx of compPixels[cid]) {
      if (thinOutline[idx]) continue;
      const py = (idx / width) | 0;
      const px = idx % width;
      const relY = (py - cMinY) / cSpanY;
      const sFrac = Math.abs(px - midX) / Math.max(1, cSpanX * 0.5);
      if (relY >= 0.48 && relY <= 0.86 && sFrac <= 0.65) {
        shaftSum += smoothLum[idx];
        shaftCnt++;
      } else if (relY <= 0.40) {
        upperTotalCnt++;
      }
    }
    if (shaftCnt < 12 || upperTotalCnt < 12) continue;
    const lowerShaftL = shaftSum / shaftCnt;
    for (const idx of compPixels[cid]) {
      if (thinOutline[idx]) continue;
      const py = (idx / width) | 0;
      const relY = (py - cMinY) / cSpanY;
      if (relY <= 0.40 && smoothLum[idx] >= lowerShaftL + 0.085) {
        upperBrightCnt++;
      }
    }
    if (upperBrightCnt < Math.max(18, upperTotalCnt * 0.16)) continue;

    const deckCutoffY = cMinY + Math.round(cSpanY * 0.42);
    const seamMinY = cMinY + Math.round(cSpanY * 0.16);
    let outlinedSeamCols = 0;
    for (let x = compMinX[cid]; x <= compMaxX[cid]; x++) {
      let sawBrightAbove = false;
      for (let y = cMinY; y <= deckCutoffY; y++) {
        const i = y * width + x;
        if (!foreground[i] || compMap[i] !== cid) continue;
        if (!thinOutline[i] && smoothLum[i] >= lowerShaftL + 0.075) {
          sawBrightAbove = true;
        } else if (sawBrightAbove && thinOutline[i] && y >= seamMinY) {
          let belowBright = false;
          for (let dy = 1; dy <= 3 && y + dy <= deckCutoffY; dy++) {
            const bi = (y + dy) * width + x;
            if (foreground[bi] && compMap[bi] === cid && !thinOutline[bi] && smoothLum[bi] >= lowerShaftL + 0.075) {
              belowBright = true;
              break;
            }
          }
          if (!belowBright) {
            outlinedSeamCols++;
            break;
          }
        }
      }
    }
    // Also recognize a continuous full-width horizontal bevel lip (e.g. a slightly darker trim row
    // separating a bright top deck from a lower facade even without a black ink divider).
    let bevelSeamY = -1;
    if (outlinedSeamCols < Math.max(10, topSpanW * 0.42)) {
      let bestBevelCols = 0;
      const maxBevelY = cMinY + Math.round(cSpanY * 0.56);
      for (let y = cMinY + Math.max(8, Math.round(cSpanY * 0.25)); y <= maxBevelY; y++) {
        let darkStepCols = 0;
        let rowCols = 0;
        for (let x = compMinX[cid]; x <= compMaxX[cid]; x++) {
          const i = y * width + x;
          if (!foreground[i] || compMap[i] !== cid || thinOutline[i]) continue;
          rowCols++;
          const up = (y - 2) * width + x;
          if (
            y >= cMinY + 3 &&
            foreground[up] &&
            compMap[up] === cid &&
            !thinOutline[up] &&
            luminance[up] - luminance[i] >= 0.12 &&
            luminance[i] <= lowerShaftL + 0.06
          ) {
            darkStepCols++;
          }
        }
        if (rowCols >= topSpanW * 0.75 && darkStepCols >= rowCols * 0.80 && darkStepCols > bestBevelCols) {
          bestBevelCols = darkStepCols;
          bevelSeamY = y;
        }
      }
      if (bevelSeamY < 0) continue;
    }

    if (bevelSeamY >= 0) {
      for (let x = compMinX[cid]; x <= compMaxX[cid]; x++) {
        for (let y = cMinY; y < bevelSeamY; y++) {
          const i = y * width + x;
          if (foreground[i] && compMap[i] === cid && !thinOutline[i]) {
            hasLowerFacadeSeam[i] = 1;
          }
        }
      }
      continue;
    }

    for (let x = compMinX[cid]; x <= compMaxX[cid]; x++) {
      let inDeck = true;
      for (let y = cMinY; y <= deckCutoffY && inDeck; y++) {
        const i = y * width + x;
        if (!foreground[i] || compMap[i] !== cid) continue;
        if (thinOutline[i]) {
          let belowBright = false;
          for (let dy = 1; dy <= 3 && y + dy <= deckCutoffY; dy++) {
            const bi = (y + dy) * width + x;
            if (foreground[bi] && compMap[bi] === cid && !thinOutline[bi] && smoothLum[bi] >= lowerShaftL + 0.075) {
              belowBright = true;
              break;
            }
          }
          if (!belowBright && y > cMinY + Math.round(cSpanY * 0.18)) {
            inDeck = false;
          }
          continue;
        }
        if (
          smoothLum[i] >= lowerShaftL + 0.075 ||
          (hasDistinctLowerBody[cid] === 1 && upperFacetMatch[i] >= 0.55 && smoothLum[i] >= lowerShaftL + 0.04) ||
          (topRun[i] <= 4 && smoothLum[i] >= lowerShaftL + 0.03)
        ) {
          hasLowerFacadeSeam[i] = 1;
        } else if (y > cMinY + Math.round(cSpanY * 0.24) && smoothLum[i] < lowerShaftL + 0.02) {
          inDeck = false;
        }
      }
    }
  }

  // =========================================================================
  // 1C. Recessed upper parapet decks via Cluster RAG (even when deck is darker
  //     than the surrounding parapet and front crenellations touch without ink).
  // =========================================================================
  for (let c = 0; c < clusterRag.clusterCount; c++) {
    if (clusterRag.clusterIsOutline[c] || clusterRag.clusterArea[c] < 24) continue;
    const cid = clusterRag.clusterCompId[c];
    if (cid < 0 || compFoliageField[cid] >= 0.5) continue;
    const cMinY = compMinY[cid];
    const cSpanY = Math.max(1, compCrownMaxY[cid] - cMinY + 1);
    const cSpanX = Math.max(1, compMaxX[cid] - compMinX[cid] + 1);
    const minX = clusterRag.clusterMinX[c];
    const maxX = clusterRag.clusterMaxX[c];
    const minY = clusterRag.clusterMinY[c];
    const maxY = clusterRag.clusterMaxY[c];
    const spanX = maxX - minX + 1;
    const spanY = maxY - minY + 1;

    if (spanX < cSpanX * 0.36 || spanY < 4 || spanY > cSpanY * 0.42) continue;
    if (minY > cMinY + cSpanY * 0.32 || maxY > cMinY + cSpanY * 0.54) continue;
    if (clusterRag.clusterAboveSeamFrac[c] < 0.45) continue;

    let rearSkyRimCols = 0;
    let frontRimCols = 0;
    let colCount = 0;
    const maxRimThickness = Math.max(6, Math.round(cSpanY * 0.28));
    for (let x = minX; x <= maxX; x++) {
      let cTop = -1;
      let cBot = -1;
      for (let y = minY; y <= maxY; y++) {
        if (labels[y * width + x] === c) {
          if (cTop < 0) cTop = y;
          cBot = y;
        }
      }
      if (cTop < 0) continue;
      colCount++;

      let ry = cTop - 1;
      while (ry >= cMinY && cTop - ry <= 4 && isDarkStructuralBoundary(layer, ry * width + x, luminance[cTop * width + x])) {
        ry--;
      }
      if (ry >= cMinY && foreground[ry * width + x] && compMap[ry * width + x] === cid) {
        const rearIdx = ry * width + x;
        if (topRun[rearIdx] <= maxRimThickness && differsPigment(layer, cTop * width + x, rearIdx)) {
          rearSkyRimCols++;
        }
      }

      let fy = cBot + 1;
      while (fy < height && fy - cBot <= 4 && isDarkStructuralBoundary(layer, fy * width + x, luminance[cBot * width + x])) {
        fy++;
      }
      if (fy < height && foreground[fy * width + x] && compMap[fy * width + x] === cid) {
        const frontIdx = fy * width + x;
        if (differsPigment(layer, cBot * width + x, frontIdx)) {
          frontRimCols++;
        }
      }
    }

    if (colCount >= 8 && rearSkyRimCols >= colCount * 0.55 && frontRimCols >= colCount * 0.55) {
      const pixels = layer.clusters[c]?.pixels;
      if (pixels) {
        for (let k = 0; k < pixels.length; k++) {
          const pi = pixels[k];
          if (foreground[pi] && !thinOutline[pi]) {
            hasLowerFacadeSeam[pi] = 1;
          }
        }
      }
    }
  }

  // =========================================================================
  // 2. Pattern-Invariant Seam-Bounded Projecting Shelves & Slanted Eaves
  // =========================================================================
  interface SeamBandCol {
    x: number;
    top: number;
    depth: number;
    shadowEnd: number;
    cid: number;
  }
  const colBands: SeamBandCol[][] = Array.from({ length: width }, () => []);

  for (let x = 0; x < width; x++) {
    for (let y = 2; y < height - 4; y++) {
      const i = y * width + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      if (cid < 0 || compFoliageField[cid] >= 0.5 || thinOutline[i]) continue;
      const lumHere = luminance[i];
      if (lumHere < 0.14) continue;
      const cSpanY = Math.max(1, compCrownMaxY[cid] - compMinY[cid] + 1);
      if (botRun[i] < Math.max(4, Math.round(cSpanY * 0.08))) continue;

      const up1 = i - width;
      if (!foreground[up1] || compMap[up1] !== cid) continue;
      let refRibbonLum = lumHere;
      for (let dy = 1; dy <= 5 && y + dy < height; dy++) {
        const ri = (y + dy) * width + x;
        if (!foreground[ri] || compMap[ri] !== cid || thinOutline[ri]) break;
        if (luminance[ri] > refRibbonLum) refRibbonLum = luminance[ri];
      }
      if (isDarkStructuralBoundary(layer, i, refRibbonLum)) continue;
      if (!isDarkStructuralBoundary(layer, up1, refRibbonLum)) continue;

      const maxSeamThick = Math.max(3, Math.round(cSpanY * 0.08));
      let rearY = y - 2;
      while (
        rearY >= 0 &&
        y - rearY <= maxSeamThick &&
        foreground[rearY * width + x] &&
        compMap[rearY * width + x] === cid &&
        isDarkStructuralBoundary(layer, rearY * width + x, refRibbonLum)
      ) {
        rearY--;
      }
      if (rearY < 0 || !foreground[rearY * width + x] || compMap[rearY * width + x] !== cid) continue;
      const rearIdx = rearY * width + x;
      if (thinOutline[rearIdx] || luminance[rearIdx] < 0.14) continue;

      const maxRibbonDepth = Math.max(4, Math.round(cSpanY * 0.34));
      let depth = 0;
      let shadowEnd = -1;
      let frontIdx = -1;
      for (let d = 2; d <= maxRibbonDepth && y + d < height - 2; d++) {
        const j = (y + d) * width + x;
        if (!foreground[j] || compMap[j] !== cid) break;
        const prevLum = luminance[j - width];
        if (!isDarkStructuralBoundary(layer, j, Math.max(lumHere, prevLum))) continue;

        let fy = y + d + 1;
        const maxShadowRecess = Math.max(6, Math.round(cSpanY * 0.24));
        while (
          fy < height &&
          fy - (y + d) <= maxShadowRecess &&
          foreground[fy * width + x] &&
          compMap[fy * width + x] === cid &&
          isDarkStructuralBoundary(layer, fy * width + x, Math.max(lumHere, prevLum))
        ) {
          fy++;
        }
        if (fy < height && foreground[fy * width + x] && compMap[fy * width + x] === cid) {
          const candFront = fy * width + x;
          if (!thinOutline[candFront] && luminance[candFront] >= 0.14) {
            depth = d;
            shadowEnd = fy - 1;
            frontIdx = candFront;
            break;
          }
        }
      }
      if (depth < 2 || frontIdx < 0) continue;

      if (!differsMaterial(layer, rearIdx, frontIdx)) continue;
      const botRibbonIdx = (y + depth - 1) * width + x;
      if (!differsMaterial(layer, i, frontIdx) && !differsMaterial(layer, botRibbonIdx, frontIdx)) {
        continue;
      }

      colBands[x].push({ x, top: y, depth, shadowEnd, cid });
      y += depth;
    }
  }

  const usedBand = new Set<SeamBandCol>();
  for (let x = 0; x < width; x++) {
    for (const seed of colBands[x]) {
      if (usedBand.has(seed)) continue;
      const chain: SeamBandCol[] = [seed];
      usedBand.add(seed);
      let cur = seed;
      let nx = x + 1;
      while (nx < width) {
        let best: SeamBandCol | null = null;
        let bestErr = 99;
        const maxDepthDelta = Math.max(2, Math.round(cur.depth * 0.35));
        for (const cand of colBands[nx]) {
          if (usedBand.has(cand) || cand.cid !== cur.cid) continue;
          const dt = Math.abs(cand.top - cur.top);
          const dd = Math.abs(cand.depth - cur.depth);
          if (dt <= 1 && dd <= maxDepthDelta && dt + dd < bestErr) {
            best = cand;
            bestErr = dt + dd;
          }
        }
        if (!best && nx + 1 < width) {
          for (const cand of colBands[nx + 1]) {
            if (usedBand.has(cand) || cand.cid !== cur.cid) continue;
            const dt = Math.abs(cand.top - cur.top);
            const dd = Math.abs(cand.depth - cur.depth);
            if (dt <= 1 && dd <= maxDepthDelta && dt + dd < bestErr) {
              best = cand;
              bestErr = dt + dd;
            }
          }
          if (best) nx++;
        }
        if (!best) break;
        chain.push(best);
        usedBand.add(best);
        cur = best;
        nx++;
      }

      const span = chain[chain.length - 1].x - chain[0].x + 1;
      let depthSum = 0;
      for (const c of chain) depthSum += c.depth;
      const avgDepth = depthSum / chain.length;
      const cSpanX = Math.max(1, compMaxX[seed.cid] - compMinX[seed.cid] + 1);

      if (
        span < Math.max(8, avgDepth * 2.0) ||
        span < cSpanX * 0.24 ||
        chain.length < span * 0.72
      ) {
        continue;
      }

      for (let ci = 0; ci < chain.length; ci++) {
        const col = chain[ci];
        const fillColumn = (fx: number, fTop: number, fDepth: number, fShadowEnd: number) => {
          for (let dy = 0; dy < fDepth; dy++) {
            const idx = (fTop + dy) * width + fx;
            if (compMap[idx] === col.cid && !thinOutline[idx]) {
              seamShelf[idx] = 1;
            }
          }
          const sealBottom = Math.min(height - 1, fShadowEnd + 2);
          for (let sy = fTop + fDepth; sy <= sealBottom; sy++) {
            const idx = sy * width + fx;
            if (!foreground[idx] || compMap[idx] !== col.cid) break;
            structuralBarrier[idx] = 1;
          }
        };
        fillColumn(col.x, col.top, col.depth, col.shadowEnd);
        if (ci + 1 < chain.length && chain[ci + 1].x === col.x + 2) {
          const next = chain[ci + 1];
          fillColumn(
            col.x + 1,
            Math.round(0.5 * (col.top + next.top)),
            Math.round(0.5 * (col.depth + next.depth)),
            Math.round(0.5 * (col.shadowEnd + next.shadowEnd)),
          );
        }
      }
    }
  }

  // =========================================================================
  // 3. Scale-Invariant Embedded Front-Facing Enclosed Facets
  // =========================================================================
  const islandId = new Int32Array(count).fill(-1);
  const queue = new Int32Array(count);
  const darkBorder = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    if (!foreground[i]) continue;
    const cid = compMap[i];
    const cMeanL = cid >= 0 ? compMeanLum[cid] : 0.35;
    if (thinOutline[i] || (luminance[i] < 0.14 && cMeanL > 0.22)) {
      darkBorder[i] = 1;
    }
  }

  for (let i = 0; i < count; i++) {
    if (!foreground[i] || darkBorder[i] || islandId[i] >= 0) continue;
    const cid = compMap[i];
    if (cid < 0 || compFoliageField[cid] >= 0.5) continue;

    let head = 0;
    let tail = 0;
    const id = i;
    islandId[i] = id;
    queue[tail++] = i;
    let minX = i % width;
    let maxX = minX;
    let minY = (i / width) | 0;
    let maxY = minY;

    while (head < tail) {
      const cur = queue[head++];
      const cx = cur % width;
      const cy = (cur / width) | 0;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;
      if (cx > 0) {
        const ni = cur - 1;
        if (foreground[ni] && !darkBorder[ni] && compMap[ni] === cid && islandId[ni] < 0) {
          islandId[ni] = id;
          queue[tail++] = ni;
        }
      }
      if (cx + 1 < width) {
        const ni = cur + 1;
        if (foreground[ni] && !darkBorder[ni] && compMap[ni] === cid && islandId[ni] < 0) {
          islandId[ni] = id;
          queue[tail++] = ni;
        }
      }
      if (cy > 0) {
        const ni = cur - width;
        if (foreground[ni] && !darkBorder[ni] && compMap[ni] === cid && islandId[ni] < 0) {
          islandId[ni] = id;
          queue[tail++] = ni;
        }
      }
      if (cy + 1 < height) {
        const ni = cur + width;
        if (foreground[ni] && !darkBorder[ni] && compMap[ni] === cid && islandId[ni] < 0) {
          islandId[ni] = id;
          queue[tail++] = ni;
        }
      }
    }

    const spanX = maxX - minX + 1;
    const spanY = maxY - minY + 1;
    if (spanX < 3 || spanY < 3) continue;

    const cSpanX = Math.max(1, compMaxX[cid] - compMinX[cid] + 1);
    const cSpanY = Math.max(1, compCrownMaxY[cid] - compMinY[cid] + 1);

    const maxBorderStep = Math.max(2, Math.min(8, Math.round(Math.min(spanX, spanY) * 0.20)));
    let topSkyCols = 0;
    let topBorderUnderSolidCols = 0;
    let botBorderAnchoredCols = 0;
    let sideBorderRows = 0;
    let flankedLowerRows = 0;
    let colCount = 0;
    let rowCount = 0;

    for (let x = minX; x <= maxX; x++) {
      let cTop = -1;
      let cBot = -1;
      for (let y = minY; y <= maxY; y++) {
        if (islandId[y * width + x] === id) {
          if (cTop < 0) cTop = y;
          cBot = y;
        }
      }
      if (cTop < 0) continue;
      colCount++;

      let uy = cTop - 1;
      let sawTopDark = false;
      while (uy >= 0 && cTop - uy <= maxBorderStep && foreground[uy * width + x] && darkBorder[uy * width + x]) {
        sawTopDark = true;
        uy--;
      }
      if (uy < 0 || !foreground[uy * width + x]) {
        topSkyCols++;
      } else if (sawTopDark && compMap[uy * width + x] === cid) {
        topBorderUnderSolidCols++;
      }

      let dy = cBot + 1;
      let sawBotDark = false;
      while (dy < height && dy - cBot <= maxBorderStep && foreground[dy * width + x] && darkBorder[dy * width + x]) {
        sawBotDark = true;
        dy++;
      }
      if (sawBotDark && dy < height && foreground[dy * width + x]) {
        botBorderAnchoredCols++;
      } else if (sawBotDark && (dy >= height || !foreground[dy * width + x])) {
        botBorderAnchoredCols++;
      }
    }

    const midY = minY + Math.floor(spanY * 0.45);
    let maxFlankedRowSpan = cSpanX;
    for (let y = minY; y <= maxY; y++) {
      let cL = -1;
      let cR = -1;
      for (let x = minX; x <= maxX; x++) {
        if (islandId[y * width + x] === id) {
          if (cL < 0) cL = x;
          cR = x;
        }
      }
      if (cL < 0) continue;
      rowCount++;
      let lx = cL - 1;
      let sawLDark = false;
      while (lx >= 0 && cL - lx <= maxBorderStep && foreground[y * width + lx] && darkBorder[y * width + lx]) {
        sawLDark = true;
        lx--;
      }
      let rx = cR + 1;
      let sawRDark = false;
      while (rx < width && rx - cR <= maxBorderStep && foreground[y * width + rx] && darkBorder[y * width + rx]) {
        sawRDark = true;
        rx++;
      }
      if (sawLDark && sawRDark) sideBorderRows++;
      if (
        y >= midY &&
        lx >= 0 &&
        rx < width &&
        foreground[y * width + lx] &&
        foreground[y * width + rx]
      ) {
        flankedLowerRows++;
        let extL = lx;
        while (extL > 0 && foreground[y * width + (extL - 1)]) extL--;
        let extR = rx;
        while (extR + 1 < width && foreground[y * width + (extR + 1)]) extR++;
        const rowSpan = extR - extL + 1;
        if (rowSpan > maxFlankedRowSpan) maxFlankedRowSpan = rowSpan;
      }
    }

    if (colCount === 0 || rowCount === 0) continue;
    const isNarrowFlankedInset =
      spanX <= maxFlankedRowSpan * 0.72 &&
      sideBorderRows >= rowCount * 0.60 &&
      botBorderAnchoredCols >= colCount * 0.60 &&
      flankedLowerRows >= Math.max(2, Math.floor((maxY - midY + 1) * 0.45));

    if (isNarrowFlankedInset && topSkyCols >= colCount * 0.55) {
      const crestRows = Math.max(1, Math.round(spanY * 0.22));
      for (let k = 0; k < tail; k++) {
        const pi = queue[k];
        if (hasLowerFacadeSeam[pi] || seamShelf[pi]) continue;
        const py = (pi / width) | 0;
        if (py > minY + crestRows || silNormalY[pi] < 0.20) {
          structuralBarrier[pi] = 1;
        }
      }
      continue;
    }

    const isFramedLowerPanel =
      topSkyCols <= Math.max(2, Math.floor(colCount * 0.06)) &&
      topBorderUnderSolidCols >= colCount * 0.72 &&
      sideBorderRows >= rowCount * 0.55 &&
      botBorderAnchoredCols >= colCount * 0.65 &&
      minY >= compMinY[cid] + 2 &&
      spanY >= Math.max(5, Math.round(cSpanY * 0.18));
    if (isFramedLowerPanel) {
      let anyDeckOrShelf = false;
      for (let k = 0; k < tail; k++) {
        const pi = queue[k];
        if (hasLowerFacadeSeam[pi] || seamShelf[pi]) {
          anyDeckOrShelf = true;
          break;
        }
      }
      if (!anyDeckOrShelf) {
        for (let k = 0; k < tail; k++) {
          structuralBarrier[queue[k]] = 1;
        }
      }
    }
  }

  return { hasLowerFacadeSeam, seamShelf, structuralBarrier };
}
