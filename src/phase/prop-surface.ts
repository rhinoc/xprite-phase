import { LayerRole, type LayerGBuffer25D } from "../base/types.js";
import { analyzePropTopology } from "./prop-topology.js";

const W_GAUSS5 = [1, 2, 3, 2, 1];

/**
 * Purely geometric, asset-agnostic 2.5D surface intrinsic cache for any `Prop`, `Canopy`, or `WaterProp` layer.
 * Contains ONLY general topological, differential-geometry (smoothed normals, sloped contours, tiered ridges),
 * photometric (Oklab), and local-scale geometry — zero game-asset categories or color rules.
 */
export interface PropCanopySurfaceIntrinsic {
  readonly pixL: Float32Array;
  readonly pixA: Float32Array;
  readonly pixB: Float32Array;
  readonly compMap: Int32Array;
  readonly compMinX: number[];
  readonly compMaxX: number[];
  readonly compMinY: number[];
  readonly compMaxY: number[];
  readonly compPixels: number[][];
  readonly compHasInterior: Uint8Array;
  readonly compCelRank: Float32Array;
  readonly rowCelRank: Float32Array;
  readonly topRun: Uint16Array;
  readonly botRun: Uint16Array;
  readonly smoothSpanY: Float32Array;
  readonly compLedgeRows: Float32Array;
  readonly localRowRunW: Uint16Array;
  readonly topBorderFullBleed: boolean;
  readonly croppedTopCol: Uint8Array;
  /** Edge-preserving intra-component smoothed 2.5D normals (eliminates 1px texture jitter while preserving macro form). */
  readonly smoothNx: Float32Array;
  readonly smoothNy: Float32Array;
  /** Local geometric surface relief/roughness magnitude for windward clinging catchiness. */
  readonly localRelief: Float32Array;
  /** Lighting-invariant geometric silhouette normals (-1 left / +1 right, +1 up / -1 down on outer curved flanks). */
  readonly silNormalX: Float32Array;
  readonly silNormalY: Float32Array;
  /** Local 3D flank catchiness in [0, 1] (0 on flat uniform 2D cards/facades, >0 on curved/faceted/textured 3D flanks). */
  readonly flankCatchiness: Float32Array;
  /** 3x3 intra-component smoothed luminance & per-component stats. */
  readonly smoothLum: Float32Array;
  readonly compMeanLum: Float32Array;
  readonly compStdLum: Float32Array;
  /**
   * Geometric Primitive A — Wedge / Gable / Cone (Sloped Upper Silhouette):
   * - `contourEaveY[i]`: lower shoulder/eave Y of the local sloped top contour (-1 if flat horizontal).
   * - `contourRise[i]`: vertical rise (peak-to-eave height in px) of the local sloped top contour (0 for flat boxes).
   * - `contourSideFrac[i]`: normalized lateral offset from local ridge peak to shoulder in [0, 1].
   * - `smoothTopDist[i]`: horizontally regularized distance from the open-sky top silhouette.
   */
  readonly contourEaveY: Int16Array;
  readonly contourRise: Float32Array;
  readonly contourSideFrac: Float32Array;
  readonly smoothTopDist: Float32Array;
  /**
   * Geometric Primitive B — Dome / Convex Volume:
   * Scale-adaptive dome-step-aware vertical drop from each local convex lobe's apex.
   */
  readonly dropFromApexMap: Float32Array;
  /**
   * Color-agnostic Oklab Upper-vs-Lower Facet Continuity:
   * - `hasDistinctLowerBody[cid]`: 1 when component has distinct upper-cap vs lower-facade/stem material.
   * - `upperFacetMatch[i]`: continuous [0, 1] affinity to the open-sky upper facet (1 = upper roof/crown/deck, 0 = distinct lower wall/stem).
   * - `isNarrowSupportStem[i]`: 1 on narrow vertical support stems/pedestals below a wider upper volume.
   */
  readonly hasDistinctLowerBody: Uint8Array;
  readonly upperFacetMatch: Float32Array;
  /** Vertical extent (px from compMinY) of a continuous distinct upper roof/cap facet down to its eave. */
  readonly compUpperFacetH: Uint16Array;
  /** 1 for grounded domes / hemispheres / mounds whose silhouette widens continuously down to a broad base. */
  readonly compIsGroundedDome: Uint8Array;
  readonly isNarrowSupportStem: Uint8Array;
  /** 1 for components with multi-tier / conical / canopy volume topology (widening downward or declared Canopy). */
  readonly compIsMultiTierVolume: Uint8Array;
  /** 1 for narrow-spire conical multi-tier foliage (e.g. pines/conifers with serrated boughs) needing scattered airy bough tufts. */
  readonly compIsConicalFoliage: Uint8Array;
  /** Row-local sliding-window luminance mean & std for multi-tier bough/shelf detection across tall shaded cones. */
  readonly bandMeanLum: Float32Array;
  readonly bandStdLum: Float32Array;
  /** Tiered / stepped internal shelf distance (rows below a broad concave-to-convex crest or outward step). */
  readonly tierRunMap: Float32Array;
  /** Outlined narrow sunlit protruding architectural rim / cornice / arch / flared-collar top-cap strip (8-connected). */
  readonly validCapRimMask: Uint8Array;
  /** 3D Slab / Prism / Crenellated Deck top-face indicator. */
  readonly hasLowerFacadeSeam: Uint8Array;
}

/**
 * Precompute per-layer Oklab color, topological connected components, edge-preserving smoothed normals,
 * sloped upper-contour geometry, broad tiered shelf ridges, and scale-adaptive vertical thickness.
 * Cached per layer across interactive parameter/preset/wind changes.
 */
export function analyzePropCanopySurfaceIntrinsic(
  layer: LayerGBuffer25D,
): PropCanopySurfaceIntrinsic {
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
  const count = width * height;

  const topo = analyzePropTopology(layer);
  const {
    pixL,
    pixA,
    pixB,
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
    compMaxY,
    compPixels,
    compHasInterior,
    compCelRank,
    rowCelRank,
    topRun,
    botRun,
    smoothSpanY,
    compLedgeRows,
    localRowRunW,
    localRowMidX,
    topBorderFullBleed,
    croppedTopCol,
    smoothNx,
    smoothNy,
    localRelief,
    silNormalX,
    silNormalY,
    flankCatchiness,
    smoothLum,
    compMeanLum,
    compStdLum,
    clusterRag,
  } = topo;

  // Group non-outline `@xprite/lighter` clusters by owning component and raw interior region for O(1) RAG queries
  const compClusters: number[][] = Array.from({ length: nextCid }, () => []);
  const rawClusters: number[][] = Array.from({ length: numRaw }, () => []);
  for (let c = 0; c < clusterRag.clusterCount; c++) {
    if (clusterRag.clusterArea[c] === 0 || clusterRag.clusterIsOutline[c]) continue;
    const ccid = clusterRag.clusterCompId[c];
    if (ccid >= 0 && ccid < nextCid) compClusters[ccid].push(c);
    const crid = clusterRag.clusterRawId[c];
    if (crid >= 0 && crid < numRaw) rawClusters[crid].push(c);
  }
  const clusterInUpperRag = new Uint8Array(clusterRag.clusterCount);
  const clusterSeamedLowerRag = new Uint8Array(clusterRag.clusterCount);

  // ---------------------------------------------------------------------------
  // 5. Geometric Primitive A: Wedge / Gable / Cone (Sloped Upper Silhouette)
  //    + Geometric Primitive B: Dome / Convex Volume (Scale-Adaptive Local Apex Drop)
  //    + Color-Agnostic Oklab Upper-vs-Lower Facet Continuity & Narrow Support Stem
  // ---------------------------------------------------------------------------
  const contourEaveY = new Int16Array(count).fill(-1);
  const contourRise = new Float32Array(count);
  const contourSideFrac = new Float32Array(count);
  const smoothTopDist = new Float32Array(count).fill(999);
  const dropFromApexMap = new Float32Array(count);

  // Per-component Oklab upper-cap vs lower-body material separation (zero color or asset hardcoding!)
  const hasDistinctLowerBody = new Uint8Array(nextCid);
  const upperFacetMatch = new Float32Array(count).fill(1.0);
  const compUpperFacetH = new Uint16Array(nextCid);
  const compIsGroundedDome = new Uint8Array(nextCid);
  const isNarrowSupportStem = new Uint8Array(count);
  const compIsTieredOrTapered = new Uint8Array(nextCid);
  const compIsMultiTierVolume = new Uint8Array(nextCid);
  const compIsConicalFoliage = new Uint8Array(nextCid);
  const compLowerRawLum = new Float32Array(nextCid);
  const compWidestRowY = new Int32Array(nextCid);
  const compMaxRowW = new Int32Array(nextCid);

  for (let cid = 0; cid < nextCid; cid++) {
    const cMinX = compMinX[cid];
    const cMaxX = compMaxX[cid];
    const cMinY = compMinY[cid];
    const cMaxY = compMaxY[cid];
    const cSpanX = Math.max(1, cMaxX - cMinX + 1);
    const cSpanY = Math.max(1, cMaxY - cMinY + 1);
    const midX = (cMinX + cMaxX) * 0.5;

    // Row-width & occupied-pixel profile for purely geometric tapering / serrated bough steps / hollow-arch / narrow-stem detection
    const rowMinX = new Int32Array(cSpanY).fill(width);
    const rowMaxX = new Int32Array(cSpanY).fill(-1);
    const rowOccupiedW = new Int32Array(cSpanY);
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
    let outwardSteps = 0;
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
      // Record the FIRST row reaching full width (`rw > maxRowW`, not `>=`):
      // a peaked house reaches full width at its eave (~35-45%) and drops straight down,
      // whereas a widening cone/conifer or grounded dome keeps expanding into its lower tiers (>= 58%)!
      if (ry <= Math.round(cSpanY * 0.88) && rw > maxRowW) {
        maxRowW = rw;
        widestRy = ry;
      }
      if (ry > 1 && rw >= prevW + 2) outwardSteps++;
      if (ry > 1 && ry <= Math.round(cSpanY * 0.85) && rw <= prevW - 2) inwardNotches++;
      prevW = rw;
    }
    compWidestRowY[cid] = cMinY + widestRy;
    compMaxRowW[cid] = maxRowW;

    const topTaper = topBandMaxW / Math.max(1, maxRowW);
    const hasSerratedTiers = inwardNotches >= 2;
    if (
      layer.role === LayerRole.Canopy ||
      (cSpanY >= 18 && (topTaper < 0.72 || outwardSteps >= 4))
    ) {
      compIsTieredOrTapered[cid] = 1;
    }
    // True multi-tier / conical / canopy volume:
    // - Declared `Canopy` layers, OR non-Canopy serrated multi-tier silhouettes (`inwardNotches >= 2`,
    //   such as conifers/pagodas whose tiers step in and out rather than a smooth solid stone cone!).
    if (
      layer.role === LayerRole.Canopy ||
      (cSpanY >= 20 && widestRy >= cSpanY * 0.58 && topTaper < 0.56 && hasSerratedTiers)
    ) {
      compIsMultiTierVolume[cid] = 1;
      if (
        cSpanY >= 20 &&
        topTaper < 0.58 &&
        widestRy >= cSpanY * 0.52 &&
        (layer.role === LayerRole.Canopy || hasSerratedTiers)
      ) {
        compIsConicalFoliage[cid] = 1;
      }
    }
    // Grounded hemisphere / dome / mound / igloo / boulder:
    // silhouette widens continuously down to a broad SOLID base (`botBandMaxOcc >= maxRowW * 0.65`,
    // excluding hollow two-legged arches!) with a rounded upper arch (`topTaper >= 0.34`),
    // mutually exclusive with permeable conical foliage and explicitly skipping floating layers (`grounded === false`)!
    const botBandMeanOcc = botBandRows > 0 ? botBandOccSum / botBandRows : 0;
    if (
      layer.role !== LayerRole.Canopy &&
      layer.grounded !== false &&
      compIsConicalFoliage[cid] === 0 &&
      cSpanY >= 18 &&
      cSpanX >= 22 &&
      widestRy >= cSpanY * 0.62 &&
      topTaper >= 0.34 &&
      topTaper < 0.75 &&
      botBandMaxW >= maxRowW * 0.78 &&
      botBandMeanOcc >= maxRowW * 0.68
    ) {
      compIsGroundedDome[cid] = 1;
    }

    if (cSpanY < 14 || cSpanX < 10) continue;

    // Sample open-sky upper facet vs central lower body in Oklab (purely relative, zero hue rules)
    let uL = 0, uA = 0, uB = 0, uCnt = 0;
    let lL = 0, lA = 0, lB = 0, lRawLum = 0, lCnt = 0;
    for (const idx of compPixels[cid]) {
      if (thinOutline[idx]) continue;
      const px = idx % width;
      const py = (idx / width) | 0;
      const relY = (py - cMinY) / cSpanY;
      const sFrac = Math.abs(px - midX) / Math.max(1, cSpanX * 0.5);
      if (topRun[idx] >= 1 && topRun[idx] <= 6 && relY <= 0.44) {
        uL += pixL[idx];
        uA += pixA[idx];
        uB += pixB[idx];
        uCnt++;
      } else if (relY >= 0.60 && relY <= 0.92 && sFrac <= 0.55) {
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
      const contrast = Math.sqrt(
        0.28 * (meanUL - meanLL) ** 2 + (meanUA - meanLA) ** 2 + (meanUB - meanLB) ** 2,
      );
      if (contrast > 0.055) {
        hasDistinctLowerBody[cid] = 1;
        // Propagate upper-facet membership over `@xprite/lighter`'s Cluster RAG starting from
        // open-sky top clusters, stopping cleanly at wide horizontal outline eave seams!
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
              const nbSpanX = Math.max(1, clusterRag.clusterMaxX[nb] - clusterRag.clusterMinX[nb] + 1);
              const isBelowCur = clusterRag.clusterMinY[nb] > clusterRag.clusterMinY[cur];
              // Aggregate seam check (`clusterAboveSeamFrac[nb]`) prevents splitting a roof into
              // multiple color bands from weakening a continuous horizontal eave outline!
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
            0.24 * (pixL[idx] - meanUL) ** 2 + (pixA[idx] - meanUA) ** 2 + (pixB[idx] - meanUB) ** 2,
          );
          const dL = Math.sqrt(
            0.24 * (pixL[idx] - meanLL) ** 2 + (pixA[idx] - meanLA) ** 2 + (pixB[idx] - meanLB) ** 2,
          );
          let m = Math.max(0, Math.min(1, 0.5 + (dL - dU) / 0.045));
          const cId = labels[idx];
          if (cId >= 0 && cId < clusterRag.clusterCount && !thinOutline[idx]) {
            if (clusterInUpperRag[cId] === 1 && m >= 0.36) {
              m = Math.max(m, 0.62);
            } else if (clusterSeamedLowerRag[cId] === 1 && m < 0.72) {
              m = Math.min(m, 0.32);
            }
          }
          upperFacetMatch[idx] = m;
          if (!thinOutline[idx]) {
            const ry = ((idx / width) | 0) - cMinY;
            rowTotCnt[ry]++;
            if (m >= 0.52) rowMatchCnt[ry]++;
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

    // Color-agnostic narrow support stem detection (pedestals, tree trunks, mushroom stalks)
    for (const idx of compPixels[cid]) {
      const py = (idx / width) | 0;
      const ry = py - cMinY;
      if (ry < Math.max(8, Math.round(cSpanY * 0.48))) continue;
      const rw = localRowRunW[idx];
      if (rw <= 0) continue;
      let maxAboveW = rw;
      const px = idx % width;
      for (let dy = 3; dy <= 14; dy++) {
        const ay = py - dy;
        if (ay < cMinY) break;
        const ai = ay * width + px;
        if (foreground[ai] && compMap[ai] === cid && localRowRunW[ai] > maxAboveW) {
          maxAboveW = localRowRunW[ai];
        }
      }
      const sharpNarrowing = maxAboveW >= 14 && rw <= maxAboveW * 0.44;
      const belowWidest = py > compWidestRowY[cid] && rw <= maxRowW * 0.44;
      if (
        (sharpNarrowing || belowWidest) &&
        ((hasDistinctLowerBody[cid] && upperFacetMatch[idx] < 0.38) ||
          (sharpNarrowing && rw <= Math.max(8, maxAboveW * 0.30)))
      ) {
        isNarrowSupportStem[idx] = 1;
      }
    }
  }

  // Record each pixel's open-sky top row `colSkyY[i]` (-1 if cropped top-border run or no open sky directly above)
  const colSkyY = new Int16Array(count).fill(-1);
  for (let x = 0; x < width; x++) {
    let skyY = -1;
    for (let y = 0; y < height; y++) {
      const i = y * width + x;
      if (!foreground[i]) {
        skyY = -1;
      } else {
        // Persist `-2` cropped-border sentinel for the ENTIRE solid run touching y=0 (check `=== -1`, not `< 0`!)
        if (skyY === -1) {
          skyY = y === 0 && (topBorderFullBleed || croppedTopCol[x]) ? -2 : y;
        }
        colSkyY[i] = skyY >= 0 ? skyY : -1;
      }
    }
  }

  // March left & right monotonically along each open-sky local sloped wedge/gable/dome facet
  const surfEaveY = new Int16Array(count).fill(-1);
  const surfRise = new Float32Array(count);
  const surfSideFrac = new Float32Array(count);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (colSkyY[i] !== y) continue;
      const cid = compMap[i];
      const compW = cid >= 0 ? Math.max(12, compMaxX[cid] - compMinX[cid] + 1) : 32;
      const maxMarch = Math.max(24, Math.min(72, Math.round(compW * 0.65)));
      let peakY = y;
      let peakX = x;
      let eaveY = y;

      const marchSide = (stepX: -1 | 1): number => {
        let curY = y;
        let dirSign = 0;
        let span = 0;
        for (let step = 1; step <= maxMarch; step++) {
          const nx = x + stepX * step;
          if (nx < 0 || nx >= width) break;
          let foundY = -1;
          let bestAbs = 99;
          for (let dy = -3; dy <= 3; dy++) {
            const ny = curY + dy;
            if (ny < 0 || ny >= height) continue;
            const ni = ny * width + nx;
            if (colSkyY[ni] === ny && compMap[ni] === cid && Math.abs(dy) < bestAbs) {
              bestAbs = Math.abs(dy);
              foundY = ny;
            }
          }
          if (foundY < 0) break;
          const d = foundY - curY;
          if (dirSign > 0 && d < 0) break;
          if (d > 0) dirSign = 1;
          else if (d < 0 && dirSign === 0) dirSign = -1;
          curY = foundY;
          span++;
          if (curY < peakY) {
            peakY = curY;
            peakX = nx;
          }
          if (curY > eaveY) eaveY = curY;
        }
        return span;
      };

      const spanL = marchSide(-1);
      const spanR = marchSide(1);

      const rise = eaveY - peakY;
      const totalSpan = spanL + spanR;
      if (rise >= 4 && totalSpan >= 6) {
        surfEaveY[i] = eaveY;
        surfRise[i] = rise;
        const halfSpan = Math.max(2, totalSpan * 0.5);
        surfSideFrac[i] = Math.min(1.0, Math.abs(x - peakX) / halfSpan);
      }
    }
  }

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      const sy = colSkyY[i];
      if (sy >= 0) {
        const surfIdx = sy * width + x;
        contourEaveY[i] = surfEaveY[surfIdx];
        contourRise[i] = surfRise[surfIdx];
        contourSideFrac[i] = surfSideFrac[surfIdx];
        const rawD = y - sy;
        let dSum = 0;
        let wSum = 0;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = row + nx;
          if (foreground[ni] && compMap[ni] === cid && colSkyY[ni] >= 0) {
            const nd = y - colSkyY[ni];
            if (Math.abs(nd - rawD) <= 5) {
              const w = W_GAUSS5[dx + 2];
              dSum += w * nd;
              wSum += w;
            }
          }
        }
        smoothTopDist[i] = wSum > 0 ? dSum / wSum : rawD;
      }

      const compW = cid >= 0 ? Math.max(12, compMaxX[cid] - compMinX[cid] + 1) : 32;
      const domeRadius = Math.max(10, Math.min(34, Math.round(compW * 0.34)));
      const minShelfSpan = Math.max(4, Math.min(8, Math.round(compW * 0.12)));
      const yStart = y - compLedgeRows[i];
      let localApexY = yStart;
      let shelfSpan = 1;
      let abuttingDeepApex = yStart;

      let prevStart = yStart;
      for (let dx = -1; dx >= -domeRadius; dx--) {
        const nx = x + dx;
        if (nx < 0) break;
        const ni = row + nx;
        if (!foreground[ni] || compMap[ni] !== cid) break;
        const nyStart = y - compLedgeRows[ni];
        if (Math.abs(nyStart - prevStart) <= 4) {
          shelfSpan++;
          if (nyStart < localApexY) localApexY = nyStart;
          prevStart = nyStart;
        } else {
          if (nyStart < abuttingDeepApex) abuttingDeepApex = nyStart;
          break;
        }
      }
      prevStart = yStart;
      for (let dx = 1; dx <= domeRadius; dx++) {
        const nx = x + dx;
        if (nx >= width) break;
        const ni = row + nx;
        if (!foreground[ni] || compMap[ni] !== cid) break;
        const nyStart = y - compLedgeRows[ni];
        if (Math.abs(nyStart - prevStart) <= 4) {
          shelfSpan++;
          if (nyStart < localApexY) localApexY = nyStart;
          prevStart = nyStart;
        } else {
          if (nyStart < abuttingDeepApex) abuttingDeepApex = nyStart;
          break;
        }
      }
      if (shelfSpan < minShelfSpan && abuttingDeepApex < localApexY - 5) {
        localApexY = abuttingDeepApex;
      }
      dropFromApexMap[i] = Math.max(0, yStart - localApexY);
    }
  }

  // ---------------------------------------------------------------------------
  // 6. Geometric Primitive C: Slab / Flat & Crenellated Horizontal Top Decks
  // ---------------------------------------------------------------------------
  const hasLowerFacadeSeam = new Uint8Array(count);
  for (let r = 0; r < numRaw; r++) {
    const rW = rawMaxX[r] - rawMinX[r] + 1;
    const rH = rawMaxY[r] - rawMinY[r] + 1;
    if (rW < 10 || rH < 4 || rH > 80) continue;
    const fillRatio = rawArea[r] / Math.max(1, rW * rH);
    if (fillRatio < 0.65 || rawStdLum[r] > 0.15) continue;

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

      const skyDirectly = colTop === 0 || !foreground[(colTop - 1) * width + x];
      const skyThroughOut =
        colTop >= 2 &&
        thinOutline[(colTop - 1) * width + x] === 1 &&
        !foreground[(colTop - 2) * width + x];
      if ((skyDirectly || skyThroughOut) && !croppedTopCol[x]) {
        topSkyCols++;
      }

      if (colBot + 2 < height && thinOutline[(colBot + 1) * width + x] === 1) {
        let lowerSolid = 0;
        for (let ly = colBot + 2; ly <= Math.min(height - 1, colBot + 9); ly++) {
          const li = ly * width + x;
          if (foreground[li] && !thinOutline[li]) lowerSolid++;
        }
        if (lowerSolid >= 4) botSeamOverSolidCols++;
      }
    }

    const topFlatness = maxTopY - minTopY;
    let openSkyFlatDeck =
      topSkyCols >= rW * 0.70 &&
      botSeamOverSolidCols >= rW * 0.70 &&
      topFlatness <= Math.max(6, Math.round(rH * 0.45));

    // Verify genuine 3D deck contrast or thin slab proportion via Cluster RAG (O(1) rawOwnerCid & rawClusters,
    // strictly mirror-symmetric!) so a flat 2D card split by an arbitrary horizontal divider line is rejected.
    const ownerCid = rawOwnerCid[r];
    if (openSkyFlatDeck) {
      const ownerSpanY = ownerCid >= 0 ? Math.max(1, compMaxY[ownerCid] - compMinY[ownerCid] + 1) : rH;
      const rawMeanL = rawSumL[r] / Math.max(1, rawArea[r]);
      let belowLumSum = 0;
      let belowLumW = 0;
      for (const c of rawClusters[r]) {
        if (clusterRag.clusterBelowMeanLum[c] >= 0) {
          const cw = Math.max(1, clusterRag.clusterMaxX[c] - clusterRag.clusterMinX[c] + 1);
          belowLumSum += clusterRag.clusterBelowMeanLum[c] * cw;
          belowLumW += cw;
        }
      }
      const hasBrighterTopFace = belowLumW > 0 && rawMeanL >= belowLumSum / belowLumW + 0.035;
      const isThinArchitecturalSlab = rH <= Math.round(ownerSpanY * 0.30);
      if (!hasBrighterTopFace && !isThinArchitecturalSlab) {
        openSkyFlatDeck = false;
      }
    }

    let recessedUpperDeck = false;
    if (!openSkyFlatDeck && botSeamOverSolidCols >= rW * 0.55 && fillRatio >= 0.50 && rW >= 12 && rH >= 5) {
      if (ownerCid >= 0) {
        const cMinY = compMinY[ownerCid];
        const cSpanY = Math.max(1, compMaxY[ownerCid] - cMinY + 1);
        const cSpanX = Math.max(1, compMaxX[ownerCid] - compMinX[ownerCid] + 1);
        // Compare in the same luminance space (`rawMeanL` vs `compLowerRawLum`, not Oklab L!)
        const rawMeanL = rawSumL[r] / Math.max(1, rawArea[r]);
        const lowerRefL = compLowerRawLum[ownerCid] > 0 ? compLowerRawLum[ownerCid] : compMeanLum[ownerCid];
        if (
          rW >= cSpanX * 0.36 &&
          rawMinY[r] <= cMinY + cSpanY * 0.28 &&
          rawMaxY[r] <= cMinY + cSpanY * 0.48 &&
          rawMeanL >= lowerRefL + 0.065 &&
          rawMeanL >= compMeanLum[ownerCid] + 0.04
        ) {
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

  for (let cid = 0; cid < nextCid; cid++) {
    const cSpanX = compMaxX[cid] - compMinX[cid] + 1;
    const cSpanY = compMaxY[cid] - compMinY[cid] + 1;
    if (cSpanX < 20 || cSpanY < 26) continue;
    const topBandY = compMinY[cid] + Math.round(cSpanY * 0.22);
    let topMinX = width, topMaxX = -1;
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

    let shaftSum = 0, shaftCnt = 0;
    let upperBrightCnt = 0, upperTotalCnt = 0;
    const midX = (compMinX[cid] + compMaxX[cid]) * 0.5;
    for (const idx of compPixels[cid]) {
      if (thinOutline[idx]) continue;
      const py = (idx / width) | 0;
      const px = idx % width;
      const relY = (py - compMinY[cid]) / cSpanY;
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
      const relY = (py - compMinY[cid]) / cSpanY;
      if (relY <= 0.40 && smoothLum[idx] >= lowerShaftL + 0.085) {
        upperBrightCnt++;
      }
    }
    if (upperBrightCnt < Math.max(18, upperTotalCnt * 0.16)) continue;

    const deckCutoffY = compMinY[cid] + Math.round(cSpanY * 0.42);
    const seamMinY = compMinY[cid] + Math.round(cSpanY * 0.16);
    let outlinedSeamCols = 0;
    for (let x = compMinX[cid]; x <= compMaxX[cid]; x++) {
      let sawBrightAbove = false;
      for (let y = compMinY[cid]; y <= deckCutoffY; y++) {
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
    if (outlinedSeamCols < Math.max(10, topSpanW * 0.42)) continue;

    for (let x = compMinX[cid]; x <= compMaxX[cid]; x++) {
      let inDeck = true;
      for (let y = compMinY[cid]; y <= deckCutoffY && inDeck; y++) {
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
          if (!belowBright && y > compMinY[cid] + Math.round(cSpanY * 0.18)) {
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
        } else if (y > compMinY[cid] + Math.round(cSpanY * 0.24) && smoothLum[i] < lowerShaftL + 0.02) {
          inDeck = false;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 7. Geometric Primitive D: Broad Tiered / Stepped Internal Shelf Cushions
  //    & Scale/Exposure-Adaptive Outlined Architectural Top-Cap Rims
  // ---------------------------------------------------------------------------
  const bandMeanLum = new Float32Array(count);
  const bandStdLum = new Float32Array(count).fill(0.04);

  for (let cid = 0; cid < nextCid; cid++) {
    const cMinY = compMinY[cid];
    const cSpanY = Math.max(1, compMaxY[cid] - cMinY + 1);
    const rSum = new Float64Array(cSpanY);
    const rSum2 = new Float64Array(cSpanY);
    const rCnt = new Int32Array(cSpanY);
    for (const idx of compPixels[cid]) {
      if (thinOutline[idx]) continue;
      const ry = ((idx / width) | 0) - cMinY;
      const sl = smoothLum[idx];
      rSum[ry] += sl;
      rSum2[ry] += sl * sl;
      rCnt[ry]++;
    }
    const winMean = new Float32Array(cSpanY);
    const winStd = new Float32Array(cSpanY);
    const halfWin = Math.max(6, Math.min(12, Math.round(cSpanY * 0.16)));
    for (let ry = 0; ry < cSpanY; ry++) {
      let s = 0, s2 = 0, c = 0;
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
        winMean[ry] = compMeanLum[cid];
        winStd[ry] = compStdLum[cid];
      }
    }
    for (const idx of compPixels[cid]) {
      const ry = ((idx / width) | 0) - cMinY;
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
      if (thinOutline[i]) {
        const isInternalCrease =
          compIsMultiTierVolume[cid] === 1 &&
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
      const stepsOutward = wNow > wUp3 + 2 && wNow - wUp3 > Math.max(2, prevSlope + 1);
      const hasOutAbove =
        thinOutline[i - width] === 1 &&
        ((x > 0 && thinOutline[i - width - 1] === 1) ||
          (x < width - 1 && thinOutline[i - width + 1] === 1));

      // Scale-adaptive & exposure-relative architectural top-cap rim (cornice, arch cap, flared palisade rail)
      const isMultiTier = compIsMultiTierVolume[cid] === 1;
      const cSpanY = Math.max(1, compMaxY[cid] - compMinY[cid] + 1);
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
      if (!isMultiTier && y >= flareProbeB && botRun[i] >= 5) {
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
        !isMultiTier &&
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
        compIsMultiTierVolume[cid] === 0 &&
        hasDistinctLowerBody[cid] === 1 &&
        upperFacetMatch[i] < 0.38 &&
        !stepsOutward &&
        !hasOutAbove;

      const isFramedHorizontalLedge =
        hasOutAbove &&
        stepsOutward &&
        smoothNy[i] >= 0.08 &&
        sl >= bMean + 0.05 * bStd;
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
      const wDown5 =
        foreground[below5Idx] && compMap[below5Idx] === cid ? localRowRunW[below5Idx] : wNow;
      const hasOutwardBulgeBelow = wDown5 - wNow > Math.max(3, prevSlope + 2);
      const hasProtrudingVolume =
        stepsOutward || silNormalY[i] >= 0.14 || hasOutwardBulgeBelow;
      const isProtrudingSubStructureRim =
        !isMultiTier &&
        !hasOutAbove &&
        (y === 0 || !thinOutline[i - width]) &&
        hasProtrudingVolume &&
        botRun[i] >= 4 &&
        smoothNy[i] >= -0.28 &&
        luminance[i] >= 0.28 * lumScale &&
        ((minRawLumAbove < 0.24 * lumScale && luminance[i] - minRawLumAbove >= 0.08 * lumScale) ||
          (collisionLedge[i] === 1 && minRawLumAbove < 0.26 * lumScale && luminance[i] - minRawLumAbove >= 0.05 * lumScale));

      const tierLumThreshold = isMultiTier ? bMean - 0.03 * bStd : bMean + 0.04 * bStd;
      const tierNyOk = isMultiTier
        ? botRun[i] >= 4 && (smoothNy[i] >= -0.42 || silNormalY[i] >= 0.10)
        : smoothNy[i] >= -0.05;

      const isCreaseHere = isMultiTier
        ? sl < bMean - 0.11 * bStd || (curvature[i] < -0.07 && sl < bMean)
        : sl < bMean - 0.12 * bStd || smoothNy[i] < -0.05 || (curvature[i] < -0.06 && sl < bMean);

      if (isProtrudingSubStructureRim) {
        rawTierSeed[i] = 1;
        rawTierStepsOut[i] = 1;
        sawCrease = false;
      } else if (isCreaseHere) {
        sawCrease = true;
      } else if (
        isFramedHorizontalLedge ||
        (collisionLedge[i] === 1 && normalY[i] >= 0.14 && stepsOutward) ||
        (isMultiTier &&
          botRun[i] >= 4 &&
          topRun[i] >= 1 &&
          topRun[i] <= 3 &&
          silNormalY[i] >= 0.18 &&
          sl >= bMean - 0.08 * bStd) ||
        ((!hasOutAbove || isMultiTier) &&
          !onDistinctLowerWall &&
          sawCrease &&
          sl >= tierLumThreshold &&
          tierNyOk &&
          (compIsTieredOrTapered[cid] === 1 || (smoothNy[i] >= 0.10 && normalY[i] >= 0.10)))
      ) {
        rawTierSeed[i] = 1;
        if (stepsOutward) rawTierStepsOut[i] = 1;
        if (hasOutAbove) rawTierHasOutSeam[i] = 1;
        sawCrease = false;
      }
    }
  }

  // Filter tier seeds by horizontal ridge breadth & reject small enclosed bright insets (windows!)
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
      // O(1) Region-Adjacency-Graph check: reject enclosed bright wall windows/plaques of any width!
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

      const isTieredVol = compIsTieredOrTapered[cid] === 1;
      const isBroadOrStepped =
        stepsOut >= 2 ||
        outSeam >= 5 ||
        (isTieredVol && runW >= 3 && (runW >= rowSpanW * 0.18 || runW >= 5)) ||
        (runW >= 4 && (runW >= rowSpanW * 0.28 || runW >= 9));

      if (isBroadOrStepped && !isEnclosedBrightInset) {
        for (let rx = start; rx < x; rx++) {
          const pi = row + rx;
          if (!foreground[pi] || thinOutline[pi] || isNarrowSupportStem[pi]) continue;
          // Per-pixel RAG check: reject flat vertical masonry courses (e.g. Row 2 wall bricks
          // below an eave shadow) that neither face sky nor sit on an upward silhouette step
          // and stay darker than the component's own mean luminance (or continue flat below).
          if (compIsMultiTierVolume[cid] === 0 && silNormalY[pi] < 0.14) {
            const pc = labels[pi];
            if (pc >= 0 && pc < clusterRag.clusterCount) {
              if (!rawTierStepsOut[pi] && clusterRag.clusterEnclosedInset[pc] === 1) continue;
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

  // Validate 8-connected curved/diagonal architectural top-cap rims (`rawCapRimSeed`)
  // + O(K) Cluster-RAG framed horizontal architectural cornices / door lintels / palisade collars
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
    if (cid < 0 || compIsMultiTierVolume[cid] === 1) continue;
    const cSpanY = Math.max(1, compMaxY[cid] - compMinY[cid] + 1);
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
      const cSpanY = Math.max(1, compMaxY[cid] - compMinY[cid] + 1);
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

  // Propagate `tierRunMap` smoothly down each valid tiered shelf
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
        const isMultiTier = compIsMultiTierVolume[cid] === 1;
        const isConical = compIsConicalFoliage[cid] === 1;
        const nyContOk = isMultiTier
          ? botRun[i] >= 1 && smoothNy[i] >= -0.48
          : smoothNy[i] >= -0.06 || (tRun < 3.5 && smoothNy[i] >= -0.28 && botRun[i] >= 4);
        const contLumOk = isConical
          ? (tRun < 2 &&
              (smoothLum[i] >= bMean - 0.06 * bStd || luminance[i] >= 0.30) &&
              paintedLightSignal[i] >= -0.015) ||
            (tRun < 4 &&
              smoothLum[i] >= bMean + 0.04 * bStd &&
              paintedLightSignal[i] >= -0.002 &&
              Math.abs(luminance[i] - luminance[i - width]) < 0.025)
          : isMultiTier
            ? tRun < 2 && smoothLum[i] >= bMean + 0.02 * bStd && paintedLightSignal[i] >= -0.015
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

  return {
    pixL,
    pixA,
    pixB,
    compMap,
    compMinX,
    compMaxX,
    compMinY,
    compMaxY,
    compPixels,
    compHasInterior,
    compCelRank,
    rowCelRank,
    topRun,
    botRun,
    smoothSpanY,
    compLedgeRows,
    localRowRunW,
    topBorderFullBleed,
    croppedTopCol,
    smoothNx,
    smoothNy,
    localRelief,
    silNormalX,
    silNormalY,
    flankCatchiness,
    smoothLum,
    compMeanLum,
    compStdLum,
    contourEaveY,
    contourRise,
    contourSideFrac,
    smoothTopDist,
    dropFromApexMap,
    hasDistinctLowerBody,
    upperFacetMatch,
    compUpperFacetH,
    compIsGroundedDome,
    isNarrowSupportStem,
    compIsMultiTierVolume,
    compIsConicalFoliage,
    bandMeanLum,
    bandStdLum,
    tierRunMap,
    validCapRimMask,
    hasLowerFacadeSeam,
  };
}
