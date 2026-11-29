import type { LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropCanopySurfaceIntrinsic } from "../surface/index.js";

export interface PropFacetClassification {
  /** Continuous [0, 1] organic multi-lobe / tiered crown relief field. */
  foliage: number;
  /** Continuous [0, 1] conical apex taper within a foliated crown. */
  apexTaper: number;
  /** Continuous [0, 1] unbroken curved 3D volume continuity. */
  curvedVol: number;
  isPrismTop: boolean;
  distinctLower: boolean;
  topNy: number;
  crossedIntoLowerFacade: boolean;
  inContinuousUpperFacet: boolean;
  curvedDomeCutoff: boolean;
  isFoliageCrease: boolean;
  isDarkRecessedOpening: boolean;
  inSlopedWedge: boolean;
}

export function createFacetClassification(): PropFacetClassification {
  return {
    foliage: 0,
    apexTaper: 0,
    curvedVol: 0,
    isPrismTop: false,
    distinctLower: false,
    topNy: 0,
    crossedIntoLowerFacade: false,
    inContinuousUpperFacet: false,
    curvedDomeCutoff: false,
    isFoliageCrease: false,
    isDarkRecessedOpening: false,
    inSlopedWedge: false,
  };
}

/**
 * Shared continuous facet evaluator for `stepCost` and `pTop` so geodesic traversal and
 * pillow depth always agree on roofs, curved volumes, decks, lower walls, and dark openings.
 */
export function classifyPropFacet(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  i: number,
  y: number,
  cid: number,
  allowFlatRimInWedge: boolean,
  out: PropFacetClassification,
): void {
  const {
    smoothNx,
    smoothNy,
    silNormalY,
    flankCatchiness,
    contourRise,
    contourEaveY,
    smoothTopDist,
    hasLowerFacadeSeam,
    hasDistinctLowerBody,
    upperFacetMatch,
    compUpperFacetH,
    compMinY,
    compFoliageField,
    compApexTaper,
    compCurvedVolume,
    topRun,
    smoothLum,
    bandMeanLum,
    bandStdLum,
    compMeanLum,
    compStdLum,
  } = intrinsic;

  const foliage = cid >= 0 ? compFoliageField[cid] : 0;
  const apexTaper = cid >= 0 ? compApexTaper[cid] : 0;
  const curvedVol = cid >= 0 ? compCurvedVolume[cid] : 0;
  const isPrismTop = hasLowerFacadeSeam[i] === 1;
  const distinctLower = cid >= 0 && hasDistinctLowerBody[cid] === 1;
  const matMatch = upperFacetMatch[i];

  let effNy = smoothNy[i];
  if (Math.hypot(smoothNx[i], effNy) < 0.04) {
    const geomNy = layer.geomNormalY[i];
    if (
      contourRise[i] >= 4 &&
      y <= contourEaveY[i] &&
      flankCatchiness[i] >= 0.08 &&
      silNormalY[i] >= 0.42 &&
      geomNy >= 0.04
    ) {
      const poleWeight = Math.max(0, Math.min(1, (silNormalY[i] - 0.35) / 0.55));
      effNy = Math.min(0.55, Math.max(geomNy * 0.95, silNormalY[i] * 0.42)) * poleWeight;
    }
  }
  const silSkyNy = silNormalY[i] > 0 ? silNormalY[i] * 0.78 : -1.0;
  const topNy = Math.max(effNy, silSkyNy);

  const upperFacetBottomY =
    cid >= 0 && compUpperFacetH[cid] >= 4 ? compMinY[cid] + compUpperFacetH[cid] : -1;
  const hasOwnSkyFacingArc = topRun[i] >= 1 && topRun[i] <= 6 && silNormalY[i] >= 0.14;
  const crossedIntoLowerFacade =
    !isPrismTop &&
    !hasOwnSkyFacingArc &&
    distinctLower &&
    matMatch < 0.38 &&
    smoothTopDist[i] > 3.5;
  const inContinuousUpperFacet =
    !isPrismTop &&
    distinctLower &&
    upperFacetBottomY >= 0 &&
    y <= upperFacetBottomY + Math.round(contourRise[i] * 0.90) &&
    matMatch >= 0.44 &&
    !crossedIntoLowerFacade;

  // Smoothly suppress dome cutoff as continuous curved-volume continuity or foliage increases
  const curvedDomeCutoff =
    !distinctLower &&
    curvedVol < 0.35 &&
    foliage < 0.4 &&
    contourRise[i] >= 8 &&
    smoothTopDist[i] > 5.0 &&
    topNy < 0.15 &&
    silNormalY[i] < 0.28;

  const isFoliageCrease =
    foliage >= 0.4 &&
    smoothTopDist[i] > 3.5 &&
    (smoothLum[i] < bandMeanLum[i] - 0.04 * bandStdLum[i] ||
      layer.paintedLightSignal[i] < -0.022);

  const darkOpeningCeiling =
    cid >= 0
      ? Math.min(0.24, Math.max(0.11, compMeanLum[cid] - 1.05 * compStdLum[cid]))
      : 0.24;
  const isDarkRecessedOpening = curvedVol >= 0.35 && layer.luminance[i] < darkOpeningCeiling;

  const minCurvedWedgeNy = -0.08 - 0.46 * curvedVol;
  const inSlopedWedge =
    !crossedIntoLowerFacade &&
    !curvedDomeCutoff &&
    !isDarkRecessedOpening &&
    !isFoliageCrease &&
    (inContinuousUpperFacet ||
      (curvedVol >= 0.35 && contourRise[i] >= 4 && (topNy >= minCurvedWedgeNy || silNormalY[i] >= 0.0)) ||
      (contourRise[i] >= 4 &&
        (y <= contourEaveY[i] + 2 ||
          (distinctLower &&
            matMatch >= 0.62 &&
            y <= contourEaveY[i] + Math.round(contourRise[i] * 0.60))) &&
        (topNy >= (distinctLower ? 0.04 : 0.12) ||
          (distinctLower && matMatch >= 0.62 && topNy >= -0.04) ||
          (allowFlatRimInWedge && smoothTopDist[i] <= 5.0 && topNy >= -0.02))));

  out.foliage = foliage;
  out.apexTaper = apexTaper;
  out.curvedVol = curvedVol;
  out.isPrismTop = isPrismTop;
  out.distinctLower = distinctLower;
  out.topNy = topNy;
  out.crossedIntoLowerFacade = crossedIntoLowerFacade;
  out.inContinuousUpperFacet = inContinuousUpperFacet;
  out.curvedDomeCutoff = curvedDomeCutoff;
  out.isFoliageCrease = isFoliageCrease;
  out.isDarkRecessedOpening = isDarkRecessedOpening;
  out.inSlopedWedge = inSlopedWedge;
}
