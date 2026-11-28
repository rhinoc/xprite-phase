import { smoothValueNoise2D } from "../base/hash.js";
import { symRound } from "../base/oklab-math.js";
import {
  PropPhaseMode,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../base/types.js";
import { resolveIncidentSnowSlope } from "../coupling/cross-layer.js";
import { evaluateGeometricAffinity } from "./affinity.js";
import type { PropCanopySurfaceIntrinsic } from "./prop-surface.js";

export function macroWave(x: number, y: number, salt: number): number {
  const n1 = smoothValueNoise2D(x / 18, y / 16, 173 + salt);
  const n2 = smoothValueNoise2D(x / 9.5, y / 9.0, 211 + salt);
  return (0.72 * n1 + 0.28 * n2) * 2.0 - 1.0;
}

export interface IncidentVisibilityField {
  /** 1 where a same-component overhang blocks incoming precipitation along the parallel fall ray. */
  readonly selfOcc: Uint8Array;
  /** Component ID casting a shadow onto an air pixel (-1 if unobstructed air). */
  readonly airShadowComp: Int32Array;
  /** Continuous [0, 1] incoming visibility combining cross-layer `incidentOcclusion` and `selfOcc`. */
  readonly visibility: Float32Array;
  /** Ray steps inside solid foreground to open air along the incoming ray (0 at open-sky boundary). */
  readonly depthToAir: Uint8Array;
  /** 1 where the incoming ray exited the cropped top viewport border rather than open air. */
  readonly hitCameraTop: Uint8Array;
  /** Number of internal structural barriers (interior outlines, underside normals, Oklab jumps) crossed to air. */
  readonly barriers: Uint8Array;
}

export function writeDirectArrival(
  i: number,
  tau: number,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
): void {
  const clamped = Math.max(0.04, Math.min(0.97, tau));
  continuousRank[i] = Math.max(1, Math.min(254, Math.round(clamped * 254)));
  stageMap[i] = clamped <= 0.25 ? 1 : clamped <= 0.50 ? 2 : clamped <= 0.75 ? 3 : 4;
}

/**
 * Unified O(W * H) Bresenham parallel-ray incident transport shared across ALL 2.5D prop/canopy modes
 * (`TopBlanket`, `AeolianDrift`, `FresnelWetSheen`, `FoliarSenescence`, `EpiphyticMoss`):
 * computes same-component self-occlusion, under-eave air-pocket shadows, depth-to-air, cropped-top
 * detection, and structural barrier counts in a single reflection-symmetric (`symRound`) sweep —
 * eliminating per-pixel O(W * H * maxRay) raymarching!
 */
export function computeIncidentVisibilityField(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  incidentOcclusion: Float32Array,
  slopeX: number,
  includeDepthAndBarriers = true,
): IncidentVisibilityField {
  const { width, height, foreground, thinOutline, normalY } = layer;
  const { compMap, pixL, pixA, pixB, topRun, topBorderFullBleed, croppedTopCol } = intrinsic;
  const count = width * height;

  const selfOcc = new Uint8Array(count);
  const airShadowComp = new Int32Array(count).fill(-1);
  const visibility = new Float32Array(count);
  const depthToAir = new Uint8Array(count);
  const hitCameraTop = new Uint8Array(count);
  const barriers = new Uint8Array(count);

  let prevComp = new Int32Array(width).fill(-1);
  let prevAir = new Uint8Array(width);
  let prevBlocked = new Uint8Array(width);
  let prevDepth = new Uint8Array(width);
  let prevHitTop = new Uint8Array(width);
  let prevBarriers = new Uint8Array(width);
  let prevNonOutIdx = new Int32Array(width).fill(-1);

  let curComp = new Int32Array(width).fill(-1);
  let curAir = new Uint8Array(width);
  let curBlocked = new Uint8Array(width);
  let curDepth = new Uint8Array(width);
  let curHitTop = new Uint8Array(width);
  let curBarriers = new Uint8Array(width);
  let curNonOutIdx = new Int32Array(width).fill(-1);

  for (let y = 0; y < height; y++) {
    const shift = y === 0 ? 0 : symRound(slopeX * y) - symRound(slopeX * (y - 1));
    const row = y * width;
    const prevRow = (y - 1) * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const upX = x + shift;
      const hasPrev = y > 0 && upX >= 0 && upX < width;
      const pComp = hasPrev ? prevComp[upX] : -1;
      const pAir = hasPrev ? prevAir[upX] : 0;
      const pBlocked = hasPrev ? prevBlocked[upX] : 0;

      if (!foreground[i]) {
        curComp[x] = pComp;
        curAir[x] = pComp >= 0 ? 1 : 0;
        curBlocked[x] = 0;
        if (pComp >= 0) airShadowComp[i] = pComp;
        if (includeDepthAndBarriers) {
          curDepth[x] = 0;
          curHitTop[x] = 0;
          curBarriers[x] = 0;
          curNonOutIdx[x] = -1;
        }
        continue;
      }

      const cid = compMap[i];
      // Once a ray exits `cid` into air under an overhang and re-enters `cid`, keep the shadow
      // active across the shallow receiving surface rim (up to 4 ray steps deep, preventing Mode B/C
      // row-2 leaks under overhangs without tunneling 25+ px through solid towers into lower front arches!).
      const nextBlocked =
        pComp === cid && pAir === 1
          ? 4
          : pComp === cid && pBlocked > 1
            ? pBlocked - 1
            : 0;
      const isSelfBlocked = nextBlocked > 0 ? 1 : 0;
      if (isSelfBlocked) selfOcc[i] = 1;
      curComp[x] = cid;
      curAir[x] = 0;
      curBlocked[x] = nextBlocked;

      const crossOcc = incidentOcclusion[i];
      visibility[i] = isSelfBlocked ? 0 : Math.max(0, 1.0 - crossOcc);

      if (!includeDepthAndBarriers) continue;

      const prevIdx = hasPrev ? prevRow + upX : -1;
      if (!hasPrev) {
        // Only true top-edge exits (`y === 0`) can be cropped by the viewport top border — never lateral exits!
        const isCropped =
          y === 0 && (topBorderFullBleed || croppedTopCol[x] === 1) ? 1 : 0;
        curDepth[x] = 0;
        curHitTop[x] = isCropped;
        curBarriers[x] = 0;
        curNonOutIdx[x] = thinOutline[i] ? -1 : i;
      } else if (!foreground[prevIdx]) {
        curDepth[x] = 0;
        curHitTop[x] = 0;
        curBarriers[x] = 0;
        curNonOutIdx[x] = thinOutline[i] ? -1 : i;
      } else {
        curDepth[x] = Math.min(255, prevDepth[upX] + 1);
        curHitTop[x] = prevHitTop[upX];
        let b = prevBarriers[upX];
        const pNonOut = prevNonOutIdx[upX];
        // An outline pixel is an INTERNAL structural seam iff the ray already passed through
        // an interior non-outline surface (`pNonOut >= 0`); exterior outlines around silhouettes stay 0 barriers!
        if (thinOutline[prevIdx] && pNonOut >= 0) {
          b = Math.min(255, b + 1);
        } else if (!thinOutline[prevIdx] && normalY[prevIdx] < -0.20) {
          b = Math.min(255, b + 1);
        }
        // Check Oklab jump against the last non-outline pixel even when crossing a 1px ink seam!
        if (!thinOutline[i] && pNonOut >= 0) {
          const dL = pixL[i] - pixL[pNonOut];
          const dA = pixA[i] - pixA[pNonOut];
          const dB = pixB[i] - pixB[pNonOut];
          if (Math.sqrt(0.18 * dL * dL + dA * dA + dB * dB) > 0.095) {
            b = Math.min(255, b + 1);
          }
        }
        curBarriers[x] = b;
        curNonOutIdx[x] = thinOutline[i] ? pNonOut : i;
      }

      depthToAir[i] = curDepth[x];
      hitCameraTop[i] = curHitTop[x];
      barriers[i] = curBarriers[x];
    }

    let tmpI = prevComp; prevComp = curComp; curComp = tmpI;
    let tmpU = prevAir; prevAir = curAir; curAir = tmpU;
    tmpU = prevBlocked; prevBlocked = curBlocked; curBlocked = tmpU;
    if (includeDepthAndBarriers) {
      tmpU = prevDepth; prevDepth = curDepth; curDepth = tmpU;
      tmpU = prevHitTop; prevHitTop = curHitTop; curHitTop = tmpU;
      tmpU = prevBarriers; prevBarriers = curBarriers; curBarriers = tmpU;
      tmpI = prevNonOutIdx; prevNonOutIdx = curNonOutIdx; curNonOutIdx = tmpI;
    }
  }

  return { selfOcc, airShadowComp, visibility, depthToAir, hitCameraTop, barriers };
}

interface PropFacetClassification {
  isMultiTier: boolean;
  isConicalFoliage: boolean;
  isGroundedDome: boolean;
  isPrismTop: boolean;
  distinctLower: boolean;
  topNy: number;
  crossedIntoLowerFacade: boolean;
  inContinuousUpperFacet: boolean;
  curvedDomeCutoff: boolean;
  isMultiTierBoughCrease: boolean;
  isDarkRecessedOpening: boolean;
  inSlopedWedge: boolean;
}

/**
 * Shared facet classifier for `stepCost` and `pTop` so geodesic traversal and
 * pillow depth always agree on roofs, domes, prisms, lower walls, and dark openings.
 */
function classifyPropFacet(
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
    compIsMultiTierVolume,
    compIsConicalFoliage,
    compIsGroundedDome,
    topRun,
    smoothLum,
    bandMeanLum,
    bandStdLum,
    compMeanLum,
    compStdLum,
  } = intrinsic;

  const isMultiTier = cid >= 0 && compIsMultiTierVolume[cid] === 1;
  const isConicalFoliage = cid >= 0 && compIsConicalFoliage[cid] === 1;
  const isGroundedDome = cid >= 0 && compIsGroundedDome[cid] === 1;
  const isPrismTop = hasLowerFacadeSeam[i] === 1;
  const distinctLower = cid >= 0 && hasDistinctLowerBody[cid] === 1;
  const matMatch = upperFacetMatch[i];

  let effNy = smoothNy[i];
  // When stylized cluster-quantized normal collapses to (0,0,1), consume upstream pre-quantization `geomNormalY` directly!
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
  const silSkyNy = silNormalY[i] >= 0.14 ? silNormalY[i] * 0.78 : -1.0;
  const topNy =
    isMultiTier || isGroundedDome
      ? Math.max(effNy, silNormalY[i] * 0.78)
      : Math.max(effNy, silSkyNy);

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

  const curvedDomeCutoff =
    !distinctLower &&
    !isGroundedDome &&
    !isMultiTier &&
    contourRise[i] >= 8 &&
    smoothTopDist[i] > 5.0 &&
    topNy < 0.15 &&
    silNormalY[i] < 0.28;

  const isMultiTierBoughCrease =
    isMultiTier &&
    smoothTopDist[i] > 3.5 &&
    (smoothLum[i] < bandMeanLum[i] - 0.04 * bandStdLum[i] ||
      layer.paintedLightSignal[i] < -0.022);

  // Component-relative dark recess opening threshold on grounded domes (e.g. cave entrance / shadowed arch)
  const darkOpeningCeiling =
    cid >= 0
      ? Math.min(0.24, Math.max(0.11, compMeanLum[cid] - 1.05 * compStdLum[cid]))
      : 0.24;
  const isDarkRecessedOpening = isGroundedDome && layer.luminance[i] < darkOpeningCeiling;

  const inSlopedWedge =
    !crossedIntoLowerFacade &&
    !curvedDomeCutoff &&
    !isDarkRecessedOpening &&
    !isMultiTierBoughCrease &&
    (inContinuousUpperFacet ||
      (isGroundedDome && contourRise[i] >= 4 && (topNy >= -0.54 || silNormalY[i] >= 0.0)) ||
      (contourRise[i] >= 4 &&
        (y <= contourEaveY[i] + 2 ||
          (distinctLower &&
            matMatch >= 0.62 &&
            y <= contourEaveY[i] + Math.round(contourRise[i] * 0.60))) &&
        (topNy >= (distinctLower ? 0.04 : 0.12) ||
          (distinctLower && matMatch >= 0.62 && topNy >= -0.04) ||
          (allowFlatRimInWedge && smoothTopDist[i] <= 5.0 && topNy >= -0.02))));

  out.isMultiTier = isMultiTier;
  out.isConicalFoliage = isConicalFoliage;
  out.isGroundedDome = isGroundedDome;
  out.isPrismTop = isPrismTop;
  out.distinctLower = distinctLower;
  out.topNy = topNy;
  out.crossedIntoLowerFacade = crossedIntoLowerFacade;
  out.inContinuousUpperFacet = inContinuousUpperFacet;
  out.curvedDomeCutoff = curvedDomeCutoff;
  out.isMultiTierBoughCrease = isMultiTierBoughCrease;
  out.isDarkRecessedOpening = isDarkRecessedOpening;
  out.inSlopedWedge = inSlopedWedge;
}

/**
 * Mode E: Unified Diffuse + Directional Gravity Settling & 2.5D Geometric Primitives
 * (`TopBlanket` for WinterSnow/VolcanicAsh, `AeolianDrift` for DesertSandstorm).
 */
export function bakeTopBlanketOrAeolianDeposition(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  coupling: CrossLayerCoupling,
  incidentOcclusion: Float32Array,
  preset: PhasePresetConfig,
  windAngleDeg: number,
  effWindStrength: number,
  effScatter: number,
  wx: number,
  wy: number,
  useMorphology: boolean,
  hasTrueGroundSupport: (x: number, y: number, i: number, cid: number) => boolean,
  isBasalDrift: Uint8Array,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  salt: number,
): void {
  const { width, height, foreground, luminance, thinOutline } = layer;
  const {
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
    localRowRunW,
    topBorderFullBleed,
    croppedTopCol,
    smoothNx,
    smoothNy,
    localRelief,
    silNormalX,
    silNormalY,
    flankCatchiness,
    compStdLum,
    contourRise,
    contourSideFrac,
    smoothTopDist,
    dropFromApexMap,
    upperFacetMatch,
    compUpperFacetH,
    isNarrowSupportStem,
    compIsMultiTierVolume,
    compIsConicalFoliage,
    bandMeanLum,
    bandStdLum,
    tierRunMap,
    validCapRimMask,
    hasLowerFacadeSeam,
  } = intrinsic;
  const phaseMask = layer.phaseMask;
  const count = width * height;
  const surface = preset.surface ?? {};
  const roofSlopeDepth = surface.roofSlopeDepth ?? 0.58;
  const gableArchSlope = surface.gableArchSlope ?? 0.36;
  const tierSensitivity = surface.tierSensitivity ?? 0.72;
  const celBandContrast = surface.celBandContrast ?? 0.55;
  const sideCling = surface.sideCling ?? 0.32;
  const propMode = preset.operators?.propMode ?? PropPhaseMode.TopBlanket;

  const affinity = evaluateGeometricAffinity(layer, coupling, preset, windAngleDeg);
  const isWindMode = propMode === PropPhaseMode.AeolianDrift;

  const rawSlopeX = isWindMode
    ? ((0.72 + 0.55 * effWindStrength) * wx) / Math.max(0.28, 0.55 + 0.35 * wy)
    : resolveIncidentSnowSlope(windAngleDeg, effWindStrength);
  const inLen = Math.hypot(rawSlopeX, 1.0) || 1;
  const dirInX = rawSlopeX / inLen;
  const dirInY = 1.0 / inLen;
  const horizWind = Math.min(1.0, Math.abs(rawSlopeX) / 1.05);
  const windSideSign = rawSlopeX < -1e-4 ? -1 : rawSlopeX > 1e-4 ? 1 : 0;
  const dirFocus = horizWind * (1.0 - 0.52 * effScatter);

  // 1. Exact O(W * H) diffuse-damped self-occlusion + under-eave air-pocket shadows
  const selfOccSlopeX = rawSlopeX * (1.0 - 0.55 * effScatter);
  const { selfOcc: sameCompSelfOcc, airShadowComp } = computeIncidentVisibilityField(
    layer,
    intrinsic,
    incidentOcclusion,
    selfOccSlopeX,
    false,
  );

  const canAcceptPixel = (i: number): boolean => {
    if (!foreground[i]) return false;
    if (phaseMask && !phaseMask[i]) return false;
    const cid = compMap[i];
    if (thinOutline[i] && (cid < 0 || compHasInterior[cid])) return false;
    const selfBlocked = sameCompSelfOcc[i] === 1 && (cid < 0 || compIsConicalFoliage[cid] === 0);
    if (selfBlocked || incidentOcclusion[i] >= 0.5) return false;
    return true;
  };

  // 2. Smooth 2D Cost-Weighted Geodesic Sky-Distance (`skyDist`)
  const skyDist = new Float32Array(count).fill(999);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!canAcceptPixel(i)) continue;
      const cid = compMap[i];
      const isCropped =
        (topBorderFullBleed && y < 6) || (croppedTopCol[x] === 1 && y < 6 && topRun[i] === y + 1);
      if (isCropped) continue;
      const skyFacingNy = Math.max(smoothNy[i], silNormalY[i] * 0.72);
      if (skyFacingNy < -0.06 && hasLowerFacadeSeam[i] === 0) continue;

      const aboveIsAir =
        y === 0 ||
        (!foreground[i - width] && airShadowComp[i - width] !== cid) ||
        (y >= 2 &&
          thinOutline[i - width] === 1 &&
          !foreground[i - width * 2] &&
          airShadowComp[i - width * 2] !== cid);
      const recessedDeckSeed =
        hasLowerFacadeSeam[i] === 1 &&
        y > 0 &&
        (thinOutline[i - width] === 1 || hasLowerFacadeSeam[i - width] === 0);
      const diagUpX = x + windSideSign;
      const diagUpAir =
        windSideSign !== 0 &&
        y > 0 &&
        diagUpX >= 0 &&
        diagUpX < width &&
        !foreground[(y - 1) * width + diagUpX] &&
        airShadowComp[(y - 1) * width + diagUpX] !== cid &&
        smoothNy[i] >= 0.04;

      if (aboveIsAir || recessedDeckSeed || diagUpAir) {
        skyDist[i] = 0;
      }
    }
  }

  const facet: PropFacetClassification = {
    isMultiTier: false,
    isConicalFoliage: false,
    isGroundedDome: false,
    isPrismTop: false,
    distinctLower: false,
    topNy: 0,
    crossedIntoLowerFacade: false,
    inContinuousUpperFacet: false,
    curvedDomeCutoff: false,
    isMultiTierBoughCrease: false,
    isDarkRecessedOpening: false,
    inSlopedWedge: false,
  };

  const stepCost = new Float32Array(count).fill(99);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!canAcceptPixel(i) || isNarrowSupportStem[i]) continue;
      const cid = compMap[i];
      classifyPropFacet(layer, intrinsic, i, y, cid, true, facet);
      const ny = facet.topNy;
      const nx = smoothNx[i];
      const minAllowedNy = facet.isGroundedDome ? -0.55 : facet.inContinuousUpperFacet ? -0.22 : -0.10;
      if (ny < minAllowedNy) continue;

      const upAlign = nx * dirInX + ny * dirInY;
      const windSlopeBonus =
        windSideSign !== 0
          ? Math.max(-0.14, Math.min(0.22, nx * windSideSign * 0.48 * dirFocus))
          : 0;

      if (facet.isPrismTop) {
        stepCost[i] = Math.max(0.32, 0.40 - windSlopeBonus * 0.25);
      } else if (facet.crossedIntoLowerFacade || facet.isDarkRecessedOpening) {
        stepCost[i] = 5.6;
      } else if (facet.isMultiTierBoughCrease) {
        stepCost[i] = 4.6;
      } else if (facet.inSlopedWedge) {
        const slopeFavor = Math.max(0, Math.min(1, (upAlign + 0.16) / 0.66));
        const matBoost = facet.inContinuousUpperFacet
          ? 0.22
          : facet.isGroundedDome
            ? 0.16
            : facet.distinctLower && upperFacetMatch[i] >= 0.62
              ? 0.14
              : 0;
        stepCost[i] = Math.max(0.36, 1.00 - 0.56 * slopeFavor - matBoost - windSlopeBonus * 0.45);
      } else if (ny >= 0.14 || upAlign >= 0.22) {
        const slopeFavor = Math.max(0, Math.min(1, upAlign / 0.58));
        stepCost[i] = Math.max(0.40, 1.08 - 0.60 * slopeFavor - windSlopeBonus * 0.35);
      } else if (ny >= 0.04 && dropFromApexMap[i] <= 12) {
        stepCost[i] = 1.65;
      } else {
        stepCost[i] = 4.8;
      }
    }
  }

  // 2-pass Chamfer 2D propagation (top-down L->R & R->L)
  const relaxSky = (i: number, ni: number, distMul: number, cid: number): void => {
    if (compMap[ni] !== cid) return;
    const cand = skyDist[ni] + stepCost[i] * distMul;
    if (cand < skyDist[i]) {
      skyDist[i] = cand;
    }
  };

  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (stepCost[i] > 50) continue;
        const cid = compMap[i];
        if (y > 0) {
          relaxSky(i, i - width, 1.0, cid);
          if (x > 0) relaxSky(i, i - width - 1, 1.38, cid);
          if (x < width - 1) relaxSky(i, i - width + 1, 1.38, cid);
        }
        if (x > 0) relaxSky(i, i - 1, 1.15, cid);
      }
      for (let x = width - 1; x >= 0; x--) {
        const i = row + x;
        if (stepCost[i] > 50) continue;
        const cid = compMap[i];
        if (x < width - 1) relaxSky(i, i + 1, 1.15, cid);
        if (y > 0) {
          if (x < width - 1) relaxSky(i, i - width + 1, 1.38, cid);
          if (x > 0) relaxSky(i, i - width - 1, 1.38, cid);
        }
      }
    }
  }

  // 3. Shadow-Aware Windward Shoulder & Blizzard Flank Clinging (`windDist`)
  const windNormalAt = (idx: number): number => {
    const nW = smoothNx[idx] * windSideSign;
    const sW = silNormalX[idx] * windSideSign;
    if (sW >= 0.22) return Math.max(nW, sW * 0.85);
    return nW >= -0.04 ? Math.max(nW, sW * 0.78) : nW;
  };

  const isWindwardSideSurface = (x: number, y: number, i: number, windN: number): boolean => {
    const ny = smoothNy[i];
    const effNy = silNormalY[i] >= -0.08 ? Math.max(ny, silNormalY[i] * 0.65) : ny;
    if (effNy < -0.26) return false;
    if (y + 1 < height && !foreground[i + width] && effNy < -0.04) return false;
    if (y + 2 < height && !foreground[i + width * 2] && effNy < -0.10) return false;
    if (effNy < 0) {
      if (windN < Math.abs(effNy) * 0.95) return false;
      const netFlux = windN * Math.abs(dirInX) + effNy * dirInY * 0.55;
      if (netFlux <= 0.02) return false;
    }
    return true;
  };

  const windDist = new Float32Array(count).fill(999);
  const windEaveSheltered = new Uint8Array(count);
  if (horizWind > 0.05 && windSideSign !== 0 && sideCling > 0.01) {
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        const cid = compMap[i];
        const ax1 = x + windSideSign;
        const ax2 = x + windSideSign * 2;
        let besideShadowAir = false;
        if (ax1 >= 0 && ax1 < width && !foreground[row + ax1] && airShadowComp[row + ax1] === cid) {
          besideShadowAir = true;
        } else if (
          ax1 >= 0 &&
          ax1 < width &&
          thinOutline[row + ax1] === 1 &&
          ax2 >= 0 &&
          ax2 < width &&
          !foreground[row + ax2] &&
          airShadowComp[row + ax2] === cid
        ) {
          besideShadowAir = true;
        }
        if (besideShadowAir) {
          for (let k = 0; k < 10; k++) {
            const wxIdx = x - windSideSign * k;
            if (wxIdx < 0 || wxIdx >= width) break;
            const ti = row + wxIdx;
            if (!foreground[ti] || compMap[ti] !== cid) break;
            windEaveSheltered[ti] = 1;
          }
        }
      }
    }

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!canAcceptPixel(i) || windEaveSheltered[i] || isNarrowSupportStem[i]) continue;
        const cid = compMap[i];
        const cSpanY = cid >= 0 ? compMaxY[cid] - compMinY[cid] + 1 : height;
        if (cSpanY < 32 && botRun[i] <= 6 && !hasTrueGroundSupport(x, y, i, cid)) continue;
        if (flankCatchiness[i] < 0.08) continue;

        const windN = windNormalAt(i);
        if (windN < 0.16 || !isWindwardSideSurface(x, y, i, windN)) continue;

        const ax1 = x + windSideSign;
        const ax2 = x + windSideSign * 2;
        let exposedToWindAir = false;
        if (ax1 >= 0 && ax1 < width) {
          const aIdx = row + ax1;
          if (!foreground[aIdx]) {
            if (airShadowComp[aIdx] !== cid && incidentOcclusion[aIdx] < 0.5) {
              exposedToWindAir = true;
            }
          } else if (thinOutline[aIdx] === 1 && ax2 >= 0 && ax2 < width) {
            const aIdx2 = row + ax2;
            if (!foreground[aIdx2] && airShadowComp[aIdx2] !== cid && incidentOcclusion[aIdx2] < 0.5) {
              exposedToWindAir = true;
            }
          }
        }
        if (exposedToWindAir) {
          windDist[i] = 0;
        }
      }
    }

    const xStart = windSideSign < 0 ? 0 : width - 1;
    const xEnd = windSideSign < 0 ? width : -1;
    const xStep = windSideSign < 0 ? 1 : -1;

    for (let pass = 0; pass < 2; pass++) {
      const yStart = pass === 0 ? 0 : height - 1;
      const yEnd = pass === 0 ? height : -1;
      const yStep = pass === 0 ? 1 : -1;
      for (let y = yStart; y !== yEnd; y += yStep) {
        const row = y * width;
        for (let x = xStart; x !== xEnd; x += xStep) {
          const i = row + x;
          if (!canAcceptPixel(i) || windEaveSheltered[i] || isNarrowSupportStem[i]) continue;
          if (flankCatchiness[i] < 0.08) continue;
          const windN = windNormalAt(i);
          if (windN < 0.16 || !isWindwardSideSurface(x, y, i, windN)) continue;

          const cid = compMap[i];
          const cSpanY = cid >= 0 ? compMaxY[cid] - compMinY[cid] + 1 : height;
          if (cSpanY < 32 && botRun[i] <= 6 && !hasTrueGroundSupport(x, y, i, cid)) continue;

          const wCost = windN >= 0.42 ? 0.72 : windN >= 0.25 ? 1.02 : 1.58;
          const prevX = x + windSideSign;
          if (prevX >= 0 && prevX < width) {
            const ni = row + prevX;
            if (compMap[ni] === cid && windDist[ni] + wCost < windDist[i]) {
              windDist[i] = windDist[ni] + wCost;
            }
            if (y > 0) {
              const niUp = (y - 1) * width + prevX;
              if (compMap[niUp] === cid && windDist[niUp] + wCost * 1.35 < windDist[i]) {
                windDist[i] = windDist[niUp] + wCost * 1.35;
              }
            }
            if (y + 1 < height) {
              const niDn = (y + 1) * width + prevX;
              if (compMap[niDn] === cid && windDist[niDn] + wCost * 1.35 < windDist[i]) {
                windDist[i] = windDist[niDn] + wCost * 1.35;
              }
            }
          }
          const prevY = y - yStep;
          if (prevY >= 0 && prevY < height) {
            const niV = prevY * width + x;
            if (compMap[niV] === cid && windDist[niV] + wCost * 1.25 < windDist[i]) {
              windDist[i] = windDist[niV] + wCost * 1.25;
            }
          }
        }
      }
    }
  }

  // 4. Combine Continuous Potentials from all 4 Primitives: P_top + P_tier + P_wind + P_basal -> P_raw[i]
  const pRaw = new Float32Array(count);
  const pIsWindCling = new Uint8Array(count);
  const slopeScale = 0.04 + 1.69 * roofSlopeDepth;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!canAcceptPixel(i)) continue;
      const cid = compMap[i];
      const vis = Math.max(0, 1.0 - incidentOcclusion[i]);
      const ny = smoothNy[i];
      const nx = smoothNx[i];
      const span = Math.max(8, Math.min(140, smoothSpanY[i]));
      const cSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - compMinY[cid] + 1) : height;
      const cStdL = cid >= 0 ? compStdLum[cid] : 0;
      const isTexturedComp = cStdL >= 0.036;
      const wave = macroWave(x, y, salt);

      const windBias =
        windSideSign !== 0
          ? Math.max(-0.16, Math.min(0.26, windNormalAt(i) * 0.58 * dirFocus))
          : 0;

      // (a) Ground-contact basal snowbank
      let pBasal = 0;
      if (hasTrueGroundSupport(x, y, i, cid) && cSpanY >= 16 && vis > 0.25) {
        const cMidX = cid >= 0 ? (compMinX[cid] + compMaxX[cid]) * 0.5 : width * 0.5;
        const halfW = cid >= 0 ? Math.max(1, (compMaxX[cid] - compMinX[cid]) * 0.5) : width * 0.5;
        const sideFrac = Math.min(1, Math.abs(x - cMidX) / halfW);
        const windSide = Math.max(-0.4, Math.min(0.6, ((x - cMidX) / halfW) * (-wx)));
        const driftH = isWindMode
          ? 2.8 + 2.0 * (0.5 + 0.5 * wave) + 1.6 * Math.max(0, windSide)
          : 2.2 + 1.4 * sideFrac + 0.6 * wave;
        if (botRun[i] <= driftH) {
          isBasalDrift[i] = 1;
          pBasal = Math.max(0.24, 1.0 - botRun[i] / Math.max(1.5, driftH + 0.8)) * vis;
        }
      }

      // (b) Gravity-Supported Top Pillow (`P_top`)
      let pTop = 0;
      classifyPropFacet(layer, intrinsic, i, y, cid, false, facet);
      const isMultiTierComp = facet.isMultiTier;
      const isConicalFoliage = facet.isConicalFoliage;
      const isGroundedDome = facet.isGroundedDome;
      const isPrismTop = facet.isPrismTop;
      const distinctLower = facet.distinctLower;
      const topNy = facet.topNy;

      const minTopNy = isGroundedDome ? -0.55 : facet.inContinuousUpperFacet ? -0.22 : -0.06;
      if (!isNarrowSupportStem[i] && !facet.isDarkRecessedOpening && skyDist[i] < 64 && topNy >= minTopNy) {
        const upAlign = nx * dirInX + topNy * dirInY;

        let maxTopDepth: number;
        if (isPrismTop) {
          maxTopDepth = Math.max(5.5, (4.0 + span * 0.48) * slopeScale + 1.0 * wave);
        } else if (facet.isMultiTierBoughCrease) {
          maxTopDepth = 0;
        } else if (facet.inSlopedWedge) {
          const effectiveRise = facet.inContinuousUpperFacet
            ? Math.max(contourRise[i], compUpperFacetH[cid])
            : contourRise[i];
          const riseDepth = isConicalFoliage
            ? 1.55
            : isMultiTierComp
              ? Math.min(3.6, 1.8 + effectiveRise * 0.05)
              : isGroundedDome
                ? Math.min(56, 8.0 + effectiveRise * 1.45)
                : distinctLower
                  ? Math.min(48, 4.2 + effectiveRise * 1.02)
                  : Math.min(15, 3.8 + effectiveRise * 0.36);
          const archBoost = distinctLower ? 1.0 + gableArchSlope * 0.65 * contourSideFrac[i] : 1.0;
          const domeReposeTaper =
            !distinctLower && !isGroundedDome && !isMultiTierComp && contourRise[i] >= 8
              ? Math.max(0.28, Math.min(1.0, (topNy + 0.04) / 0.38))
              : 1.0;
          const alignScale = isGroundedDome
            ? 0.86 + 0.32 * Math.max(0, Math.min(1.0, (upAlign + 0.35) / 0.85))
            : 0.66 + 0.56 * Math.max(0, Math.min(1.0, (upAlign + 0.16) / 0.70));
          const minRimFloor = isConicalFoliage
            ? 0.9 + 0.55 * roofSlopeDepth
            : isMultiTierComp
              ? 1.2 + 1.0 * roofSlopeDepth
              : 1.4 + 2.4 * roofSlopeDepth;
          maxTopDepth = Math.max(
            minRimFloor,
            riseDepth * slopeScale * archBoost * domeReposeTaper * alignScale * (1.0 + windBias) +
              (isConicalFoliage ? 0.45 : 1.1) * wave,
          );
          if (isConicalFoliage) {
            maxTopDepth = Math.min(1.6, maxTopDepth);
          }
        } else if (facet.crossedIntoLowerFacade || facet.curvedDomeCutoff) {
          maxTopDepth = 0;
        } else {
          const upFavor = 0.58 + 0.72 * Math.min(0.85, Math.max(0, topNy));
          const domeTaper =
            dropFromApexMap[i] > 0
              ? Math.max(0.45, 1.0 - dropFromApexMap[i] / Math.max(10, span * 0.45))
              : 1.0;
          const capFactor = isMultiTierComp ? 0.05 : 0.22;
          maxTopDepth = Math.max(
            isMultiTierComp ? 1.8 : 3.2,
            (isMultiTierComp ? 1.4 : 2.5 + Math.min(isMultiTierComp ? 3.5 : 24, span * capFactor)) *
              slopeScale *
              upFavor *
              domeTaper *
              (1.0 + windBias * 0.6) +
              0.7 * wave,
          );
        }

        if (maxTopDepth > 0 && skyDist[i] <= maxTopDepth) {
          let rawTop = Math.max(0, 1.0 - skyDist[i] / Math.max(2.0, maxTopDepth)) * vis;
          if (isTexturedComp && !isPrismTop && celBandContrast > 0.02 && skyDist[i] > 2.8) {
            const creviceCutoff = 0.22 * (0.55 + 0.85 * celBandContrast);
            if (compCelRank[i] < creviceCutoff && rowCelRank[i] < creviceCutoff + 0.08) {
              rawTop *= Math.max(0.28, 1.0 - 0.62 * celBandContrast);
            }
          }
          pTop = rawTop;
        }
      }

      if (
        isMultiTierComp &&
        !isNarrowSupportStem[i] &&
        topRun[i] >= 1 &&
        topRun[i] <= 3 &&
        botRun[i] >= 1
      ) {
        const cMinYLocal = cid >= 0 ? compMinY[cid] : 0;
        const relYLocal = (y - cMinYLocal) / Math.max(1, cSpanY);
        const nearSpireTip = isConicalFoliage && relYLocal < 0.24;
        const tipDepth = nearSpireTip
          ? Math.max(1.2, (1.2 + 0.6 * roofSlopeDepth) * (1.0 + windBias * 0.35))
          : Math.max(2.0, (2.0 + 1.2 * roofSlopeDepth) * (1.0 + windBias * 0.42) + 0.35 * wave);
        if (topRun[i] <= tipDepth) {
          const pOuterTip =
            Math.max(0.28, 1.0 - (topRun[i] - 0.5) / Math.max(1.3, tipDepth + 0.4)) *
            (0.82 + 0.18 * roofSlopeDepth) *
            vis;
          if (pOuterTip > pTop) pTop = pOuterTip;
        }
      }

      // (c) Multi-Tier Shelf / Bough Cushions & Outlined Architectural Top-Cap Rims (`P_tier`)
      let pTier = 0;
      if (tierSensitivity > 0.01 && !isNarrowSupportStem[i]) {
        if (validCapRimMask[i] === 1) {
          pTier = (0.78 + 0.18 * tierSensitivity) * vis;
        } else if (
          tierRunMap[i] < 12 &&
          (ny >= -0.09 ||
            (isMultiTierComp && botRun[i] >= 1 && tierRunMap[i] <= 3.0) ||
            (!isMultiTierComp && tierRunMap[i] <= 4.0 && ny >= -0.28 && botRun[i] >= 4))
        ) {
          const maxTierD = isConicalFoliage
            ? Math.max(
                1.5,
                (1.3 + 2.1 * tierSensitivity) *
                  (0.78 + 0.30 * roofSlopeDepth) *
                  (1.0 + windBias * 0.45) +
                  0.35 * wave,
              )
            : isMultiTierComp
              ? Math.max(
                  1.2,
                  (1.0 + 1.8 * tierSensitivity) *
                    (0.72 + 0.38 * roofSlopeDepth) *
                    (1.0 + windBias * 0.55) +
                    0.35 * wave,
                )
              : Math.max(
                  2.2,
                  (2.2 + 5.8 * tierSensitivity) *
                    (0.62 + 0.72 * roofSlopeDepth) *
                    (1.0 + windBias * 0.85) +
                    0.8 * wave,
                );
          if (tierRunMap[i] <= maxTierD) {
            pTier =
              Math.max(0, 1.0 - tierRunMap[i] / Math.max(1.1, maxTierD)) *
              (0.78 + 0.22 * tierSensitivity) *
              vis;
          }
        }
        if (isMultiTierComp && botRun[i] >= 1 && cSpanY >= 24) {
          const lumAbove1 =
            y > 0 && foreground[i - width] && !thinOutline[i - width]
              ? intrinsic.smoothLum[i - width]
              : intrinsic.smoothLum[i];
          const lumAbove2 =
            y > 1 && foreground[i - width * 2] && !thinOutline[i - width * 2]
              ? intrinsic.smoothLum[i - width * 2]
              : lumAbove1;
          const lumStepUp = intrinsic.smoothLum[i] - Math.min(lumAbove1, lumAbove2);
          const rawUp1 =
            y > 0 && foreground[i - width] && !thinOutline[i - width] ? luminance[i - width] : luminance[i];
          const rawUp2 =
            y > 1 && foreground[i - width * 2] && !thinOutline[i - width * 2]
              ? luminance[i - width * 2]
              : rawUp1;
          const rawStepUp = luminance[i] - Math.min(rawUp1, rawUp2);
          const hasInternalOutlineAbove =
            y > 0 && thinOutline[i - width] === 1 && y > 1 && foreground[i - width * 2] === 1;
          const isShadedSideBoughLedge =
            isConicalFoliage &&
            luminance[i] >= 0.24 &&
            (rawStepUp >= 0.055 ||
              (hasInternalOutlineAbove && luminance[i] >= 0.28) ||
              (layer.collisionLedge[i] === 1 && luminance[i] >= 0.26));
          const isLocalBoughTop =
            isShadedSideBoughLedge ||
            hasInternalOutlineAbove ||
            layer.collisionLedge[i] === 1 ||
            lumStepUp >= 0.030 - 0.010 * tierSensitivity ||
            (!isConicalFoliage &&
              layer.paintedLightSignal[i] >= 0.040 &&
              layer.curvature[i] >= 0.035 &&
              rowCelRank[i] >= 0.68 - 0.12 * tierSensitivity);
          if (
            isLocalBoughTop &&
            (isShadedSideBoughLedge || intrinsic.smoothLum[i] >= bandMeanLum[i] - 0.14 * bandStdLum[i])
          ) {
            const stepStrength = Math.min(
              1.0,
              Math.max(
                hasInternalOutlineAbove || layer.collisionLedge[i] === 1 ? 0.84 : 0,
                lumStepUp / 0.065,
                rawStepUp / 0.095,
              ),
            );
            const cTier =
              (0.50 + 0.46 * stepStrength) *
              (0.70 + 0.30 * tierSensitivity) *
              (0.82 + 0.24 * roofSlopeDepth) *
              (1.0 + windBias * 0.45) *
              vis;
            if (cTier > pTier) pTier = cTier;
          }
        }
      }

      // (d) Diffuse-Aware Windward Shoulder & High-Wind Blizzard Clinging (`P_wind`)
      let pWind = 0;
      if (
        !isConicalFoliage &&
        horizWind > 0.05 &&
        windSideSign !== 0 &&
        sideCling > 0.01 &&
        windDist[i] < 22 &&
        !windEaveSheltered[i] &&
        !isNarrowSupportStem[i]
      ) {
        const windN = windNormalAt(i);
        if (
          windN >= 0.16 &&
          isWindwardSideSurface(x, y, i, windN) &&
          flankCatchiness[i] >= 0.08
        ) {
          const effUpperY = Math.max(ny, silNormalY[i] * 0.72);
          const upperShoulder = Math.max(0, Math.min(1, (effUpperY - 0.06) / 0.22));
          const stormDrive = Math.max(
            0,
            Math.min(1, (horizWind * (0.70 + 0.90 * sideCling) - 0.36) / 0.46),
          );
          const effectiveFlankDrive = Math.max(upperShoulder * dirFocus * 1.45, stormDrive);

          if (effectiveFlankDrive > 0.04) {
            const patchA = smoothValueNoise2D(x / 10.5, y / 10.5, 521 + salt);
            const patchB = smoothValueNoise2D(
              (x * 0.72 + y * 0.69) / 6.8,
              (-x * 0.69 + y * 0.72) / 6.8,
              631 + salt,
            );
            const patchWave = 0.62 * patchA + 0.38 * patchB;
            const topProx = Math.max(0, 1.0 - smoothTopDist[i] / 24.0);
            const reliefSupport = Math.min(0.30, localRelief[i] * 0.34 + flankCatchiness[i] * 0.14);

            const thicknessMod = 0.42 + 0.82 * Math.max(upperShoulder, patchWave);
            const maxWindD =
              (1.4 + 7.2 * effectiveFlankDrive) *
              (0.44 + 0.82 * Math.min(1.25, windN / 0.50)) *
              thicknessMod;

            if (windDist[i] <= maxWindD) {
              const radialFalloff = 1.0 - windDist[i] / Math.max(1.5, maxWindD);
              const clingingAffinity =
                upperShoulder * 0.76 +
                patchWave * 0.64 +
                reliefSupport +
                0.14 * topProx +
                0.52 * effectiveFlankDrive +
                0.24 * Math.min(1, windN / 0.50);
              const patchGate = Math.max(0, Math.min(1, (clingingAffinity - 0.86) / 0.34));
              pWind = radialFalloff * patchGate * (0.55 + 0.45 * effectiveFlankDrive) * vis;
            }
          }
        }
      }

      const pBest = Math.max(pTop, pTier, pWind, pBasal);
      if (pBest > 0) {
        pRaw[i] = Math.min(1.0, pBest * (0.94 + 0.12 * affinity[i]));
        if (pWind > pTop && pWind > pTier && pWind > pBasal) {
          pIsWindCling[i] = 1;
        }
      }
    }
  }

  // 5. Intra-Component Edge-Preserving 3x3 Gaussian Field Smoothing (`pRaw` -> `pSmooth`)
  const pSmooth = new Float32Array(count);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!canAcceptPixel(i)) continue;
      const cid = compMap[i];
      const isMultiTier = cid >= 0 && compIsMultiTierVolume[cid] === 1;
      const isConical = cid >= 0 && compIsConicalFoliage[cid] === 1;
      const ny = smoothNy[i];
      const centerW = isConical ? 7 : isMultiTier ? 9 : 4;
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
          if (!canAcceptPixel(ni) || compMap[ni] !== cid) continue;
          if (Math.abs(smoothNy[ni] - ny) > 0.42) continue;
          const w = isConical
            ? dy === 0
              ? 1.8
              : dx === 0
                ? 0.25
                : 0.15
            : isMultiTier
              ? dy === 0
                ? 2
                : 0.4
              : dx === 0 || dy === 0
                ? 2
                : 1;
          if (w <= 0) continue;
          sum += pRaw[ni] * w;
          wSum += w;
        }
      }
      pSmooth[i] = sum / wSum;
    }
  }

  // 6. Universal Morphological Pillow Regularization (guarded by `useMorphology`)
  const active = new Uint8Array(count);
  const ACTIVE_CUT = 0.18;
  for (let i = 0; i < count; i++) {
    if (pSmooth[i] >= ACTIVE_CUT) active[i] = 1;
  }

  if (useMorphology) {
    // Pass 6a: 1px Interior Pinhole & Concave-Notch Closing
    const closed = new Uint8Array(active);
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (active[i] || !foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        if (sameCompSelfOcc[i] || incidentOcclusion[i] >= 0.5) continue;
        const cid = compMap[i];
        if (cid >= 0 && compIsConicalFoliage[cid] === 1) continue;
        if (smoothNy[i] < -0.24) continue;
        if (thinOutline[i]) {
          if (
            smoothNy[i] >= 0.14 &&
            active[i - width] &&
            active[i + width] &&
            compMap[i - width] === cid &&
            compMap[i + width] === cid
          ) {
            closed[i] = 1;
            pSmooth[i] = Math.max(ACTIVE_CUT + 0.05, 0.5 * (pSmooth[i - width] + pSmooth[i + width]));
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
          if (!active[i]) continue;
          const cid = compMap[i];
          const isMultiTier = cid >= 0 && compIsMultiTierVolume[cid] === 1;
          const isProtectedRim = (isMultiTier && topRun[i] <= 3) || validCapRimMask[i] === 1;
          const lAct = active[i - 1] && compMap[i - 1] === cid ? 1 : 0;
          const rAct = active[i + 1] && compMap[i + 1] === cid ? 1 : 0;
          const uAct = active[i - width] && compMap[i - width] === cid ? 1 : 0;
          const dAct = active[i + width] && compMap[i + width] === cid ? 1 : 0;
          const n4 = lAct + rAct + uAct + dAct;

          if (n4 === 0 && localRowRunW[i] >= 3 && !isProtectedRim) {
            nextAct[i] = 0;
            continue;
          }
          if (n4 === 1 && localRowRunW[i] >= 5 && !isMultiTier && !validCapRimMask[i]) {
            const isNarrowApex = !foreground[i - width] && localRowRunW[i] <= 5;
            if (!isNarrowApex) {
              nextAct[i] = 0;
              continue;
            }
          }
          if (
            !isMultiTier &&
            !validCapRimMask[i] &&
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
      const isMultiTier = cid >= 0 && compIsMultiTierVolume[cid] === 1;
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
        if (validCapRimMask[cur]) touchesCapRim = true;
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
      const isConicalComp = cid >= 0 && compIsConicalFoliage[cid] === 1;
      const minCluster = touchesCapRim
        ? 1
        : isConicalComp
          ? touchesOuterRim
            ? 1
            : 3
          : isMultiTier
            ? touchesOuterRim
              ? 1
              : 2
            : 4;
      if (compArea >= 80 && tail < minCluster) {
        for (let k = 0; k < tail; k++) active[bfsQ[k]] = 0;
      }
    }
  }

  // 7. Write Natural Sky-Fall Temporal Arrival Ranks (`continuousRank`) & Discrete Stages (`stageMap`)
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!active[i]) continue;
      const cid = compMap[i];
      const cMinY = cid >= 0 ? compMinY[cid] : 0;
      const cSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - cMinY + 1) : height;
      const relY = Math.max(0, Math.min(1, (y - cMinY) / cSpanY));
      const pNorm = Math.max(0, Math.min(1, (pSmooth[i] - ACTIVE_CUT) / (1.0 - ACTIVE_CUT)));

      if (isBasalDrift[i]) {
        const tau = 0.34 + (1.0 - pNorm) * 0.60;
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
          ? -Math.max(-0.07, Math.min(0.07, windNormalAt(i) * 0.15 * dirFocus))
          : 0;
      const edgeFeather = (1.0 - pNorm) * 0.30;

      const rawScore =
        (1.0 - clumpStretch) * 0.54 +
        (1.0 - microReliefTerm) * 0.16 +
        verticalBias +
        edgeFeather +
        windEarly;
      const tau = 0.08 + rawScore * 0.88;
      writeDirectArrival(i, Math.max(0.06, Math.min(0.96, tau)), stageMap, continuousRank);
    }
  }
}
