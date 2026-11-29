import type { LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropCanopySurfaceIntrinsic } from "../surface/index.js";
import { classifyPropFacet, createFacetClassification } from "./facet-classifier.js";

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export interface DepositionWindParams {
  readonly dirInX: number;
  readonly dirInY: number;
  readonly horizWind: number;
  readonly windSideSign: -1 | 0 | 1;
  readonly dirFocus: number;
  readonly sideCling: number;
}

export function windNormalAt(
  intrinsic: PropCanopySurfaceIntrinsic,
  idx: number,
  windSideSign: -1 | 0 | 1,
): number {
  const nW = intrinsic.smoothNx[idx] * windSideSign;
  const sW = intrinsic.silNormalX[idx] * windSideSign;
  if (sW >= 0.22) return Math.max(nW, sW * 0.85);
  return nW >= -0.04 ? Math.max(nW, sW * 0.78) : nW;
}

export function isWindwardSideSurface(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  y: number,
  i: number,
  windN: number,
  dirInX: number,
  dirInY: number,
): boolean {
  const { width, height, foreground } = layer;
  const ny = intrinsic.smoothNy[i];
  const effNy = intrinsic.silNormalY[i] >= -0.08 ? Math.max(ny, intrinsic.silNormalY[i] * 0.65) : ny;
  if (effNy < -0.26) return false;
  if (y + 1 < height && !foreground[i + width] && effNy < -0.04) return false;
  if (y + 2 < height && !foreground[i + width * 2] && effNy < -0.10) return false;
  if (effNy < 0) {
    if (windN < Math.abs(effNy) * 0.95) return false;
    const netFlux = windN * Math.abs(dirInX) + effNy * dirInY * 0.55;
    if (netFlux <= 0.02) return false;
  }
  return true;
}

/**
 * Pass 2: Smooth 2D Cost-Weighted Geodesic Sky-Distance (`skyDist`) via 2-pass Chamfer propagation.
 */
export function computeSkyGeodesicDistance(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  incidentOcclusion: Float32Array,
  airShadowComp: Int32Array,
  canAcceptPixel: (i: number) => boolean,
  wind: DepositionWindParams,
  skyVis: Float32Array,
): Float32Array {
  const { width, height, foreground, thinOutline } = layer;
  const {
    compMap,
    topRun,
    topBorderFullBleed,
    croppedTopCol,
    smoothNx,
    smoothNy,
    silNormalY,
    dropFromApexMap,
    upperFacetMatch,
    isNarrowSupportStem,
    hasLowerFacadeSeam,
    seamShelf,
    structuralBarrier,
  } = intrinsic;
  const { dirInX, dirInY, windSideSign, dirFocus } = wind;
  const count = width * height;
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
      const unoccludedByHigherLayer = incidentOcclusion[i] < 0.35;
      const exposedThinShelf =
        unoccludedByHigherLayer &&
        thinOutline[i] === 1 &&
        y > 0 &&
        !foreground[i - width] &&
        y + 1 < height &&
        !foreground[i + width];
      if (exposedThinShelf) {
        skyDist[i] = 0;
        continue;
      }
      if (unoccludedByHigherLayer && seamShelf[i] === 1 && y > 0 && seamShelf[i - width] === 0) {
        skyDist[i] = 0;
        continue;
      }

      const skyFacingNy = Math.max(smoothNy[i], silNormalY[i] * 0.72);
      if (skyFacingNy < -0.06 && hasLowerFacadeSeam[i] === 0) continue;

      // Cross-layer occluded top edges (e.g. a trunk or pillar extending beneath a higher-Z canopy/roof)
      // are physically sheltered from open sky and must NOT seed a top-cap snow blanket downward.
      const aboveIsAir =
        unoccludedByHigherLayer &&
        (y === 0 ||
          (!foreground[i - width] && (airShadowComp[i - width] !== cid || skyVis[i] > 0.04)) ||
          (y >= 2 &&
            thinOutline[i - width] === 1 &&
            !foreground[i - width * 2] &&
            (airShadowComp[i - width * 2] !== cid || skyVis[i] > 0.04)));
      const recessedDeckSeed =
        unoccludedByHigherLayer &&
        hasLowerFacadeSeam[i] === 1 &&
        y > 0 &&
        (thinOutline[i - width] === 1 || hasLowerFacadeSeam[i - width] === 0);
      const diagUpX = x + windSideSign;
      const diagUpAir =
        unoccludedByHigherLayer &&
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

  const facet = createFacetClassification();
  const stepCost = new Float32Array(count).fill(99);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (structuralBarrier[i] === 1 || isNarrowSupportStem[i]) continue;
      const cid = compMap[i];
      if (seamShelf[i] === 1 && canAcceptPixel(i)) {
        stepCost[i] = 0.75;
        continue;
      }
      if (!canAcceptPixel(i)) {
        // Bridge isolated interior texture / shingle ink flecks inside a continuous sloped roof.
        if (
          foreground[i] &&
          thinOutline[i] &&
          skyVis[i] > 0.01 &&
          y > 0 &&
          y + 1 < height &&
          x > 0 &&
          x + 1 < width
        ) {
          const vertBridge =
            foreground[i - width] &&
            foreground[i + width] &&
            compMap[i - width] === cid &&
            compMap[i + width] === cid &&
            !hasLowerFacadeSeam[i - width] &&
            !thinOutline[i - width] &&
            !thinOutline[i + width];
          const horizBridge =
            foreground[i - 1] &&
            foreground[i + 1] &&
            compMap[i - 1] === cid &&
            compMap[i + 1] === cid &&
            !hasLowerFacadeSeam[i - 1] &&
            !hasLowerFacadeSeam[i + 1] &&
            (!thinOutline[i - 1] || !thinOutline[i + 1]);
          if (vertBridge || horizBridge) {
            const probe = vertBridge ? i + width : !thinOutline[i - 1] ? i - 1 : i + 1;
            const py = (probe / width) | 0;
            classifyPropFacet(layer, intrinsic, probe, py, cid, true, facet);
            if (facet.inContinuousUpperFacet && upperFacetMatch[probe] >= 0.48) {
              stepCost[i] = 0.92;
            }
          }
        }
        continue;
      }

      classifyPropFacet(layer, intrinsic, i, y, cid, true, facet);
      const ny = facet.topNy;
      const nx = smoothNx[i];
      // Continuous normal floor: smoothly lowers for unbroken curved volumes & continuous upper facets
      const minAllowedNy = Math.min(
        lerp(-0.10, -0.54, facet.curvedVol),
        facet.inContinuousUpperFacet ? -0.22 : -0.10,
      );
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
      } else if (facet.isFoliageCrease) {
        stepCost[i] = 4.6;
      } else if (facet.inSlopedWedge) {
        const slopeFavor = Math.max(0, Math.min(1, (upAlign + 0.16) / 0.66));
        const matBoost = Math.max(
          facet.inContinuousUpperFacet ? 0.22 : facet.distinctLower && upperFacetMatch[i] >= 0.62 ? 0.14 : 0,
          0.16 * facet.curvedVol,
        );
        stepCost[i] = Math.max(0.36, 1.00 - 0.56 * slopeFavor - matBoost - windSlopeBonus * 0.45);
      } else if (ny >= 0.14 || upAlign >= 0.22) {
        const slopeFavor = Math.max(0, Math.min(1, upAlign / 0.58));
        const baseStep = Math.max(0.40, 1.08 - 0.60 * slopeFavor - windSlopeBonus * 0.35);
        // On a flat-topped vertical face (no silhouette slope and no distinct upper deck),
        // keep geodesic distance proportional to true vertical pixel distance beyond the top rim
        // so EDT/painted-stripe normals never pull snow arbitrarily deep down a flat wall.
        const onFlatVerticalFace =
          !facet.distinctLower &&
          facet.foliage < 0.35 &&
          intrinsic.contourRise[i] < 4 &&
          topRun[i] > 4;
        stepCost[i] = onFlatVerticalFace ? Math.max(1.0, baseStep) : baseStep;
      } else if (ny >= 0.04 && dropFromApexMap[i] <= 12) {
        stepCost[i] = 1.65;
      } else {
        stepCost[i] = 4.8;
      }
    }
  }

  const relaxSky = (i: number, ni: number, distMul: number, cid: number): void => {
    if (compMap[ni] !== cid) return;
    if (seamShelf[ni] !== seamShelf[i]) return;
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

  return skyDist;
}

/**
 * Pass 3: Shadow-Aware Windward Shoulder & Blizzard Flank Clinging (`windDist`, `windEaveSheltered`).
 */
export function computeWindFlankDistance(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  incidentOcclusion: Float32Array,
  airShadowComp: Int32Array,
  canAcceptPixel: (i: number) => boolean,
  hasTrueGroundSupport: (x: number, y: number, i: number, cid: number) => boolean,
  wind: DepositionWindParams,
): {
  readonly windDist: Float32Array;
  readonly windEaveSheltered: Uint8Array;
} {
  const { width, height, foreground, thinOutline } = layer;
  const {
    compMap,
    compMinY,
    compCrownMaxY,
    botRun,
    flankCatchiness,
    isNarrowSupportStem,
  } = intrinsic;
  const { dirInX, dirInY, horizWind, windSideSign, sideCling } = wind;
  const count = width * height;

  const windDist = new Float32Array(count).fill(999);
  const windEaveSheltered = new Uint8Array(count);

  if (horizWind <= 0.05 || windSideSign === 0 || sideCling <= 0.01) {
    return { windDist, windEaveSheltered };
  }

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
      if (!canAcceptPixel(i) || windEaveSheltered[i] || isNarrowSupportStem[i] || incidentOcclusion[i] >= 0.35) continue;
      const cid = compMap[i];
      const cSpanY = cid >= 0 ? compCrownMaxY[cid] - compMinY[cid] + 1 : height;
      if (cSpanY < 32 && botRun[i] <= 6 && !hasTrueGroundSupport(x, y, i, cid)) continue;
      if (flankCatchiness[i] < 0.08) continue;

      const windN = windNormalAt(intrinsic, i, windSideSign);
      if (windN < 0.16 || !isWindwardSideSurface(layer, intrinsic, y, i, windN, dirInX, dirInY)) {
        continue;
      }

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
        if (!canAcceptPixel(i) || windEaveSheltered[i] || isNarrowSupportStem[i] || incidentOcclusion[i] >= 0.35) continue;
        if (flankCatchiness[i] < 0.08) continue;
        const windN = windNormalAt(intrinsic, i, windSideSign);
        if (windN < 0.16 || !isWindwardSideSurface(layer, intrinsic, y, i, windN, dirInX, dirInY)) {
          continue;
        }

        const cid = compMap[i];
        const cSpanY = cid >= 0 ? compCrownMaxY[cid] - compMinY[cid] + 1 : height;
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

  return { windDist, windEaveSheltered };
}
