import { smoothValueNoise2D } from "../../../base/hash.js";
import { PhaseMaskHint, type LayerGBuffer25D, type PhasePresetConfig } from "../../../base/types/index.js";
import type { PropCanopySurfaceIntrinsic } from "../surface/index.js";
import { classifyPropFacet, createFacetClassification } from "./facet-classifier.js";
import {
  isWindwardSideSurface,
  windNormalAt,
  type DepositionWindParams,
} from "./geodesic-fields.js";
import { macroWave } from "./incident-visibility.js";

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Pass 4: Unified Continuous 2D Potential Field (`P_top + P_tier + P_wind + P_basal -> pRaw`).
 * Smoothly blends across continuous geometric fields (`foliage`, `apexTaper`, `curvedVol`)
 * without brittle 0/1 morphological class switches.
 */
export function computeDepositionPotentials(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  incidentOcclusion: Float32Array,
  skyVis: Float32Array,
  affinity: Float32Array,
  preset: PhasePresetConfig,
  isWindMode: boolean,
  wx: number,
  wind: DepositionWindParams,
  skyDist: Float32Array,
  windDist: Float32Array,
  windEaveSheltered: Uint8Array,
  canAcceptPixel: (i: number) => boolean,
  hasTrueGroundSupport: (x: number, y: number, i: number, cid: number) => boolean,
  isBasalDrift: Uint8Array,
  salt: number,
): {
  readonly pRaw: Float32Array;
  readonly pIsWindCling: Uint8Array;
} {
  const { width, height, foreground, luminance, thinOutline, phaseMask } = layer;
  const {
    compMap,
    compMinX,
    compMaxX,
    compMinY,
    compMaxY,
    compCrownMaxY,
    compFoliageField,
    compApexTaper,
    compCurvedVolume,
    compCelRank,
    rowCelRank,
    topRun,
    botRun,
    smoothSpanY,
    smoothNx,
    smoothNy,
    localRelief,
    silNormalY,
    flankCatchiness,
    compStdLum,
    contourRise,
    contourSideFrac,
    smoothTopDist,
    dropFromApexMap,
    compUpperFacetH,
    isNarrowSupportStem,
    bandMeanLum,
    bandStdLum,
    tierRunMap,
    validCapRimMask,
    seamShelf,
    structuralBarrier,
  } = intrinsic;
  const surface = preset.surface ?? {};
  const roofSlopeDepth = surface.roofSlopeDepth ?? 0.58;
  const gableArchSlope = surface.gableArchSlope ?? 0.36;
  const tierSensitivity = surface.tierSensitivity ?? 0.72;
  const celBandContrast = surface.celBandContrast ?? 0.55;
  const { dirInX, dirInY, horizWind, windSideSign, dirFocus, sideCling } = wind;
  const count = width * height;

  const pRaw = new Float32Array(count);
  const pIsWindCling = new Uint8Array(count);
  const slopeScale = 0.04 + 1.69 * roofSlopeDepth;
  const facet = createFacetClassification();

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      if (phaseMask && phaseMask[i] === PhaseMaskHint.Exclude) continue;
      const cid = compMap[i];
      const foliageC = cid >= 0 ? compFoliageField[cid] : 0;
      const apexTaperC = cid >= 0 ? compApexTaper[cid] : 0;
      const curvedVolC = cid >= 0 ? compCurvedVolume[cid] : 0;

      // On serrated tapered conifers, diffuse ambient rays still reach lower boughs cleanly;
      // blend visibility smoothly with cross-layer incident transmittance as apexTaper increases.
      const openVis = Math.max(0, 1.0 - incidentOcclusion[i]);
      const vis = apexTaperC > 0.5 ? Math.max(skyVis[i], openVis * apexTaperC) : skyVis[i];

      if (phaseMask && phaseMask[i] === PhaseMaskHint.Catch) {
        if (vis > 0.01) {
          pRaw[i] = Math.min(1.0, 0.95 * vis);
        }
        continue;
      }
      const fullSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - compMinY[cid] + 1) : height;
      const crownSpanY = cid >= 0 ? Math.max(1, compCrownMaxY[cid] - compMinY[cid] + 1) : height;
      const wave = macroWave(x, y, salt);

      // (a) Universal ground-contact basal submersion (`P_basal`)
      let pBasal = 0;
      const colSpanY = topRun[i] + botRun[i] + 1;
      const baseDist = Math.max(0, botRun[i] - 1);
      const colBottomY = y + baseDist;
      const isFoliageOverhang =
        cid >= 0 && foliageC >= 0.35 && !isNarrowSupportStem[i] && compMaxY[cid] - colBottomY > 3;
      let hasSameCompBelowGap = false;
      let isLiftedArchUnderside = false;
      if (cid >= 0 && baseDist <= 4 && colBottomY + 1 < height) {
        if (foreground[(colBottomY + 1) * width + x]) {
          hasSameCompBelowGap = true;
        } else {
          const probeMax = Math.min(height - 1, colBottomY + 14);
          for (let py = colBottomY + 2; py <= probeMax; py++) {
            const pi = py * width + x;
            if (foreground[pi] && compMap[pi] === cid) {
              hasSameCompBelowGap = true;
              break;
            }
          }
          // Detect lifted undersides suspended between two lower supports of the same component
          // (e.g. archways, table undersides, or torsos between legs/feet): not touching ground.
          if (!hasSameCompBelowGap && compMaxY[cid] - colBottomY >= 2) {
            const archRow = (colBottomY + 1) * width;
            let hasLeftSupport = false;
            let hasRightSupport = false;
            for (let dx = 1; dx <= 6; dx++) {
              if (!hasLeftSupport && x - dx >= 0 && foreground[archRow + x - dx] && compMap[archRow + x - dx] === cid) {
                hasLeftSupport = true;
              }
              if (!hasRightSupport && x + dx < width && foreground[archRow + x + dx] && compMap[archRow + x + dx] === cid) {
                hasRightSupport = true;
              }
              if (hasLeftSupport && hasRightSupport) {
                isLiftedArchUnderside = true;
                break;
              }
            }
          }
        }
      }
      const validWallBase =
        colSpanY >= 6 && !isFoliageOverhang && !hasSameCompBelowGap && !isLiftedArchUnderside;
      const cMeanL = cid >= 0 ? intrinsic.compMeanLum[cid] : 0;
      const cStdLBasal = cid >= 0 ? compStdLum[cid] : 0;
      const isHollowOpening =
        !thinOutline[i] &&
        ((curvedVolC >= 0.35 &&
          luminance[i] < Math.min(0.24, Math.max(0.11, cMeanL - 1.05 * cStdLBasal))) ||
          (cMeanL > 0.25 && luminance[i] < 0.035));
      if (
        hasTrueGroundSupport(x, y, i, cid) &&
        fullSpanY >= 6 &&
        validWallBase &&
        structuralBarrier[i] === 0 &&
        !isHollowOpening &&
        vis > 0.15
      ) {
        const cMidX = cid >= 0 ? (compMinX[cid] + compMaxX[cid]) * 0.5 : width * 0.5;
        const halfW = cid >= 0 ? Math.max(1, (compMaxX[cid] - compMinX[cid]) * 0.5) : width * 0.5;
        const windSide = Math.max(-0.4, Math.min(0.6, ((x - cMidX) / halfW) * -wx));
        const heightFactor = Math.max(0, Math.min(1, (fullSpanY - 8) / 40));
        const rawDriftH = isWindMode
          ? 0.9 + 1.0 * heightFactor + 0.9 * (0.5 + 0.5 * wave) + 0.8 * Math.max(0, windSide)
          : 0.25 + 0.45 * heightFactor + 0.55 * (0.5 + 0.5 * wave) + 0.35 * Math.max(0, windSide);
        const driftH = isWindMode
          ? Math.min(rawDriftH, Math.max(1.1, Math.min(2.6, fullSpanY * 0.24)))
          : Math.min(rawDriftH, Math.max(0.65, Math.min(1.25, fullSpanY * 0.14)));
        if (baseDist <= driftH) {
          isBasalDrift[i] = 1;
          pBasal = isWindMode
            ? Math.max(0.28, 1.0 - baseDist / Math.max(1.4, driftH + 0.8)) * Math.max(0.55, vis)
            : Math.max(0.20, 0.82 - baseDist / Math.max(1.0, driftH + 0.45)) * Math.max(0.50, vis);
        }
      }

      if (!canAcceptPixel(i)) {
        if (pBasal > 0) {
          pRaw[i] = Math.min(1.0, pBasal * (0.94 + 0.12 * affinity[i]));
        }
        continue;
      }

      // Seam-bounded projecting shelf / slanted eave
      if (seamShelf[i] === 1) {
        const maxShelfD = Math.max(4.0, (4.5 + 7.5 * roofSlopeDepth) * (0.85 + 0.25 * tierSensitivity));
        const pShelf = Math.max(0.22, 1.0 - skyDist[i] / maxShelfD) * Math.max(0.65, vis);
        pRaw[i] = Math.min(1.0, pShelf);
        continue;
      }

      const ny = smoothNy[i];
      const nx = smoothNx[i];
      const rawLocalSpan = isNarrowSupportStem[i]
        ? smoothSpanY[i]
        : Math.min(smoothSpanY[i], crownSpanY);
      const effectiveSpan =
        !isNarrowSupportStem[i] &&
        foliageC < 0.4 &&
        contourRise[i] < 4 &&
        topRun[i] <= 24
          ? Math.max(rawLocalSpan, Math.min(crownSpanY * 0.72, 64))
          : rawLocalSpan;
      const span = Math.max(8, Math.min(140, effectiveSpan));
      const cStdL = cid >= 0 ? compStdLum[cid] : 0;
      const isTexturedComp = cStdL >= 0.036;

      const windBias =
        windSideSign !== 0
          ? Math.max(-0.16, Math.min(0.26, windNormalAt(intrinsic, i, windSideSign) * 0.58 * dirFocus))
          : 0;

      // (b) Unified Gravity-Supported Top Pillow (`P_top`)
      let pTop = 0;
      classifyPropFacet(layer, intrinsic, i, y, cid, false, facet);
      const foliage = facet.foliage;
      const apexTaper = facet.apexTaper;
      const curvedVol = facet.curvedVol;
      const isPrismTop = facet.isPrismTop;
      const distinctLower = facet.distinctLower;
      const topNy = facet.topNy;

      const minTopNy = Math.min(
        lerp(-0.06, -0.54, curvedVol),
        facet.inContinuousUpperFacet ? -0.22 : -0.06,
      );
      const exposedThinShelf =
        incidentOcclusion[i] < 0.35 &&
        thinOutline[i] === 1 &&
        y > 0 &&
        !foreground[i - width] &&
        y + 1 < height &&
        !foreground[i + width];
      if (exposedThinShelf) {
        pTop = 0.92 * vis;
      }
      if (
        !exposedThinShelf &&
        !isNarrowSupportStem[i] &&
        !facet.isDarkRecessedOpening &&
        skyDist[i] < 64 &&
        topNy >= minTopNy
      ) {
        const upAlign = nx * dirInX + topNy * dirInY;

        let maxTopDepth: number;
        if (isPrismTop) {
          maxTopDepth = Math.max(5.5, (4.0 + span * 0.48) * slopeScale + 1.0 * wave);
        } else if (facet.isFoliageCrease) {
          maxTopDepth = 0;
        } else if (facet.inSlopedWedge) {
          // ONE unified continuous sloped-surface depth formula (no 5-way binary switch!)
          const effectiveRise = facet.inContinuousUpperFacet
            ? Math.max(contourRise[i], compUpperFacetH[cid])
            : contourRise[i];
          const baseSlopeDepth = Math.min(15, 3.8 + effectiveRise * 0.36);
          const distinctRoofDepth = Math.min(48, 4.2 + effectiveRise * 1.02);
          const curvedDomeDepth = Math.min(56, 8.0 + effectiveRise * 1.45);
          const nonFoliageDepth = Math.max(
            lerp(baseSlopeDepth, curvedDomeDepth, curvedVol),
            distinctLower ? distinctRoofDepth : 0,
          );
          const foliageDepth = lerp(Math.min(3.6, 1.8 + effectiveRise * 0.05), 1.55, apexTaper);
          const riseDepth = lerp(nonFoliageDepth, foliageDepth, foliage);

          const archBoost = distinctLower ? 1.0 + gableArchSlope * 0.65 * contourSideFrac[i] : 1.0;
          const rawReposeTaper =
            !distinctLower && contourRise[i] >= 8
              ? Math.max(0.28, Math.min(1.0, (topNy + 0.04) / 0.38))
              : 1.0;
          const domeReposeTaper = lerp(rawReposeTaper, 1.0, Math.max(curvedVol, foliage));
          const alignScale = lerp(
            0.66 + 0.56 * Math.max(0, Math.min(1.0, (upAlign + 0.16) / 0.70)),
            0.86 + 0.32 * Math.max(0, Math.min(1.0, (upAlign + 0.35) / 0.85)),
            curvedVol,
          );
          const minRimFloor = lerp(
            1.4 + 2.4 * roofSlopeDepth,
            lerp(1.2 + 1.0 * roofSlopeDepth, 0.9 + 0.55 * roofSlopeDepth, apexTaper),
            foliage,
          );
          const waveAmp = lerp(1.1, 0.45, apexTaper);
          maxTopDepth = Math.max(
            minRimFloor,
            riseDepth * slopeScale * archBoost * domeReposeTaper * alignScale * (1.0 + windBias) +
              waveAmp * wave,
          );
          if (apexTaper > 0.3) {
            maxTopDepth = lerp(maxTopDepth, Math.min(1.6, maxTopDepth), apexTaper);
          }
        } else if (facet.crossedIntoLowerFacade || facet.curvedDomeCutoff) {
          maxTopDepth = 0;
        } else {
          const upFavor = 0.58 + 0.72 * Math.min(0.85, Math.max(0, topNy));
          const domeTaper =
            dropFromApexMap[i] > 0
              ? Math.max(0.45, 1.0 - dropFromApexMap[i] / Math.max(10, span * 0.45))
              : 1.0;
          const capFactor = lerp(0.22, 0.05, foliage);
          const baseCap = lerp(2.5 + Math.min(24, span * capFactor), 1.4, foliage);
          const minCap = lerp(3.2, 1.8, foliage);
          // Sheer flat-topped vertical wall repose limit:
          // - Textureless flat cards (`cStdL < 0.01`) cap tightly near the top edge.
          // - Flat-topped vertical facades without silhouette slope cap cleanly above interior wall bands.
          const isFlatTopNonSloped =
            foliage < 0.35 &&
            !distinctLower &&
            contourRise[i] < 4 &&
            topRun[i] > 6;
          const flatReposeCap = isFlatTopNonSloped
            ? cStdL < 0.015
              ? Math.max(4.0, 8.2 * slopeScale)
              : Math.max(4.5, 10.0 * slopeScale)
            : 999;
          maxTopDepth = Math.min(
            flatReposeCap,
            Math.max(
              minCap,
              baseCap * slopeScale * upFavor * domeTaper * (1.0 + windBias * 0.6) + 0.7 * wave,
            ),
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

      // Outer sky-facing leaf/bough tips on foliated crowns
      if (foliage >= 0.35 && !isNarrowSupportStem[i] && topRun[i] >= 1 && topRun[i] <= 3 && botRun[i] >= 1) {
        const cMinYLocal = cid >= 0 ? compMinY[cid] : 0;
        const relYLocal = (y - cMinYLocal) / Math.max(1, crownSpanY);
        const nearSpireTip = apexTaper * (relYLocal < 0.24 ? 1.0 : 0.0);
        const tipDepth = lerp(
          Math.max(2.0, (2.0 + 1.2 * roofSlopeDepth) * (1.0 + windBias * 0.42) + 0.35 * wave),
          Math.max(1.2, (1.2 + 0.6 * roofSlopeDepth) * (1.0 + windBias * 0.35)),
          nearSpireTip,
        );
        if (topRun[i] <= tipDepth) {
          const pOuterTip =
            Math.max(0.28, 1.0 - (topRun[i] - 0.5) / Math.max(1.3, tipDepth + 0.4)) *
            (0.82 + 0.18 * roofSlopeDepth) *
            foliage *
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
            (foliage >= 0.35 && botRun[i] >= 1 && tierRunMap[i] <= 3.0) ||
            (foliage < 0.35 && tierRunMap[i] <= 4.0 && ny >= -0.28 && botRun[i] >= 4))
        ) {
          const archTierD = Math.max(
            2.2,
            (2.2 + 5.8 * tierSensitivity) *
              (0.62 + 0.72 * roofSlopeDepth) *
              (1.0 + windBias * 0.85) +
              0.8 * wave,
          );
          const foliageTierD = Math.max(
            0.7,
            (lerp(0.3, 0.4, apexTaper) + lerp(2.6, 3.0, apexTaper) * tierSensitivity) *
              (lerp(0.72, 0.78, apexTaper) + lerp(0.38, 0.30, apexTaper) * roofSlopeDepth) *
              (1.0 + windBias * lerp(0.55, 0.45, apexTaper)) +
              0.35 * wave,
          );
          const maxTierD = lerp(archTierD, foliageTierD, foliage);
          if (tierRunMap[i] <= maxTierD) {
            const isDeepInteriorLobe = foliage >= 0.35 && layer.silhouetteDistance[i] > 4.5;
            const sensRamp = Math.max(0, Math.min(1, (tierSensitivity - 0.18) / 0.54));
            const tierGain = isDeepInteriorLobe
              ? (0.08 + 0.94 * sensRamp) * foliage
              : lerp(0.78 + 0.22 * tierSensitivity, 0.45 + 0.58 * tierSensitivity, foliage);
            pTier =
              Math.max(0, 1.0 - tierRunMap[i] / Math.max(1.1, maxTierD)) *
              tierGain *
              vis;
          }
        }
        if (foliage >= 0.35 && botRun[i] >= 1 && crownSpanY >= 24 && !(ny < -0.15 && silNormalY[i] < -0.20)) {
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
            apexTaper >= 0.4 &&
            luminance[i] >= 0.24 &&
            (rawStepUp >= 0.055 ||
              (hasInternalOutlineAbove && luminance[i] >= 0.28) ||
              (layer.collisionLedge[i] === 1 && luminance[i] >= 0.26));
          const isLocalBoughTop =
            isShadedSideBoughLedge ||
            hasInternalOutlineAbove ||
            layer.collisionLedge[i] === 1 ||
            lumStepUp >= 0.036 - 0.018 * tierSensitivity ||
            (apexTaper < 0.6 &&
              layer.paintedLightSignal[i] >= 0.044 - 0.014 * tierSensitivity &&
              layer.curvature[i] >= 0.035 &&
              rowCelRank[i] >= 0.72 - 0.18 * tierSensitivity);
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
            const isDeepInterior = layer.silhouetteDistance[i] > 4.5;
            const sensRamp = Math.max(0, Math.min(1, (tierSensitivity - 0.18) / 0.54));
            const sensCurve = isDeepInterior
              ? 0.08 + 0.96 * sensRamp
              : 0.45 + 0.60 * tierSensitivity;
            const cTier =
              (0.50 + 0.46 * stepStrength) *
              sensCurve *
              foliage *
              (0.84 + 0.24 * roofSlopeDepth) *
              (1.0 + windBias * 0.45) *
              vis;
            if (cTier > pTier) pTier = cTier;
          }
        }
      }

      // (d) Diffuse-Aware Windward Shoulder & High-Wind Blizzard Clinging (`P_wind`)
      let pWind = 0;
      if (
        apexTaper < 0.6 &&
        horizWind > 0.05 &&
        windSideSign !== 0 &&
        sideCling > 0.01 &&
        windDist[i] < 22 &&
        !windEaveSheltered[i] &&
        !isNarrowSupportStem[i]
      ) {
        const windN = windNormalAt(intrinsic, i, windSideSign);
        if (
          windN >= 0.16 &&
          isWindwardSideSurface(layer, intrinsic, y, i, windN, dirInX, dirInY) &&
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
              pWind =
                radialFalloff *
                patchGate *
                (0.55 + 0.45 * effectiveFlankDrive) *
                (1.0 - apexTaper) *
                vis;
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

  return { pRaw, pIsWindCling };
}
