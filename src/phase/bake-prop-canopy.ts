import { hashU, smoothValueNoise2D } from "../base/hash.js";
import {
  LayerRole,
  PropPhaseMode,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../base/types.js";
import {
  DEFAULT_WIND_SCATTER,
  DEFAULT_WIND_STRENGTH,
  resolveIncidentSnowSlope,
} from "../coupling/cross-layer.js";
import {
  bakeTopBlanketOrAeolianDeposition,
  computeSameCompOcclusion,
  macroWave,
  traceIncidentRay,
  writeDirectArrival,
  type IncidentRaySample,
} from "./prop-deposition.js";
import {
  analyzePropCanopySurfaceIntrinsic,
  type PropCanopySurfaceIntrinsic,
} from "./prop-surface.js";
import { shadePropOrCanopyTones } from "./prop-tones.js";
import {
  evaluateGeodesicWavefrontTau,
  evaluatePyrolysisWavefrontBasis,
  evaluatePyrolysisWavefrontTau,
} from "./wavefront.js";

export { analyzePropCanopySurfaceIntrinsic, type PropCanopySurfaceIntrinsic };

/**
 * Bake 2.5D phase stages, continuous arrival ranks, and 5-tone shading for ANY `Prop`, `Canopy`, or `WaterProp` layer
 * using unified gravity + wind-driven impingement, exact O(N) shadow-aware visibility, pure 3D geometric primitives
 * (sloped cone/gable/dome, 3D prism top, tiered stepped ledges, windward curved/beveled flanks), and universal
 * morphological pillow regularization — with zero asset-category rules, zero color guesses, and zero sawtooth jitter.
 */
export function bakePropOrCanopyLayer(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  coupling: CrossLayerCoupling,
  incidentOcclusion: Float32Array,
  preset: PhasePresetConfig,
  windAngleDeg: number,
  windStrength: number,
  windScatter: number,
  wx: number,
  wy: number,
  jitter: Float32Array,
  useLayered25D: boolean,
  useMorphology: boolean,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  salt: number,
): void {
  const {
    width,
    height,
    foreground,
    luminance,
    minLuminance,
    luminanceRange,
    thinOutline,
    normalX,
    normalY,
    cavity,
    ledgeRows,
  } = layer;
  const {
    pixL,
    pixA,
    pixB,
    compMap,
    compMinY,
    compMaxY,
    compHasInterior,
    compCelRank,
    rowCelRank,
    topRun,
    botRun,
    smoothSpanY,
    compLedgeRows,
    topBorderFullBleed,
    croppedTopCol,
  } = intrinsic;
  const phaseMask = layer.phaseMask;

  const count = width * height;
  const surface = preset.surface ?? {};
  const roofSlopeDepth = surface.roofSlopeDepth ?? 0.58;
  const ops = preset.operators ?? {};
  const propMode = ops.propMode ?? PropPhaseMode.TopBlanket;
  const isWavefrontPreset =
    propMode === PropPhaseMode.UpwardPetrify ||
    propMode === PropPhaseMode.UpwardPyrolysis;
  const effWindStrength = Math.max(
    0,
    Math.min(1, Number.isFinite(windStrength) ? windStrength : DEFAULT_WIND_STRENGTH),
  );
  const effScatter = Math.max(
    0,
    Math.min(1, Number.isFinite(windScatter) ? windScatter : DEFAULT_WIND_SCATTER),
  );

  const isBasalDrift = new Uint8Array(count);

  const hasTrueGroundSupport = (x: number, y: number, i: number, cid: number): boolean => {
    if (layer.grounded === false) return false;
    if (coupling.waterMask[i]) return false;
    if (layer.grounded === true) {
      return (
        coupling.groundMask[i] === 1 ||
        (y + 1 < height && coupling.groundMask[i + width] === 1 && !coupling.waterMask[i + width]) ||
        (y + 2 < height && coupling.groundMask[i + width * 2] === 1 && !coupling.waterMask[i + width * 2])
      );
    }
    const baseY = cid >= 0 ? compMaxY[cid] : y;
    if (y < baseY - 4) return false;
    for (let gy = Math.max(0, baseY - 1); gy <= Math.min(height - 1, baseY + 2); gy++) {
      if (coupling.groundSupportEdge[gy * width + x] === 1) return true;
    }
    return false;
  };

  if (!useLayered25D) {
    // Legacy 1D scan baseline (when caller explicitly disables 2.5D coupling for A/B ablation)
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const relLum = (luminance[i] - minLuminance) / luminanceRange;
        const dj = ledgeRows[i] + 0.6 * jitter[i];
        if (dj < 3.2 && luminance[i] > 0.28 && !(dj < 0.5 && relLum < 0.15)) {
          const tau =
            0.12 +
            0.35 * (dj / 3.2) +
            0.22 * (1.0 - luminance[i]) +
            0.15 * hashU(x, y, 62 + salt);
          writeDirectArrival(i, tau, stageMap, continuousRank);
        }
      }
    }
  } else if (isWavefrontPreset) {
    // Mode A: Component-Anchored Upward Petrification & Wind-Driven Pyrolysis Wavefront
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const cid = compMap[i];
        const localSpanY = Math.max(
          12,
          cid >= 0 ? compMaxY[cid] - compMinY[cid] + 1 : smoothSpanY[i],
        );
        const distFromBase = Math.max(
          0,
          cid >= 0 ? compMaxY[cid] - y : botRun[i] - 1,
        );
        const baseY = Math.min(height - 1, y + distFromBase);
        const normX = x / Math.max(1, width - 1) - 0.5;
        const normBaseY = baseY / Math.max(1, height - 1) - 0.5;

        let clampedTau: number;
        if (propMode === PropPhaseMode.UpwardPetrify) {
          const heightFrac = Math.min(1.0, distFromBase / localSpanY);
          const crackWave =
            0.032 * Math.sin(x * 0.28 + y * 0.11 + salt) +
            0.020 * Math.cos(x * 0.17 - y * 0.23) +
            0.022 * jitter[i];
          clampedTau = evaluateGeodesicWavefrontTau({
            normX,
            normY: normBaseY,
            wx,
            wy,
            distScale: 0.95,
            baseOffset: 0.06,
            distWeight: 0.16,
            extraTerm: 0.68 * heightFrac + crackWave,
            minTau: 0.04,
            maxTau: 0.94,
          }).tau;
        } else {
          const { crossSweep } = evaluatePyrolysisWavefrontBasis(normX, normBaseY, wx, wy);
          const waveWarp = 0.028 * Math.sin(crossSweep * 7.5) + 0.016 * jitter[i];
          const climbDelay = Math.min(0.10, (distFromBase / Math.max(16, localSpanY)) * 0.10);
          const outerEdgeBonus =
            Math.max(0, 1.0 - layer.silhouetteDistance[i] / 5.0) * 0.04;
          clampedTau = evaluatePyrolysisWavefrontTau({
            normX,
            normY: normBaseY,
            wx,
            wy,
            extraTerm: climbDelay - outerEdgeBonus + waveWarp,
            minTau: 0.03,
            maxTau: 0.80,
          });
        }
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.22 ? 1 : clampedTau <= 0.42 ? 2 : clampedTau <= 0.62 ? 3 : 4;
      }
    }
  } else if (propMode === PropPhaseMode.FresnelWetSheen) {
    // Mode B: Wet Porous Surfaces & Fresnel Specular Glints (Jensen et al. 1999)
    const ray: IncidentRaySample = { visibility: 1, depthToAir: 0, hitCameraTop: false, barriers: 0 };
    const rawRx = resolveIncidentSnowSlope(windAngleDeg, effWindStrength);
    const rawRy = -1.0;
    const rLen = Math.hypot(rawRx, rawRy) || 1;
    const rx = rawRx / rLen;
    const ry = rawRy / rLen;
    const maxRay = Math.min(56, Math.max(24, Math.round(height * 0.30)));

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const cid = compMap[i];
        if (thinOutline[i] && (cid < 0 || compHasInterior[cid])) continue;
        traceIncidentRay(
          x,
          y,
          i,
          rx,
          ry,
          maxRay,
          width,
          height,
          foreground,
          compMap,
          thinOutline,
          normalY,
          pixL,
          pixA,
          pixB,
          topRun,
          topBorderFullBleed,
          croppedTopCol,
          incidentOcclusion,
          ray,
        );
        const distFromBase = Math.max(0, botRun[i] - 1);
        const isWetSpecularRim =
          ray.visibility > 0.30 &&
          !ray.hitCameraTop &&
          (topRun[i] <= 2 || (compLedgeRows[i] <= 1.2 && normalY[i] >= 0.16)) &&
          normalY[i] >= 0.10;
        const isRisingDamp =
          layer.role !== LayerRole.Canopy &&
          hasTrueGroundSupport(x, y, i, cid) &&
          distFromBase <= 2;
        if (isWetSpecularRim || isRisingDamp) {
          if (isRisingDamp && !isWetSpecularRim) isBasalDrift[i] = 1;
          const tau = isWetSpecularRim
            ? 0.18 + 0.42 * Math.min(1.0, compLedgeRows[i] / 1.5)
            : 0.48 + 0.14 * distFromBase;
          writeDirectArrival(i, tau, stageMap, continuousRank);
        }
      }
    }
  } else if (propMode === PropPhaseMode.FoliarSenescence) {
    // Mode C: FoliarSenescence (AutumnGolden / SpringSakura)
    const rawInX = resolveIncidentSnowSlope(windAngleDeg, effWindStrength);
    const rawInY = 1.0;
    const inLen = Math.hypot(rawInX, rawInY) || 1;
    const dirInX = rawInX / inLen;
    const dirInY = rawInY / inLen;
    const rx = dirInX;
    const ry = -dirInY;
    const maxRay = Math.min(80, Math.max(28, Math.round(height * 0.38)));
    const { selfOcc } = computeSameCompOcclusion(
      width,
      height,
      foreground,
      compMap,
      dirInX / Math.max(0.2, dirInY),
    );
    const ray: IncidentRaySample = { visibility: 1, depthToAir: 0, hitCameraTop: false, barriers: 0 };

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const cid = compMap[i];
        const isInteriorSolid = !thinOutline[i] || (cid >= 0 && !compHasInterior[cid]);
        if (!isInteriorSolid) continue;

        if (layer.role === LayerRole.Canopy) {
          const cMinY = cid >= 0 ? compMinY[cid] : 0;
          const cSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - cMinY + 1) : height;
          const relY = Math.max(0, Math.min(1, (y - cMinY) / cSpanY));
          const blendedCel = 0.65 * compCelRank[i] + 0.35 * rowCelRank[i];
          const tuftWave = macroWave(x, y, salt);
          const driftJ = (jitter[i] + 1.0) * 0.5;
          const tau =
            0.08 +
            0.24 * relY +
            0.28 * (1.0 - blendedCel) +
            0.12 * Math.min(1.0, compLedgeRows[i] / 18.0) +
            0.12 * (0.5 - 0.5 * tuftWave) +
            0.06 * driftJ;
          writeDirectArrival(i, tau, stageMap, continuousRank);
        } else {
          traceIncidentRay(
            x,
            y,
            i,
            rx,
            ry,
            maxRay,
            width,
            height,
            foreground,
            compMap,
            thinOutline,
            normalY,
            pixL,
            pixA,
            pixB,
            topRun,
            topBorderFullBleed,
            croppedTopCol,
            incidentOcclusion,
            ray,
          );
          if (selfOcc[i]) ray.visibility = 0;
          const upAlign = normalX[i] * dirInX + normalY[i] * dirInY;
          if (ray.visibility > 0.35 && !ray.hitCameraTop && ray.barriers === 0 && upAlign >= 0.12) {
            const cellY = (y / 2) | 0;
            const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
            const cellH = hashU(cellX, cellY, 401 + salt);
            const pixH = hashU(x, y, 409 + salt);
            if (cellH < 0.20 && pixH < 0.72) {
              const tau = 0.18 + 0.62 * (cellH / 0.20);
              writeDirectArrival(i, tau, stageMap, continuousRank);
            }
          }
        }
      }
    }
  } else if (propMode === PropPhaseMode.EpiphyticMoss) {
    // Mode D: EpiphyticMoss (cavity + damp upper/tiered colonization)
    const rawInX = resolveIncidentSnowSlope(windAngleDeg, effWindStrength);
    const rawInY = 1.0;
    const inLen = Math.hypot(rawInX, rawInY) || 1;
    const dirInX = rawInX / inLen;
    const dirInY = rawInY / inLen;
    const rx = dirInX;
    const ry = -dirInY;
    const maxRay = Math.min(80, Math.max(28, Math.round(height * 0.38)));
    const { selfOcc } = computeSameCompOcclusion(
      width,
      height,
      foreground,
      compMap,
      dirInX / Math.max(0.2, dirInY),
    );
    const ray: IncidentRaySample = { visibility: 1, depthToAir: 0, hitCameraTop: false, barriers: 0 };
    const minUpAlign = Math.max(0.04, 0.115 - 0.08 * (roofSlopeDepth - 0.54));
    const rawEligible = new Uint8Array(count);
    const rawTau = new Float32Array(count).fill(1.0);

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const cid = compMap[i];
        const isInteriorSolid = !thinOutline[i] || (cid >= 0 && !compHasInterior[cid]);
        if (!isInteriorSolid) continue;

        traceIncidentRay(
          x,
          y,
          i,
          rx,
          ry,
          maxRay,
          width,
          height,
          foreground,
          compMap,
          thinOutline,
          normalY,
          pixL,
          pixA,
          pixB,
          topRun,
          topBorderFullBleed,
          croppedTopCol,
          incidentOcclusion,
          ray,
        );
        if (selfOcc[i]) ray.visibility = 0;

        const driftJ = (jitter[i] + 1.0) * 0.5;
        const tuftWave = smoothValueNoise2D(x / 18, y / 16, 173 + salt) * 2.0 - 1.0;
        const microClump = smoothValueNoise2D(x / 6.0, y / 5.5, 313 + salt);
        const cSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - compMinY[cid] + 1) : height;

        if (hasTrueGroundSupport(x, y, i, cid) && cSpanY >= 16 && ray.visibility > 0.20) {
          const driftH = 2.8 + 2.4 * driftJ;
          if (botRun[i] <= driftH) {
            isBasalDrift[i] = 1;
            rawEligible[i] = 1;
            rawTau[i] = 0.28 + 0.34 * (botRun[i] / Math.max(1, driftH)) + 0.08 * driftJ;
            continue;
          }
        }

        const upAlign = normalX[i] * dirInX + normalY[i] * dirInY;
        const cavityScore = cavity[i] + 0.22 * (1.0 - ray.visibility) + 0.14 * tuftWave;
        const dampTop =
          ray.visibility > 0.25 &&
          !ray.hitCameraTop &&
          ray.barriers === 0 &&
          upAlign >= minUpAlign &&
          ray.depthToAir <= 3.5 + Math.min(28, smoothSpanY[i]) * 0.18 * (0.6 + roofSlopeDepth);
        const creviceColony = cavityScore >= 0.34 && normalY[i] >= -0.15;
        if (dampTop || creviceColony) {
          rawEligible[i] = 1;
          rawTau[i] = dampTop
            ? 0.16 + 0.44 * Math.min(1, ray.depthToAir / 12) + 0.12 * (1 - microClump)
            : 0.22 + 0.52 * Math.max(0, 1 - cavityScore) + 0.10 * driftJ;
        }
      }
    }

    const closedEligible = rawEligible.slice();
    const closedTau = rawTau.slice();
    if (useMorphology) {
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const i = row + x;
          if (rawEligible[i] || !foreground[i]) continue;
          if (phaseMask && !phaseMask[i]) continue;
          if (incidentOcclusion[i] >= 0.5 || selfOcc[i]) continue;
          const cid = compMap[i];
          if (thinOutline[i] && (cid < 0 || compHasInterior[cid])) continue;
          const nL = rawEligible[i - 1] && compMap[i - 1] === cid;
          const nR = rawEligible[i + 1] && compMap[i + 1] === cid;
          const nU = rawEligible[i - width] && compMap[i - width] === cid;
          const nD = rawEligible[i + width] && compMap[i + width] === cid;
          if ((nL && nR && (nU || nD)) || (nU && nD && (nL || nR))) {
            let sumT = 0;
            let cntT = 0;
            if (nL) { sumT += rawTau[i - 1]; cntT++; }
            if (nR) { sumT += rawTau[i + 1]; cntT++; }
            if (nU) { sumT += rawTau[i - width]; cntT++; }
            if (nD) { sumT += rawTau[i + width]; cntT++; }
            closedEligible[i] = 1;
            closedTau[i] = cntT > 0 ? sumT / cntT : 0.4;
          }
        }
      }
    }
    for (let i = 0; i < count; i++) {
      if (closedEligible[i]) {
        writeDirectArrival(i, closedTau[i], stageMap, continuousRank);
      }
    }
  } else {
    // Mode E: Unified Diffuse + Directional Gravity Settling & 2.5D Geometric Primitives
    bakeTopBlanketOrAeolianDeposition(
      layer,
      intrinsic,
      coupling,
      incidentOcclusion,
      preset,
      windAngleDeg,
      effWindStrength,
      effScatter,
      wx,
      wy,
      useMorphology,
      hasTrueGroundSupport,
      isBasalDrift,
      stageMap,
      continuousRank,
      salt,
    );
  }

  // Pass 8: Unified 5-Tone 2.5D Pixel-Art Cel & Sculpted Pillow Shading
  shadePropOrCanopyTones(
    layer,
    intrinsic,
    preset,
    useLayered25D,
    isBasalDrift,
    stageMap,
    toneMap,
    salt,
  );
}
