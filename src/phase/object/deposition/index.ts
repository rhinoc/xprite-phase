import {
  PhaseMaskHint,
  PropPhaseMode,
  SceneProjection,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../../../base/types/index.js";
import { resolveIncidentSnowSlope } from "../../../coupling/wind.js";
import { evaluateGeometricAffinity } from "../../shared/affinity.js";
import type { PropCanopySurfaceIntrinsic } from "../surface/index.js";
import {
  computeSkyGeodesicDistance,
  computeWindFlankDistance,
  type DepositionWindParams,
} from "./geodesic-fields.js";
import {
  computeIncidentVisibilityField,
  computeSkyVisibility,
  macroWave,
  writeDirectArrival,
  type IncidentVisibilityField,
} from "./incident-visibility.js";
import { computeDepositionPotentials } from "./potentials.js";
import { regularizeAndRankDeposition } from "./regularize.js";

export {
  computeIncidentVisibilityField,
  computeSkyVisibility,
  macroWave,
  writeDirectArrival,
  type IncidentVisibilityField,
};

/**
 * Mode E: Unified Diffuse + Directional Gravity Settling & 2.5D Continuous Geodesic Field
 * (`TopBlanket` for WinterSnow/VolcanicAsh, `AeolianDrift` for DesertSand).
 */
export function bakeTopBlanketOrAeolianDeposition(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  independentSprites: boolean,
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
  const { width, height, foreground, thinOutline, phaseMask } = layer;
  const { compMap, compHasInterior, compApexTaper, structuralBarrier } = intrinsic;
  const sideCling = preset.surface?.sideCling ?? 0.32;
  const propMode = preset.operators?.propMode ?? PropPhaseMode.TopBlanket;

  const affinity = evaluateGeometricAffinity(layer, coupling, preset, windAngleDeg);
  const isWindMode = propMode === PropPhaseMode.AeolianDrift;

  const rawSlopeX = isWindMode
    ? ((0.72 + 0.55 * effWindStrength) * wx) / Math.max(0.28, 0.55 + 0.35 * wy)
    : resolveIncidentSnowSlope(windAngleDeg, effWindStrength);
  const inLen = Math.hypot(rawSlopeX, 1.0) || 1;
  const wind: DepositionWindParams = {
    dirInX: rawSlopeX / inLen,
    dirInY: 1.0 / inLen,
    horizWind: Math.min(1.0, Math.abs(rawSlopeX) / 1.05),
    windSideSign: rawSlopeX < -1e-4 ? -1 : rawSlopeX > 1e-4 ? 1 : 0,
    dirFocus: Math.min(1.0, Math.abs(rawSlopeX) / 1.05) * (1.0 - 0.52 * effScatter),
    sideCling,
  };

  // Pass 1: Angular-quadrature diffuse sky visibility + O(W * H) air-pocket shadow field
  const topDown = coupling.projection === SceneProjection.TopDown;
  const skyVis = computeSkyVisibility(
    layer,
    incidentOcclusion,
    rawSlopeX,
    effScatter,
    {
      objects: topDown || independentSprites ? intrinsic : undefined,
      topDown,
    },
  );
  const selfOccSlopeX = rawSlopeX * (1.0 - 0.55 * effScatter);
  const { selfOcc: sameCompSelfOcc, airShadowComp } = computeIncidentVisibilityField(
    layer,
    intrinsic,
    incidentOcclusion,
    selfOccSlopeX,
    false,
  );

  const isExposedThinShelf = (i: number): boolean => {
    if (!thinOutline[i]) return false;
    const y = (i / width) | 0;
    return y > 0 && !foreground[i - width] && y + 1 < height && !foreground[i + width];
  };

  const canAcceptPixel = (i: number): boolean => {
    if (!foreground[i]) return false;
    if (phaseMask && phaseMask[i] === PhaseMaskHint.Exclude) return false;
    if (structuralBarrier[i] === 1) return false;
    const cid = compMap[i];
    if (thinOutline[i] && (cid < 0 || compHasInterior[cid]) && !isExposedThinShelf(i)) return false;
    if (cid >= 0 && compApexTaper[cid] > 0.5) {
      return incidentOcclusion[i] < 0.5;
    }
    if (skyVis[i] <= 0.01) return false;
    return true;
  };

  // Pass 2: Geodesic Sky-Distance
  const skyDist = computeSkyGeodesicDistance(
    layer,
    intrinsic,
    incidentOcclusion,
    airShadowComp,
    canAcceptPixel,
    wind,
    skyVis,
  );

  // Pass 3: Windward Flank Clinging Distance
  const { windDist, windEaveSheltered } = computeWindFlankDistance(
    layer,
    intrinsic,
    incidentOcclusion,
    airShadowComp,
    canAcceptPixel,
    hasTrueGroundSupport,
    wind,
  );

  // Pass 4: Combine Potentials (P_top + P_tier + P_wind + P_basal)
  const { pRaw, pIsWindCling } = computeDepositionPotentials(
    layer,
    intrinsic,
    incidentOcclusion,
    skyVis,
    affinity,
    preset,
    isWindMode,
    wx,
    wind,
    skyDist,
    windDist,
    windEaveSheltered,
    canAcceptPixel,
    hasTrueGroundSupport,
    isBasalDrift,
    salt,
  );

  // Passes 5-7: Smooth, regularize morphology, and rank arrival
  regularizeAndRankDeposition(
    layer,
    intrinsic,
    incidentOcclusion,
    sameCompSelfOcc,
    skyVis,
    pRaw,
    pIsWindCling,
    isBasalDrift,
    canAcceptPixel,
    wind,
    useMorphology,
    stageMap,
    continuousRank,
    salt,
  );
}
