import { hashU, smoothValueNoise2D } from "../../base/hash.js";
import {
  GroundPhaseMode,
  WaterPhaseMode,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../../base/types/index.js";
import {
  evaluateGeodesicWavefrontTau,
  evaluatePyrolysisWavefrontBasis,
  evaluatePyrolysisWavefrontTau,
} from "../shared/wavefront.js";

const RAD_PER_DEGREE = Math.PI / 180;

/**
 * Bake phenomenon-specific water phase transitions and 5-tone sub-patterns for `LayerRole.Water`
 * driven purely by declarative `preset.operators.waterMode`:
 * - `StefanFreeze`: Centripetal Stefan shoreline ice freezing with organic spreading frost/snow creep, glare streaks & cracks
 * - `FloatingLitter`: Liquid water with discrete floating petal rafts / drifting autumn leaves near shores & eddies
 * - `RainRipples`: Dark reflective water with animated raindrop impact ripple rings (evaluated per frame)
 * - `ShorelineMat`: Organic shoreline moss & duckweed bank encroaching from the water's edge
 * - `DroughtRecession`: Receding shoreline drought exposing parched mud/salt flats
 * - `MagmaCrust`: Solidifying obsidian basalt crust plates fractured by incandescent orange-gold magma veins
 * - `SynchronizedWavefront`: Continuous 2D spatial wavefront synchronized with ground sweep
 */
export function bakeWaterLayer(
  layer: LayerGBuffer25D,
  coupling: CrossLayerCoupling,
  jitter5: Float32Array,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  salt: number,
  preset: PhasePresetConfig,
  windAngleDeg = 135,
  windStrength = 0.35,
): void {
  const { width, height, foreground } = layer;
  const count = width * height;
  const maxD = Math.max(1.0, coupling.maxShoreDistance);
  const eligibleMask = new Uint8Array(count);
  const scoreMap = new Float32Array(count);
  const ops = preset.operators ?? {};
  const waterMode = ops.waterMode ?? WaterPhaseMode.StefanFreeze;
  const groundMode = ops.groundMode;
  const multiToneLitter = ops.multiToneLitter ?? false;
  const wRad = windAngleDeg * RAD_PER_DEGREE;
  const wx = Math.cos(wRad);
  const wy = Math.sin(wRad);
  const effWind = Math.max(0, Math.min(1, windStrength));
  const sceneScale = Math.max(0.6, Math.min(2.2, Math.sqrt((width * height) / (352 * 256))));

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      if (layer.phaseMask && !layer.phaseMask[i]) continue;
      const shoreD = coupling.shoreDistance[i];

      // 1. FloatingLitter: Discrete floating petals / fallen leaves on liquid water!
      if (waterMode === WaterPhaseMode.FloatingLitter) {
        const cellY = (y / 2) | 0;
        const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
        const cellH = hashU(cellX, cellY, 311 + salt);
        const pixH = hashU(x, y, 337 + salt);
        // Wind-aligned gentle eddy ribbons (strictly windAngle-invariant when effWind === 0!)
        // Keep open mid-pond water calm and sparse (~2-4%) while calm shoreline pockets & tree shadows
        // gather modest floating clusters (~12-18%), balanced with surrounding grass litter density.
        const sx =
          effWind > 0.01
            ? x * (1.0 - 0.35 * effWind * Math.abs(wx)) - y * (0.25 * effWind * wx * wy)
            : x;
        const sy =
          effWind > 0.01
            ? y * (1.0 - 0.35 * effWind * Math.abs(wy)) + x * (0.25 * effWind * wx * wy)
            : y;
        const eddy = smoothValueNoise2D(
          sx / (20.0 * sceneScale),
          sy / (16.0 * sceneScale),
          317 + salt,
        );
        const shorePocket = Math.max(0, 1.0 - shoreD / 6.5);
        const shelterBoost = Math.min(1.0, coupling.shelter[i] * 1.2) * 0.08;
        const density =
          0.012 + shorePocket * shorePocket * 0.13 + Math.max(0, eddy - 0.42) * 0.065 + shelterBoost;
        if (cellH > density || pixH > 0.68) {
          continue;
        }
        const d = Math.max(0.2, (cellH / Math.max(0.04, density)) * maxD * 0.92);
        eligibleMask[i] = 1;
        scoreMap[i] = d;
        continuousRank[i] = Math.max(1, Math.min(240, Math.round((d / maxD) * 240)));
        toneMap[i] = multiToneLitter
          ? cellH < density * 0.35
            ? 2 // Crimson floating maple leaf
            : cellH < density * 0.72
              ? 3 // Orange floating leaf
              : 4 // Golden floating leaf
          : pixH < 0.35
            ? 2
            : cellH < density * 0.65
              ? 3
              : 4;
        continue;
      }

      // 2. SynchronizedWavefront: Continuous 2D Spatial Wavefront across Water (synchronized with Ground wavefront!)
      if (waterMode === WaterPhaseMode.SynchronizedWavefront) {
        const normX = (x / Math.max(1, width - 1)) - 0.5;
        const normY = (y / Math.max(1, height - 1)) - 0.5;
        let clampedTau: number;
        if (groundMode === GroundPhaseMode.GeodesicWavefront) {
          // Radial crystalline petrification front matching bake-ground & bake-prop-canopy
          const { angle } = evaluateGeodesicWavefrontTau({
            normX,
            normY,
            wx,
            wy,
            distScale: 0.85,
            baseOffset: 0.04,
            distWeight: 0.74,
            extraTerm: 0,
            minTau: 0.03,
            maxTau: 0.84,
          });
          const facetWarp = 0.042 * Math.cos(angle * 6.0 + salt * 0.7) + 0.022 * jitter5[i];
          clampedTau = evaluateGeodesicWavefrontTau({
            normX,
            normY,
            wx,
            wy,
            distScale: 0.85,
            baseOffset: 0.04,
            distWeight: 0.74,
            extraTerm: facetWarp,
            minTau: 0.03,
            maxTau: 0.84,
          }).tau;
          const dShore = shoreD + jitter5[i] * 1.4;
          toneMap[i] = dShore < 2.5 ? 3 : dShore < 7.0 ? 2 : 1;
        } else {
          // Wind-sweeping pyrolysis wildfire front completing by tau <= 0.72 so 100% progress fully consumes the scene!
          const { crossSweep } = evaluatePyrolysisWavefrontBasis(normX, normY, wx, wy);
          clampedTau = evaluatePyrolysisWavefrontTau({
            normX,
            normY,
            wx,
            wy,
            extraTerm: 0.028 * Math.sin(crossSweep * 7.5) + 0.016 * jitter5[i],
            minTau: 0.03,
            maxTau: 0.72,
          });
          const dShore = shoreD + jitter5[i] * 1.4;
          const isEmberCinder =
            dShore < 3.5 && hashU(x >> 1, y >> 1, 743 + salt) < 0.24;
          toneMap[i] = isEmberCinder ? 3 : dShore < 3.0 ? 2 : dShore < 8.0 ? 1 : 0;
        }
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.22 ? 1 : clampedTau <= 0.42 ? 2 : clampedTau <= 0.62 ? 3 : 4;
        continue;
      }

      // 3. Centripetal Shoreline SDF Front (StefanFreeze, ShorelineMat, DroughtRecession, MagmaCrust, RainRipples)
      // Use organic multi-scale shore perturbation so contours never look like geometric radar circles!
      const isFreeze = waterMode === WaterPhaseMode.StefanFreeze;
      const lobeNoise = isFreeze
        ? smoothValueNoise2D(x / (13.0 * sceneScale), y / (11.0 * sceneScale), 211 + salt)
        : 0.5;
      const wispNoise = isFreeze
        ? smoothValueNoise2D(x / (5.2 * sceneScale), y / (4.6 * sceneScale), 257 + salt)
        : 0.5;
      const organicWobble = isFreeze
        ? (lobeNoise - 0.5) * 6.8 +
          (wispNoise - 0.5) * 3.6 +
          1.2 * jitter5[i] +
          0.45 * (hashU(x, y, 73 + salt) - 0.5)
        : 1.65 * jitter5[i] +
          0.95 * Math.sin(x * 0.16 + y * 0.12 + salt) +
          0.75 * Math.cos(x * 0.11 - y * 0.18) +
          0.35 * (hashU(x, y, 73 + salt) - 0.5);
      const shoreAnchor = isFreeze ? Math.min(1.0, shoreD / 2.5) : 1.0;
      const d = Math.max(0, shoreD + organicWobble * shoreAnchor);
      eligibleMask[i] = 1;
      scoreMap[i] = d;
      continuousRank[i] = Math.max(
        1,
        Math.min(240, Math.round((d / maxD) * 240)),
      );
    }
  }

  for (let i = 0; i < count; i++) {
    if (!eligibleMask[i]) continue;
    const d = scoreMap[i];
    const ratio = d / maxD;
    stageMap[i] = ratio <= 0.30 ? 1 : ratio <= 0.68 ? 2 : 3;
    if (waterMode === WaterPhaseMode.FloatingLitter) {
      continue;
    }
    if (waterMode === WaterPhaseMode.MagmaCrust) {
      // Crisp 2.5px glowing molten shoreline rim (Tone 3), dark cooled obsidian crust plates (Tone 2 & Tone 0)
      toneMap[i] = d < 2.8 ? 3 : ratio < 0.48 ? 2 : 0;
    } else if (waterMode === WaterPhaseMode.ShorelineMat) {
      // Shoreline moss & duckweed bank encroaching from the water's edge and around rocks/bridge posts
      toneMap[i] = d < 2.4 ? 3 : d < 5.2 ? 2 : 1;
    } else if (waterMode === WaterPhaseMode.DroughtRecession) {
      // Sun-baked cracked mud/salt flat advancing from the shore inward
      toneMap[i] = ratio < 0.28 ? 4 : ratio < 0.62 ? 3 : 2;
    } else {
      // StefanFreeze: organic wind-feathered snow & hoarfrost creep radiating out from shorelines and rocks,
      // transitioning organically into glossy blue ice (strictly windAngle-invariant when windStrength === 0!).
      const x = i % width;
      const y = (i / width) | 0;
      const shoreD = coupling.shoreDistance[i];
      // Elongated wind-drift coordinates ONLY when windStrength > 0 (preserves exact calm angle invariance!)
      const sx =
        effWind > 0.01
          ? x * (1.0 - 0.38 * effWind * Math.abs(wx)) - y * (0.28 * effWind * wx * wy)
          : x;
      const sy =
        effWind > 0.01
          ? y * (1.0 - 0.38 * effWind * Math.abs(wy)) + x * (0.28 * effWind * wx * wy)
          : y;
      // Feathered snow-creep apron around shorelines & WaterProp rocks (organic 6px..24px spreading lobes & wispy frost traces!)
      const macroPlume = smoothValueNoise2D(sx / (16.0 * sceneScale), sy / (13.0 * sceneScale), 401 + salt);
      const midTendril = smoothValueNoise2D(sx / (6.8 * sceneScale), sy / (5.8 * sceneScale), 433 + salt);
      const fineFrost = smoothValueNoise2D(x / (2.5 * sceneScale), y / (2.3 * sceneScale), 467 + salt);
      const speck = hashU(x, y, 491 + salt);

      const plumeReach = (7.5 + 11.5 * macroPlume + 6.5 * midTendril) * sceneScale;
      const tNorm = shoreD / Math.max(2, plumeReach);
      // Crisp inner snow drift + organic spreading white frost tendrils & wispy speckles creeping outward across ice
      const snowCore = tNorm <= 0.42;
      const snowCreep =
        tNorm <= 0.88 &&
        fineFrost * 0.56 + midTendril * 0.24 + speck * 0.20 >= 0.36 + (tNorm - 0.30) * 0.68;
      const frostHalo =
        tNorm <= 1.24 &&
        fineFrost * 0.52 + macroPlume * 0.22 + speck * 0.26 >= 0.32 + (tNorm - 0.55) * 0.64;
      // Subtle wind-swept snow wisps drifting further onto the mid-lake ice sheet
      const midIceWisp =
        ratio < 0.68 && macroPlume > 0.62 && midTendril > 0.54 && fineFrost * 0.7 + speck * 0.3 > 0.54;

      if (snowCore || snowCreep) {
        toneMap[i] = 4; // Crisp spreading white snow drift & frost creep on ice
      } else if (frostHalo || midIceWisp || ratio < 0.16) {
        toneMap[i] = 3; // Feathered hoarfrost / powdery snow outer trace
      } else if (ratio < 0.54) {
        toneMap[i] = 2; // Translucent frosted blue ice
      } else {
        toneMap[i] = 1; // Deep glossy blue ice
      }
    }
  }
}
