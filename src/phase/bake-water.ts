import { hashU } from "../base/hash.js";
import {
  WaterPhaseMode,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../base/types.js";
import { assignQuantileStages } from "./quantile.js";

/**
 * Bake phenomenon-specific water phase transitions and 5-tone sub-patterns for `LayerRole.Water`
 * driven purely by declarative `preset.operators.waterMode`:
 * - `StefanFreeze`: Centripetal Stefan shoreline ice freezing with glare streaks & branching cracks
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
): void {
  const { width, height, foreground } = layer;
  const count = width * height;
  const maxD = Math.max(1.0, coupling.maxShoreDistance);
  const eligibleMask = new Uint8Array(count);
  const scoreMap = new Float32Array(count);
  const ops = preset.operators ?? {};
  const waterMode = ops.waterMode ?? WaterPhaseMode.StefanFreeze;
  const multiToneLitter = ops.multiToneLitter ?? false;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const shoreD = coupling.shoreDistance[i];

      // 1. FloatingLitter: Discrete floating petals / fallen leaves on liquid water!
      if (waterMode === WaterPhaseMode.FloatingLitter) {
        const cellY = (y / 2) | 0;
        const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
        const cellH = hashU(cellX, cellY, 311 + salt);
        const pixH = hashU(x, y, 337 + salt);
        // Floating petals/leaves hug the calm shoreline (shoreD < 8) and form gentle wind-driven ribbons
        const ribbon = 0.5 + 0.5 * Math.sin(x * 0.14 - y * 0.22 + jitter5[i] * 1.6);
        const shoreBoost = Math.max(0, 1.0 - shoreD / 9.5) * 0.42;
        const density = 0.08 + shoreBoost + 0.16 * ribbon;
        if (cellH > density || pixH > 0.76) {
          continue;
        }
        const d = Math.max(0.2, (cellH / Math.max(0.08, density)) * maxD * 0.92);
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
        const alongSweep = normX * 0.7071 + normY * 0.7071 + 0.5;
        const crossSweep = -normX * 0.7071 + normY * 0.7071;
        const clampedTau = Math.max(
          0.04,
          Math.min(
            0.96,
            0.08 + 0.82 * alongSweep + 0.032 * Math.sin(crossSweep * 7.5) + 0.018 * jitter5[i],
          ),
        );
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.26 ? 1 : clampedTau <= 0.50 ? 2 : clampedTau <= 0.74 ? 3 : 4;
        toneMap[i] = shoreD < 3.0 ? 2 : shoreD < 8.0 ? 1 : 0;
        continue;
      }

      // 3. Centripetal Shoreline SDF Front (StefanFreeze, ShorelineMat, DroughtRecession, MagmaCrust, RainRipples)
      // Use organic multi-scale shore perturbation so contours never look like geometric radar circles!
      const organicWobble =
        1.65 * jitter5[i] +
        0.95 * Math.sin(x * 0.16 + y * 0.12 + salt) +
        0.75 * Math.cos(x * 0.11 - y * 0.18) +
        0.35 * (hashU(x, y, 73 + salt) - 0.5);
      const d = Math.max(0, shoreD + organicWobble);
      eligibleMask[i] = 1;
      scoreMap[i] = d;
      continuousRank[i] = Math.max(
        1,
        Math.min(240, Math.round((d / maxD) * 240)),
      );
    }
  }

  assignQuantileStages(
    count,
    eligibleMask,
    scoreMap,
    stageMap,
    new Uint8Array(count),
    0.30,
    0.68,
    240,
  );

  for (let i = 0; i < count; i++) {
    if (!eligibleMask[i]) continue;
    if (waterMode === WaterPhaseMode.FloatingLitter) {
      continue;
    }
    const d = scoreMap[i];
    const ratio = d / maxD;
    if (waterMode === WaterPhaseMode.MagmaCrust) {
      // Crisp 2.5px glowing molten shoreline rim (Tone 3), dark cooled obsidian crust plates (Tone 2 & Tone 0)
      toneMap[i] = d < 2.8 ? 3 : ratio < 0.48 ? 2 : 0;
    } else if (waterMode === WaterPhaseMode.ShorelineMat) {
      // Shoreline moss & duckweed bank encroaching from the water's edge and around rocks/bridge posts
      toneMap[i] = d < 2.4 ? 3 : d < 5.2 ? 2 : 1;
    } else if (waterMode === WaterPhaseMode.DroughtRecession) {
      // Sun-baked cracked mud/salt flat advancing from the shore inward
      toneMap[i] = ratio < 0.28 ? 4 : ratio < 0.62 ? 3 : 2;
    } else if (ratio < 0.22) {
      toneMap[i] = 3;
    } else if (ratio < 0.52) {
      toneMap[i] = 2;
    } else {
      toneMap[i] = 1;
    }
  }
}
