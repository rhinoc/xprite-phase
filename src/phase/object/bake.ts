import {
  PropPhaseMode,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../../base/types/index.js";
import { DEFAULT_WIND_SCATTER, DEFAULT_WIND_STRENGTH } from "../../coupling/wind.js";
import { resolveObjectOperator, type ObjectBakeContext } from "./operators/index.js";
import type { PropCanopySurfaceIntrinsic } from "./surface/index.js";

/**
 * Bake 2.5D phase stages, continuous arrival ranks, and 5-tone shading for ANY upright volumetric
 * object layer (`Prop`, `Canopy`, or `WaterProp`) via its declarative `ObjectPhaseOperator`.
 */
export function bakeObjectLayer(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  independentSprites: boolean,
  coupling: CrossLayerCoupling,
  incidentOcclusion: Float32Array,
  preset: PhasePresetConfig,
  windAngleDeg: number,
  windStrength: number,
  windScatter: number,
  wx: number,
  wy: number,
  jitter: Float32Array,
  useMorphology: boolean,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  salt: number,
): void {
  const { width, height } = layer;
  const { compMaxY } = intrinsic;
  const count = width * height;
  const propMode = preset.operators?.propMode ?? PropPhaseMode.TopBlanket;

  const ctx: ObjectBakeContext = {
    layer,
    intrinsic,
    independentSprites,
    coupling,
    incidentOcclusion,
    preset,
    windAngleDeg,
    effWindStrength: Math.max(
      0,
      Math.min(1, Number.isFinite(windStrength) ? windStrength : DEFAULT_WIND_STRENGTH),
    ),
    effScatter: Math.max(
      0,
      Math.min(1, Number.isFinite(windScatter) ? windScatter : DEFAULT_WIND_SCATTER),
    ),
    wx,
    wy,
    jitter,
    useMorphology,
    isBasalDrift: new Uint8Array(count),
    stageMap,
    continuousRank,
    toneMap,
    salt,
    hasTrueGroundSupport(x: number, y: number, i: number, cid: number): boolean {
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
    },
  };

  resolveObjectOperator(propMode).bake(ctx);
}
