import type { LayerGBuffer25D } from "../../../../base/types/index.js";
import type { GroundSurfaceIntrinsic } from "../intrinsic.js";

export interface GroundPixelContext {
  readonly layer: LayerGBuffer25D;
  readonly intrinsic: GroundSurfaceIntrinsic;
  readonly x: number;
  readonly y: number;
  readonly i: number;
  readonly normL: number;
  readonly microRelief: number;
  readonly driftWave: number;
  readonly smoothMacroVal: number;
  readonly cliffTopBand: number;
  readonly cliffBotBand: number;
  readonly cliffPenalty: number;
  readonly sh: number;
  readonly ao: number;
  readonly path: number;
  readonly wx: number;
  readonly wy: number;
  readonly windStrength: number;
  readonly sceneScale: number;
  readonly microReliefWeight: number;
  readonly roadClearance: number;
  readonly multiToneLitter: boolean;
  readonly enableFractureVeins: boolean;
  readonly salt: number;
  readonly stageMap: Uint8Array;
  readonly continuousRank: Uint8Array;
  readonly toneMap: Uint8Array;
}

/**
 * Base class for declarative 2.5D ground & path phase-field operators.
 * Subclasses own both arrival-rank synthesis and 5-tone shading for a single ground phenomenon.
 */
export abstract class GroundPhaseOperator {
  /** Whether overhead higher-Z solid layers physically block this ground phenomenon (`incidentOcclusion >= 0.75`). */
  readonly blocksUnderOccluder: boolean = true;

  /** Evaluate arrival stage, continuous quantile rank, and 5-tone shading for a single ground pixel. */
  abstract evaluatePixel(ctx: GroundPixelContext): void;

  protected writeStageAndRank(
    ctx: GroundPixelContext,
    tau: number,
    minTau: number,
    maxTau: number,
    s1 = 0.26,
    s2 = 0.46,
    s3 = 0.72,
  ): number {
    const clampedTau = Math.max(minTau, Math.min(maxTau, tau));
    ctx.continuousRank[ctx.i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
    ctx.stageMap[ctx.i] =
      clampedTau <= s1 ? 1 : clampedTau <= s2 ? 2 : clampedTau <= s3 ? 3 : 4;
    return clampedTau;
  }
}
