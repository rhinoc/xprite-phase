import { LayerRole } from "../../../../base/types/index.js";
import { GroundPhaseOperator, type GroundPixelContext } from "./base.js";

/**
 * Cohesive Aeolian Desert Sand Expanse & Leeward Sandbanks (`GroundPhaseMode.AeolianSand`).
 */
export class AeolianSandOperator extends GroundPhaseOperator {
  evaluatePixel(ctx: GroundPixelContext): void {
    const {
      layer,
      intrinsic,
      x,
      y,
      i,
      microRelief,
      smoothMacroVal,
      cliffTopBand,
      cliffBotBand,
      cliffPenalty,
      sh,
      ao,
      path,
      wx,
      wy,
      microReliefWeight,
      roadClearance,
      toneMap,
    } = ctx;
    const { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater } = intrinsic;
    const paintedLightSignal = layer.paintedLightSignal;

    const shoreBank =
      layer.role === LayerRole.Ground && distToWater[i] < 16
        ? (1.0 - distToWater[i] / 16.0) * 0.26
        : 0;
    const leewardTrap = Math.min(0.38, ao * 0.55 + sh * 0.28 + shoreBank);
    const microPenalty = (1.0 - microRelief) * (0.12 + 0.34 * microReliefWeight);
    const pathPenalty = path > 0.08 ? path * (roadClearance * 0.92) : 0;

    const alongWind = x * wx + y * wy;
    const crossWind = -x * wy + y * wx;
    const duneWave =
      0.5 +
      0.5 * Math.sin(alongWind * 0.14 + Math.sin(crossWind * 0.06) * 1.2 + smoothMacroVal * 1.4);

    const arrivalTau =
      0.12 +
      microPenalty +
      pathPenalty +
      cliffPenalty * 0.92 -
      leewardTrap +
      (0.5 - smoothMacroVal) * 0.18 +
      (0.5 - duneWave) * 0.10;
    this.writeStageAndRank(ctx, arrivalTau, 0.03, 0.98);

    const effectiveSandRelief =
      microRelief +
      0.20 * (duneWave - 0.5) +
      0.16 * smoothMacroVal -
      (Math.abs(paintedLightSignal[i]) < 0.004 ? 0.06 : 0);

    if (isVerticalCliffFace[i]) {
      if (cliffTopDist[i] <= cliffTopBand && microRelief >= 0.44) {
        toneMap[i] = 4;
      } else if (microRelief >= 0.52 || cliffBotDist[i] <= cliffBotBand) {
        toneMap[i] = 3;
      } else {
        toneMap[i] = 2;
      }
    } else if (ao > 0.42) {
      toneMap[i] = 1;
    } else if (effectiveSandRelief >= 0.49) {
      toneMap[i] = 4;
    } else if (effectiveSandRelief >= 0.29) {
      toneMap[i] = 3;
    } else {
      toneMap[i] = 2;
    }
  }
}
