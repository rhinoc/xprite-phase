import { LayerRole } from "../../../../base/types/index.js";
import { GroundPhaseOperator, type GroundPixelContext } from "./base.js";

/**
 * Cohesive Forest Bryophyte Carpet & Crevice Moss (`GroundPhaseMode.BryophyteCarpet`).
 */
export class BryophyteCarpetOperator extends GroundPhaseOperator {
  override readonly blocksUnderOccluder = false;

  evaluatePixel(ctx: GroundPixelContext): void {
    const {
      layer,
      intrinsic,
      i,
      microRelief,
      driftWave,
      smoothMacroVal,
      cliffTopBand,
      cliffBotBand,
      cliffPenalty,
      sh,
      ao,
      path,
      microReliefWeight,
      roadClearance,
      toneMap,
    } = ctx;
    const { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater } = intrinsic;
    const paintedLightSignal = layer.paintedLightSignal;

    const shoreBonus =
      layer.role === LayerRole.Ground && distToWater[i] < 16
        ? (1.0 - distToWater[i] / 16.0) * 0.24
        : 0;
    const shadeBonus = Math.min(0.14, ao * 0.22 + sh * 0.08);
    const pathPenalty =
      path > 0.08
        ? microRelief < 0.46
          ? path * roadClearance * 0.25
          : path * roadClearance * 1.05
        : 0;
    const reliefTerm =
      path > 0.08
        ? microRelief * (0.22 + 0.35 * microReliefWeight)
        : (1.0 - microRelief) * (0.14 + 0.36 * microReliefWeight);
    const cliffTerm = isVerticalCliffFace[i] ? cliffPenalty * 0.42 - 0.14 : 0;
    const meadowWave = (0.48 - smoothMacroVal) * 0.24 + (0.5 - driftWave) * 0.12;

    const arrivalTau =
      0.12 + reliefTerm + pathPenalty + cliffTerm + meadowWave - shoreBonus - shadeBonus;
    this.writeStageAndRank(ctx, arrivalTau, 0.03, 0.98);

    const effectiveMossRelief =
      microRelief +
      0.20 * smoothMacroVal -
      (Math.abs(paintedLightSignal[i]) < 0.004 ? 0.06 : 0);
    if (isVerticalCliffFace[i]) {
      toneMap[i] =
        cliffTopDist[i] <= cliffTopBand && microRelief >= 0.44
          ? 4
          : microRelief >= 0.52 || cliffBotDist[i] <= cliffBotBand
            ? 3
            : 2;
    } else if (ao > 0.42 || (path > 0.12 && microRelief < 0.44)) {
      toneMap[i] = 1;
    } else if (effectiveMossRelief >= 0.50) {
      toneMap[i] = 4;
    } else if (effectiveMossRelief >= 0.30) {
      toneMap[i] = 3;
    } else {
      toneMap[i] = 2;
    }
  }
}
