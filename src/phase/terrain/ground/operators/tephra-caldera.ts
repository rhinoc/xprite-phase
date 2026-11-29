import { LayerRole } from "../../../../base/types/index.js";
import { GroundPhaseOperator, type GroundPixelContext } from "./base.js";

/**
 * Volcanic Pumice-Ash Blanket & Lava Caldera Rim Fissures (`GroundPhaseMode.TephraCaldera`).
 */
export class TephraCalderaOperator extends GroundPhaseOperator {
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
      cliffPenalty,
      sh,
      ao,
      path,
      microReliefWeight,
      roadClearance,
      stageMap,
      continuousRank,
      toneMap,
    } = ctx;
    const { isVerticalCliffFace, cliffTopDist, distToWater } = intrinsic;
    const paintedLightSignal = layer.paintedLightSignal;

    const dWater = distToWater[i];
    const fWave = Math.abs(
      Math.sin(x * 0.095 - y * 0.075 + smoothMacroVal * 0.85) * 0.65 +
        Math.cos(x * 0.065 + y * 0.105 - smoothMacroVal * 0.75) * 0.55,
    );
    const inLavaShoreRim =
      layer.role === LayerRole.Ground &&
      !isVerticalCliffFace[i] &&
      dWater <= 5.5 + smoothMacroVal * 2.5;
    const radialTaper = Math.max(0, 1.0 - dWater / 26.0);
    const inRadiatingMagmaFault =
      layer.role === LayerRole.Ground &&
      !isVerticalCliffFace[i] &&
      path < 0.20 &&
      dWater <= 26.0 &&
      fWave < 0.070 * radialTaper;

    if (inLavaShoreRim || inRadiatingMagmaFault) {
      const crackWidth = inLavaShoreRim ? 0.068 : 0.048 * radialTaper;
      const isHotCore = fWave < crackWidth * 0.42;
      const isOrangeMagma = fWave < crackWidth;
      const clampedTau = isHotCore ? 0.06 : isOrangeMagma ? 0.16 : 0.26;
      continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
      stageMap[i] = isOrangeMagma ? 1 : 2;
      toneMap[i] = isOrangeMagma ? 4 : 0;
      return;
    }

    const microPenalty = (1.0 - microRelief) * (0.14 + 0.40 * microReliefWeight);
    const shelterPenalty = sh * 0.38;
    const pathPenalty = path > 0.08 ? path * roadClearance : 0;
    const waveMod = -smoothMacroVal * 0.18;

    const arrivalTau = 0.14 + microPenalty + shelterPenalty + pathPenalty + cliffPenalty + waveMod;
    this.writeStageAndRank(ctx, arrivalTau, 0.12, 0.98);

    const effectiveAshRelief =
      microRelief + 0.18 * smoothMacroVal - (Math.abs(paintedLightSignal[i]) < 0.004 ? 0.07 : 0);
    if (isVerticalCliffFace[i]) {
      toneMap[i] =
        cliffTopDist[i] <= cliffTopBand && microRelief >= 0.44 ? 3 : microRelief >= 0.54 ? 2 : 1;
    } else if (ao > 0.38) {
      toneMap[i] = 0;
    } else if (effectiveAshRelief >= 0.49) {
      toneMap[i] = 3;
    } else if (effectiveAshRelief >= 0.29) {
      toneMap[i] = 2;
    } else {
      toneMap[i] = 1;
    }
  }
}
