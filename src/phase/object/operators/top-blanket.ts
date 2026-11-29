import { GroundPhaseMode } from "../../../base/types/index.js";
import { bakeTopBlanketOrAeolianDeposition } from "../deposition/index.js";
import {
  ObjectPhaseOperator,
  type ObjectBakeContext,
  type ObjectPixelToneInput,
} from "./base.js";

/**
 * TopBlanket operator (`PropPhaseMode.TopBlanket` — WinterSnow & VolcanicAsh):
 * unified gravity + wind-driven deposition with sculpted snow pillow / tephra ash shading.
 */
export class TopBlanketOperator extends ObjectPhaseOperator {
  protected computeArrival(ctx: ObjectBakeContext): void {
    bakeTopBlanketOrAeolianDeposition(
      ctx.layer,
      ctx.intrinsic,
      ctx.independentSprites,
      ctx.coupling,
      ctx.incidentOcclusion,
      ctx.preset,
      ctx.windAngleDeg,
      ctx.effWindStrength,
      ctx.effScatter,
      ctx.wx,
      ctx.wy,
      ctx.useMorphology,
      ctx.hasTrueGroundSupport,
      ctx.isBasalDrift,
      ctx.stageMap,
      ctx.continuousRank,
      ctx.salt,
    );
  }

  protected shadePixel(ctx: ObjectBakeContext, p: ObjectPixelToneInput): number {
    const { layer, intrinsic, preset, isBasalDrift, stageMap } = ctx;
    const { width } = layer;
    const {
      compMap,
      topRun,
      compLedgeRows,
      smoothNy,
      contourRise,
      compApexTaper,
      hasLowerFacadeSeam,
      seamShelf,
    } = intrinsic;
    const {
      x,
      y,
      i,
      nDotL,
      rnk,
      celBandContrast,
      isLowerCelBand,
      belowUncovered,
      aboveUncovered,
      aboveCovered,
      belowCovered,
    } = p;

    const groundMode = preset.operators?.groundMode ?? GroundPhaseMode.CryoBlanket;
    if (groundMode === GroundPhaseMode.TephraCaldera) {
      if (belowUncovered && aboveCovered) return 1;
      if (nDotL < 0.22) return 1;
      if (nDotL >= 0.50 || (aboveUncovered && nDotL >= 0.34)) return 3;
      return 2;
    }

    if (isBasalDrift[i]) {
      const aboveInDrift = y > 0 && isBasalDrift[i - width] === 1;
      return !aboveInDrift ? 3 : 2;
    }

    if (seamShelf[i] === 1) {
      return y === 0 || seamShelf[i - width] === 0 ? 4 : 2;
    }

    const isBottomLip = belowUncovered && aboveCovered;
    const isTopCrest = aboveUncovered && belowCovered;
    const isTaperedFoliage = compMap[i] >= 0 && compApexTaper[compMap[i]] >= 0.5;
    const isVerticalFlankDeposit =
      !isTaperedFoliage &&
      smoothNy[i] < 0.06 &&
      !hasLowerFacadeSeam[i] &&
      contourRise[i] < 4;
    const litScore = nDotL + (rnk - 0.5) * 0.22 * celBandContrast;

    if (isTaperedFoliage) {
      if (aboveUncovered || topRun[i] <= 2 || litScore >= 0.34) return 4;
      if (isBottomLip && litScore < 0.06) return 2;
      return 3;
    }
    if (isVerticalFlankDeposit) {
      const innerCore =
        !belowUncovered &&
        aboveCovered &&
        x > 0 &&
        x < width - 1 &&
        stageMap[i - 1] > 0 &&
        stageMap[i + 1] > 0;
      if (litScore < 0.18) return 1;
      if (innerCore && litScore >= 0.52) return 3;
      return 2;
    }
    if (isBottomLip) return litScore < 0.14 ? 1 : 2;
    if (litScore < 0.08) return 1;
    if (litScore < 0.26 || isLowerCelBand) return 2;
    if (
      litScore >= 0.48 ||
      (isTopCrest && litScore >= 0.28) ||
      (compLedgeRows[i] <= 1.8 && litScore >= 0.24)
    ) {
      return 4;
    }
    return 3;
  }
}
