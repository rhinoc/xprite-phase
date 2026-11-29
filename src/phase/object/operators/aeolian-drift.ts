import { bakeTopBlanketOrAeolianDeposition } from "../deposition/index.js";
import {
  ObjectPhaseOperator,
  type ObjectBakeContext,
  type ObjectPixelToneInput,
} from "./base.js";

/**
 * AeolianDrift operator (`PropPhaseMode.AeolianDrift` — DesertSand):
 * windward roof/bough sand dusting and wedge-shaped leeward basal sandbanks.
 */
export class AeolianDriftOperator extends ObjectPhaseOperator {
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

  protected shadePixel(_ctx: ObjectBakeContext, p: ObjectPixelToneInput): number {
    const { nDotL, belowUncovered, aboveUncovered, aboveCovered, belowCovered } = p;
    if (belowUncovered && aboveCovered) return 2;
    if (nDotL < 0.20) return 2;
    if (nDotL >= 0.50 || (aboveUncovered && belowCovered && nDotL >= 0.32)) return 4;
    return 3;
  }
}
