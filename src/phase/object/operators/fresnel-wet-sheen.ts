import { LayerRole } from "../../../base/types/index.js";
import { resolveIncidentSnowSlope } from "../../../coupling/wind.js";
import { computeIncidentVisibilityField, writeDirectArrival } from "../deposition/index.js";
import {
  ObjectPhaseOperator,
  type ObjectBakeContext,
  type ObjectPixelToneInput,
} from "./base.js";

/**
 * FresnelWetSheen operator (`PropPhaseMode.FresnelWetSheen`):
 * upward wet Fresnel specular ridge glints and basal capillary rising damp.
 */
export class FresnelWetSheenOperator extends ObjectPhaseOperator {
  protected computeArrival(ctx: ObjectBakeContext): void {
    const {
      layer,
      intrinsic,
      incidentOcclusion,
      windAngleDeg,
      effWindStrength,
      isBasalDrift,
      stageMap,
      continuousRank,
    } = ctx;
    const { width, height, foreground, thinOutline, normalY, phaseMask } = layer;
    const { compMap, compHasInterior, topRun, botRun, compLedgeRows } = intrinsic;

    const slopeX = resolveIncidentSnowSlope(windAngleDeg, effWindStrength);
    const inc = computeIncidentVisibilityField(layer, intrinsic, incidentOcclusion, slopeX, true);

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const cid = compMap[i];
        if (thinOutline[i] && (cid < 0 || compHasInterior[cid])) continue;
        const distFromBase = Math.max(0, botRun[i] - 1);
        const isWetSpecularRim =
          inc.visibility[i] > 0.30 &&
          !inc.hitCameraTop[i] &&
          (topRun[i] <= 2 || (compLedgeRows[i] <= 1.2 && normalY[i] >= 0.16)) &&
          normalY[i] >= 0.10;
        const isRisingDamp =
          layer.role !== LayerRole.Canopy &&
          ctx.hasTrueGroundSupport(x, y, i, cid) &&
          distFromBase <= 2;
        if (isWetSpecularRim || isRisingDamp) {
          if (isRisingDamp && !isWetSpecularRim) isBasalDrift[i] = 1;
          const tau = isWetSpecularRim
            ? 0.18 + 0.42 * Math.min(1.0, compLedgeRows[i] / 1.5)
            : 0.48 + 0.14 * distFromBase;
          writeDirectArrival(i, tau, stageMap, continuousRank);
        }
      }
    }
  }

  protected shadePixel(ctx: ObjectBakeContext, p: ObjectPixelToneInput): number {
    if (ctx.isBasalDrift[p.i]) return 0;
    return p.nDotL >= 0.42 && ctx.intrinsic.compLedgeRows[p.i] <= 1.0 ? 4 : 3;
  }
}
