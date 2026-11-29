import { smoothValueNoise2D } from "../../../base/hash.js";
import { resolveIncidentSnowSlope } from "../../../coupling/wind.js";
import { computeIncidentVisibilityField, writeDirectArrival } from "../deposition/index.js";
import {
  ObjectPhaseOperator,
  type ObjectBakeContext,
  type ObjectPixelToneInput,
} from "./base.js";

/**
 * EpiphyticMoss operator (`PropPhaseMode.EpiphyticMoss`):
 * cavity-driven & damp upper/basal colonization with morphological 1px pinhole closing.
 */
export class EpiphyticMossOperator extends ObjectPhaseOperator {
  protected computeArrival(ctx: ObjectBakeContext): void {
    const {
      layer,
      intrinsic,
      incidentOcclusion,
      preset,
      windAngleDeg,
      effWindStrength,
      jitter,
      useMorphology,
      isBasalDrift,
      stageMap,
      continuousRank,
      salt,
    } = ctx;
    const { width, height, foreground, thinOutline, normalX, normalY, cavity, phaseMask } = layer;
    const { compMap, compMinY, compMaxY, compHasInterior, botRun, smoothSpanY } = intrinsic;
    const count = width * height;
    const roofSlopeDepth = preset.surface?.roofSlopeDepth ?? 0.58;

    const slopeX = resolveIncidentSnowSlope(windAngleDeg, effWindStrength);
    const inLen = Math.hypot(slopeX, 1.0) || 1;
    const dirInX = slopeX / inLen;
    const dirInY = 1.0 / inLen;
    const inc = computeIncidentVisibilityField(layer, intrinsic, incidentOcclusion, slopeX, true);
    const minUpAlign = Math.max(0.04, 0.115 - 0.08 * (roofSlopeDepth - 0.54));
    const rawEligible = new Uint8Array(count);
    const rawTau = new Float32Array(count).fill(1.0);

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const cid = compMap[i];
        const isInteriorSolid = !thinOutline[i] || (cid >= 0 && !compHasInterior[cid]);
        if (!isInteriorSolid) continue;

        const vis = inc.visibility[i];
        const driftJ = (jitter[i] + 1.0) * 0.5;
        const tuftWave = smoothValueNoise2D(x / 18, y / 16, 173 + salt) * 2.0 - 1.0;
        const microClump = smoothValueNoise2D(x / 6.0, y / 5.5, 313 + salt);
        const cSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - compMinY[cid] + 1) : height;

        if (ctx.hasTrueGroundSupport(x, y, i, cid) && cSpanY >= 16 && vis > 0.20) {
          const driftH = 2.8 + 2.4 * driftJ;
          if (botRun[i] <= driftH) {
            isBasalDrift[i] = 1;
            rawEligible[i] = 1;
            rawTau[i] = 0.28 + 0.34 * (botRun[i] / Math.max(1, driftH)) + 0.08 * driftJ;
            continue;
          }
        }

        const upAlign = normalX[i] * dirInX + normalY[i] * dirInY;
        const cavityScore = cavity[i] + 0.22 * (1.0 - vis) + 0.14 * tuftWave;
        const dampTop =
          vis > 0.25 &&
          !inc.hitCameraTop[i] &&
          inc.barriers[i] === 0 &&
          upAlign >= minUpAlign &&
          inc.depthToAir[i] <= 3.5 + Math.min(28, smoothSpanY[i]) * 0.18 * (0.6 + roofSlopeDepth);
        const creviceColony = cavityScore >= 0.34 && normalY[i] >= -0.15;
        if (dampTop || creviceColony) {
          rawEligible[i] = 1;
          rawTau[i] = dampTop
            ? 0.16 + 0.44 * Math.min(1, inc.depthToAir[i] / 12) + 0.12 * (1 - microClump)
            : 0.22 + 0.52 * Math.max(0, 1 - cavityScore) + 0.10 * driftJ;
        }
      }
    }

    const closedEligible = rawEligible.slice();
    const closedTau = rawTau.slice();
    if (useMorphology) {
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const i = row + x;
          if (rawEligible[i] || !foreground[i]) continue;
          if (phaseMask && !phaseMask[i]) continue;
          if (incidentOcclusion[i] >= 0.5 || inc.selfOcc[i]) continue;
          const cid = compMap[i];
          if (thinOutline[i] && (cid < 0 || compHasInterior[cid])) continue;
          const nL = rawEligible[i - 1] && compMap[i - 1] === cid;
          const nR = rawEligible[i + 1] && compMap[i + 1] === cid;
          const nU = rawEligible[i - width] && compMap[i - width] === cid;
          const nD = rawEligible[i + width] && compMap[i + width] === cid;
          if ((nL && nR && (nU || nD)) || (nU && nD && (nL || nR))) {
            let sumT = 0;
            let cntT = 0;
            if (nL) {
              sumT += rawTau[i - 1];
              cntT++;
            }
            if (nR) {
              sumT += rawTau[i + 1];
              cntT++;
            }
            if (nU) {
              sumT += rawTau[i - width];
              cntT++;
            }
            if (nD) {
              sumT += rawTau[i + width];
              cntT++;
            }
            closedEligible[i] = 1;
            closedTau[i] = cntT > 0 ? sumT / cntT : 0.4;
          }
        }
      }
    }
    for (let i = 0; i < count; i++) {
      if (closedEligible[i]) {
        writeDirectArrival(i, closedTau[i], stageMap, continuousRank);
      }
    }
  }

  protected shadePixel(ctx: ObjectBakeContext, p: ObjectPixelToneInput): number {
    if (p.isLowerCelBand || ctx.layer.cavity[p.i] > 0.28 || p.nDotL < 0.15) return 1;
    if (p.nDotL >= 0.56) return 4;
    if (p.nDotL >= 0.36) return 3;
    return 2;
  }
}
