import { hashU } from "../../../base/hash.js";
import { LayerRole } from "../../../base/types/index.js";
import { resolveIncidentSnowSlope } from "../../../coupling/wind.js";
import {
  computeIncidentVisibilityField,
  macroWave,
  writeDirectArrival,
} from "../deposition/index.js";
import {
  ObjectPhaseOperator,
  type ObjectBakeContext,
  type ObjectPixelToneInput,
} from "./base.js";

/**
 * FoliarSenescence operator (`PropPhaseMode.FoliarSenescence`):
 * full-crown botanical pigment senescence on `Canopy` layers + roof/ledge fallen litter on `Prop` layers.
 */
export class FoliarSenescenceOperator extends ObjectPhaseOperator {
  protected computeArrival(ctx: ObjectBakeContext): void {
    const {
      layer,
      intrinsic,
      incidentOcclusion,
      windAngleDeg,
      effWindStrength,
      jitter,
      stageMap,
      continuousRank,
      salt,
    } = ctx;
    const { width, height, foreground, thinOutline, normalX, normalY, phaseMask } = layer;
    const {
      compMap,
      compMinY,
      compMaxY,
      compHasInterior,
      compCelRank,
      rowCelRank,
      compLedgeRows,
    } = intrinsic;

    const slopeX = resolveIncidentSnowSlope(windAngleDeg, effWindStrength);
    const inLen = Math.hypot(slopeX, 1.0) || 1;
    const dirInX = slopeX / inLen;
    const dirInY = 1.0 / inLen;
    const inc =
      layer.role === LayerRole.Canopy
        ? null
        : computeIncidentVisibilityField(layer, intrinsic, incidentOcclusion, slopeX, true);

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const cid = compMap[i];
        const isInteriorSolid = !thinOutline[i] || (cid >= 0 && !compHasInterior[cid]);
        if (!isInteriorSolid) continue;

        if (layer.role === LayerRole.Canopy) {
          const cMinY = cid >= 0 ? compMinY[cid] : 0;
          const cSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - cMinY + 1) : height;
          const relY = Math.max(0, Math.min(1, (y - cMinY) / cSpanY));
          const blendedCel = 0.65 * compCelRank[i] + 0.35 * rowCelRank[i];
          const tuftWave = macroWave(x, y, salt);
          const driftJ = (jitter[i] + 1.0) * 0.5;
          const tau =
            0.08 +
            0.24 * relY +
            0.28 * (1.0 - blendedCel) +
            0.12 * Math.min(1.0, compLedgeRows[i] / 18.0) +
            0.12 * (0.5 - 0.5 * tuftWave) +
            0.06 * driftJ;
          writeDirectArrival(i, tau, stageMap, continuousRank);
        } else {
          const upAlign = normalX[i] * dirInX + normalY[i] * dirInY;
          if (
            inc!.visibility[i] > 0.35 &&
            !inc!.hitCameraTop[i] &&
            inc!.barriers[i] === 0 &&
            upAlign >= 0.12
          ) {
            const cellY = (y / 2) | 0;
            const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
            const cellH = hashU(cellX, cellY, 401 + salt);
            const pixH = hashU(x, y, 409 + salt);
            if (cellH < 0.20 && pixH < 0.72) {
              const tau = 0.18 + 0.62 * (cellH / 0.20);
              writeDirectArrival(i, tau, stageMap, continuousRank);
            }
          }
        }
      }
    }
  }

  protected shadePixel(ctx: ObjectBakeContext, p: ObjectPixelToneInput): number {
    const { layer, preset, salt } = ctx;
    const { x, y, rnk } = p;
    if (layer.role === LayerRole.Canopy) {
      const shift = preset.operators?.multiToneLitter
        ? macroWave(x * 1.15, y * 1.15, salt + 31) * 0.16
        : macroWave(x, y, salt + 31) * 0.07;
      const adj = Math.max(0, Math.min(1, rnk + shift));
      return adj < 0.26 ? 0 : adj < 0.44 ? 1 : adj < 0.64 ? 2 : adj < 0.82 ? 3 : 4;
    }
    const cellY = (y / 2) | 0;
    const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
    const sh = hashU(cellX, cellY, 443 + salt);
    return sh < 0.30 ? 2 : sh < 0.68 ? 3 : 4;
  }
}
