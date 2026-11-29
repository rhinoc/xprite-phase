import { hashU, smoothValueNoise2D } from "../../../base/hash.js";
import {
  evaluateGeodesicWavefrontTau,
  evaluatePyrolysisWavefrontBasis,
  evaluatePyrolysisWavefrontTau,
} from "../../shared/wavefront.js";
import {
  ObjectPhaseOperator,
  type ObjectBakeContext,
  type ObjectPixelToneInput,
} from "./base.js";

/** Shared component-anchored upward wavefront traversal base for Petrify & Pyrolysis object operators. */
abstract class UpwardWavefrontObjectOperator extends ObjectPhaseOperator {
  protected computeArrival(ctx: ObjectBakeContext): void {
    const { layer, intrinsic, stageMap, continuousRank } = ctx;
    const { width, height, foreground, phaseMask } = layer;
    const { compMap, compMinY, compMaxY, botRun, smoothSpanY } = intrinsic;

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const cid = compMap[i];
        const localSpanY = Math.max(
          12,
          cid >= 0 ? compMaxY[cid] - compMinY[cid] + 1 : smoothSpanY[i],
        );
        const distFromBase = Math.max(0, cid >= 0 ? compMaxY[cid] - y : botRun[i] - 1);
        const baseY = Math.min(height - 1, y + distFromBase);
        const normX = x / Math.max(1, width - 1) - 0.5;
        const normBaseY = baseY / Math.max(1, height - 1) - 0.5;

        const clampedTau = this.evaluatePixelTau(
          ctx,
          x,
          y,
          i,
          normX,
          normBaseY,
          distFromBase,
          localSpanY,
        );
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] = clampedTau <= 0.22 ? 1 : clampedTau <= 0.42 ? 2 : clampedTau <= 0.62 ? 3 : 4;
      }
    }
  }

  protected abstract evaluatePixelTau(
    ctx: ObjectBakeContext,
    x: number,
    y: number,
    i: number,
    normX: number,
    normBaseY: number,
    distFromBase: number,
    localSpanY: number,
  ): number;
}

/** Component-anchored upward geodesic petrification (`PropPhaseMode.UpwardPetrify`). */
export class UpwardPetrifyOperator extends UpwardWavefrontObjectOperator {
  protected evaluatePixelTau(
    ctx: ObjectBakeContext,
    x: number,
    y: number,
    i: number,
    normX: number,
    normBaseY: number,
    distFromBase: number,
    localSpanY: number,
  ): number {
    const heightFrac = Math.min(1.0, distFromBase / localSpanY);
    const crackWave =
      0.032 * Math.sin(x * 0.28 + y * 0.11 + ctx.salt) +
      0.020 * Math.cos(x * 0.17 - y * 0.23) +
      0.022 * ctx.jitter[i];
    return evaluateGeodesicWavefrontTau({
      normX,
      normY: normBaseY,
      wx: ctx.wx,
      wy: ctx.wy,
      distScale: 0.95,
      baseOffset: 0.06,
      distWeight: 0.16,
      extraTerm: 0.68 * heightFrac + crackWave,
      minTau: 0.04,
      maxTau: 0.94,
    }).tau;
  }

  protected shadePixel(ctx: ObjectBakeContext, p: ObjectPixelToneInput): number {
    const { layer, preset, salt } = ctx;
    const { x, y, i, rnk } = p;
    const enableFractureVeins = preset.operators?.enableFractureVeins ?? false;
    const c1 = Math.abs(
      smoothValueNoise2D(
        (x * 0.88 + y * 0.47) / 8.5,
        (-x * 0.47 + y * 0.88) / 8.5,
        839 + salt,
      ) - 0.5,
    );
    const c2 = Math.abs(
      smoothValueNoise2D(
        (x * 0.83 - y * 0.56) / 7.0,
        (x * 0.56 + y * 0.83) / 7.0,
        853 + salt,
      ) - 0.5,
    );
    const isFractureVein =
      enableFractureVeins && !layer.thinOutline[i] && rnk < 0.56 && (c1 < 0.032 || c2 < 0.026);
    if (isFractureVein || layer.cavity[i] > 0.30 || rnk < 0.22) return 0;
    if (rnk < 0.40) return 1;
    if (rnk < 0.62) return 2;
    if (rnk < 0.82) return 3;
    return 4;
  }
}

/** Component-anchored upward buoyancy-driven pyrolysis (`PropPhaseMode.UpwardPyrolysis`). */
export class UpwardPyrolysisOperator extends UpwardWavefrontObjectOperator {
  protected evaluatePixelTau(
    ctx: ObjectBakeContext,
    _x: number,
    _y: number,
    i: number,
    normX: number,
    normBaseY: number,
    distFromBase: number,
    localSpanY: number,
  ): number {
    const { crossSweep } = evaluatePyrolysisWavefrontBasis(normX, normBaseY, ctx.wx, ctx.wy);
    const waveWarp = 0.028 * Math.sin(crossSweep * 7.5) + 0.016 * ctx.jitter[i];
    const climbDelay = Math.min(0.10, (distFromBase / Math.max(16, localSpanY)) * 0.10);
    const outerEdgeBonus = Math.max(0, 1.0 - ctx.layer.silhouetteDistance[i] / 5.0) * 0.04;
    return evaluatePyrolysisWavefrontTau({
      normX,
      normY: normBaseY,
      wx: ctx.wx,
      wy: ctx.wy,
      extraTerm: climbDelay - outerEdgeBonus + waveWarp,
      minTau: 0.03,
      maxTau: 0.80,
    });
  }

  protected shadePixel(ctx: ObjectBakeContext, p: ObjectPixelToneInput): number {
    const { layer, preset, salt } = ctx;
    const { x, y, i, rnk } = p;
    const enableFractureVeins = preset.operators?.enableFractureVeins ?? false;
    const e1 = Math.abs(
      smoothValueNoise2D(
        (x * 0.87 + y * 0.49) / 7.2,
        (-x * 0.49 + y * 0.87) / 7.2,
        863 + salt,
      ) - 0.5,
    );
    const isFractureEmber = enableFractureVeins && !layer.thinOutline[i] && rnk < 0.52 && e1 < 0.036;
    const isEmberCrevice =
      !layer.thinOutline[i] &&
      (isFractureEmber ||
        layer.cavity[i] > 0.28 ||
        (rnk < 0.28 && hashU(x >> 1, y >> 1, 751 + salt) < 0.22));
    return isEmberCrevice ? 3 : rnk < 0.36 ? 0 : rnk < 0.70 ? 1 : 2;
  }
}
