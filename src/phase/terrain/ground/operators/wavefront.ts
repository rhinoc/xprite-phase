import { hashU, smoothValueNoise2D } from "../../../../base/hash.js";
import {
  evaluateGeodesicWavefrontTau,
  evaluatePyrolysisWavefrontBasis,
  evaluatePyrolysisWavefrontTau,
} from "../../../shared/wavefront.js";
import { GroundPhaseOperator, type GroundPixelContext } from "./base.js";

/** Shared base for 2D spatial wavefront ground operators with isotropic fracture vein seams. */
abstract class GroundWavefrontOperator extends GroundPhaseOperator {
  override readonly blocksUnderOccluder = false;

  protected isFractureSeam(ctx: GroundPixelContext): boolean {
    if (!ctx.enableFractureVeins || ctx.microRelief >= 0.48) return false;
    const { x, y, sceneScale, salt } = ctx;
    const crackScale = 11.5 * sceneScale;
    const crack1 = Math.abs(
      smoothValueNoise2D(
        (x * 0.88 + y * 0.47) / crackScale,
        (-x * 0.47 + y * 0.88) / crackScale,
        811 + salt,
      ) - 0.5,
    );
    const crack2 = Math.abs(
      smoothValueNoise2D(
        (x * 0.83 - y * 0.56) / (crackScale * 0.82),
        (x * 0.56 + y * 0.83) / (crackScale * 0.82),
        823 + salt,
      ) - 0.5,
    );
    return crack1 < 0.032 || crack2 < 0.028;
  }
}

/** 2D Radial Geodesic Petrification Wavefront (`GroundPhaseMode.GeodesicWavefront`). */
export class GeodesicWavefrontOperator extends GroundWavefrontOperator {
  evaluatePixel(ctx: GroundPixelContext): void {
    const {
      layer,
      intrinsic,
      x,
      y,
      i,
      microRelief,
      smoothMacroVal,
      ao,
      wx,
      wy,
      microReliefWeight,
      salt,
      toneMap,
    } = ctx;
    const { width, height } = layer;
    const { isVerticalCliffFace } = intrinsic;
    const normX = x / Math.max(1, width - 1) - 0.5;
    const normY = y / Math.max(1, height - 1) - 0.5;

    const footprintSeed = Math.min(0.24, ao * 0.32 + (isVerticalCliffFace[i] ? 0.06 : 0));
    const { angle } = evaluateGeodesicWavefrontTau({
      normX,
      normY,
      wx,
      wy,
      distScale: 0.85,
      baseOffset: 0.08,
      distWeight: 0.56,
      extraTerm: 0,
      minTau: 0.03,
      maxTau: 0.76,
    });
    const crystalWarp =
      0.036 * Math.cos(angle * 6.0 + salt * 0.7) +
      0.034 * smoothMacroVal -
      0.022 * (1.0 - microRelief) * microReliefWeight;
    const clampedTau = evaluateGeodesicWavefrontTau({
      normX,
      normY,
      wx,
      wy,
      distScale: 0.85,
      baseOffset: 0.08,
      distWeight: 0.56,
      extraTerm: -footprintSeed + crystalWarp,
      minTau: 0.03,
      maxTau: 0.76,
    }).tau;

    this.writeStageAndRank(ctx, clampedTau, 0.03, 0.76, 0.22, 0.42, 0.62);

    const seam = this.isFractureSeam(ctx);
    if (seam || microRelief < 0.24 || (isVerticalCliffFace[i] && microRelief < 0.34)) {
      toneMap[i] = 0;
    } else if (isVerticalCliffFace[i] || microRelief < 0.38) {
      toneMap[i] = 1;
    } else if (microRelief < 0.50) {
      toneMap[i] = 2;
    } else if (microRelief < 0.62) {
      toneMap[i] = 3;
    } else {
      toneMap[i] = 4;
    }
  }
}

/** 2D Wind-Driven Combustion Wavefront (`GroundPhaseMode.PyrolysisWavefront`). */
export class PyrolysisWavefrontOperator extends GroundWavefrontOperator {
  evaluatePixel(ctx: GroundPixelContext): void {
    const {
      layer,
      x,
      y,
      i,
      microRelief,
      smoothMacroVal,
      ao,
      wx,
      wy,
      microReliefWeight,
      salt,
      toneMap,
    } = ctx;
    const { width, height } = layer;
    const normX = x / Math.max(1, width - 1) - 0.5;
    const normY = y / Math.max(1, height - 1) - 0.5;

    const { alongSweep, crossSweep } = evaluatePyrolysisWavefrontBasis(normX, normY, wx, wy);
    const fbmWarp =
      0.036 * smoothMacroVal +
      0.028 * Math.sin(crossSweep * 7.5 + smoothMacroVal * 0.65) +
      0.014 * Math.cos(alongSweep * 11.0 - crossSweep * 6.0);
    const clampedTau = evaluatePyrolysisWavefrontTau({
      normX,
      normY,
      wx,
      wy,
      extraTerm: fbmWarp - 0.020 * (1.0 - microRelief) * microReliefWeight,
      minTau: 0.03,
      maxTau: 0.72,
    });

    this.writeStageAndRank(ctx, clampedTau, 0.03, 0.72, 0.22, 0.42, 0.62);

    const isEmberSpark =
      this.isFractureSeam(ctx) ||
      (microRelief < 0.42 && hashU(x >> 1, y >> 1, 733 + salt) < 0.24);
    if (isEmberSpark) {
      toneMap[i] = 3;
    } else if (ao > 0.32 || microRelief < 0.42) {
      toneMap[i] = 0;
    } else if (microRelief < 0.60) {
      toneMap[i] = 1;
    } else {
      toneMap[i] = 2;
    }
  }
}
