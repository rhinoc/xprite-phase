import { smoothValueNoise2D } from "../../../../base/hash.js";
import { GroundPhaseOperator, type GroundPixelContext } from "./base.js";

/**
 * Wet Porous Surfaces, Micro-Relief Water Film & Specular Sheen (`GroundPhaseMode.PorousWetFilm`).
 */
export class PorousWetFilmOperator extends GroundPhaseOperator {
  evaluatePixel(ctx: GroundPixelContext): void {
    const {
      intrinsic,
      x,
      y,
      i,
      microRelief,
      driftWave,
      smoothMacroVal,
      cliffTopBand,
      cliffBotBand,
      sh,
      path,
      sceneScale,
      microReliefWeight,
      salt,
      stageMap,
      continuousRank,
      toneMap,
    } = ctx;
    const { isVerticalCliffFace, cliffTopDist, cliffBotDist } = intrinsic;

    if (isVerticalCliffFace[i]) {
      if (cliffTopDist[i] <= cliffTopBand * 0.72 && microRelief >= 0.52) {
        const rankTau = 0.24 + (1.0 - microRelief) * 0.26 + (1.0 - driftWave) * 0.14;
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(rankTau * 254)));
        stageMap[i] = 2;
        toneMap[i] = microRelief >= 0.62 ? 4 : 3;
      } else if (cliffBotDist[i] <= cliffBotBand || microRelief < 0.40) {
        const rankTau = 0.30 + microRelief * 0.24 + (1.0 - driftWave) * 0.14;
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(rankTau * 254)));
        stageMap[i] = 2;
        toneMap[i] = 0;
      }
      return;
    }

    const puddlePocket = smoothValueNoise2D(x / (17 * sceneScale), y / (14 * sceneScale), 223 + salt);
    const puddleDetail = smoothValueNoise2D(x / (8.5 * sceneScale), y / (7.5 * sceneScale), 241 + salt);
    const pocketDepth = Math.max(0, 0.72 * puddlePocket + 0.28 * puddleDetail - 0.58) * 1.15;
    const grooveDepth = Math.max(0, 0.48 - microRelief) * (0.65 + 0.55 * microReliefWeight);
    const pathPocketBonus = path > 0.12 && pocketDepth > 0.04 ? 0.08 : 0;
    const wetPoolScore = pocketDepth + grooveDepth * 0.72 + pathPocketBonus - sh * 0.28;

    if (microRelief >= 0.56 && (path > 0.1 || smoothMacroVal > -0.25)) {
      const sheenStrength = Math.min(1.0, (microRelief - 0.56) * 3.2 + (path > 0.15 ? 0.25 : 0));
      const clampedTau = Math.max(0.24, Math.min(0.96, 0.94 - sheenStrength * 0.58));
      continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
      stageMap[i] = clampedTau <= 0.44 ? 3 : 2;
      toneMap[i] = microRelief >= 0.66 && path > 0.15 ? 4 : 3;
    } else if (wetPoolScore >= 0.20) {
      const depthNorm = Math.min(1.0, (wetPoolScore - 0.20) / 0.26);
      const clampedTau = Math.max(0.22, Math.min(0.98, 0.98 - depthNorm * 0.72));
      continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
      stageMap[i] = clampedTau <= 0.36 ? 4 : clampedTau <= 0.58 ? 3 : clampedTau <= 0.78 ? 2 : 1;
      toneMap[i] = depthNorm >= 0.48 ? 2 : 1;
    }
  }
}
