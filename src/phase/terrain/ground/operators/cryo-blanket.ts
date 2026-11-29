import { smoothValueNoise2D } from "../../../../base/hash.js";
import { LayerRole } from "../../../../base/types/index.js";
import { GroundPhaseOperator, type GroundPixelContext } from "./base.js";

/**
 * Continuous Cryosphere Blanket (WinterSnow):
 * synchronizes snowfall arrival with 2.5D objects across flat ground, cliffs, paved roads,
 * and elevated walkways/bridges.
 */
export class CryoBlanketOperator extends GroundPhaseOperator {
  evaluatePixel(ctx: GroundPixelContext): void {
    const {
      layer,
      intrinsic,
      x,
      y,
      i,
      normL,
      microRelief,
      driftWave,
      cliffTopBand,
      cliffBotBand,
      cliffPenalty,
      sh,
      ao,
      path,
      wx,
      wy,
      windStrength,
      sceneScale,
      microReliefWeight,
      roadClearance,
      salt,
      toneMap,
    } = ctx;
    const { width, height, foreground, paintedLightSignal, luminance, luminanceRange } = layer;
    const { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater } = intrinsic;

    const subClump = smoothValueNoise2D(
      (x * 0.92 + y * 0.39) / (3.3 * sceneScale),
      (-x * 0.39 + y * 0.92) / (3.3 * sceneScale),
      131 + salt,
    );
    const fineGrain = smoothValueNoise2D(
      (x * 0.8 + y * 0.6) / (2.2 * sceneScale),
      (-x * 0.6 + y * 0.8) / (2.2 * sceneScale),
      157 + salt,
    );
    const balancedRelief = Math.max(0.15, Math.min(0.85, 0.5 + paintedLightSignal[i] * 2.6));
    const isPavedOrRoad = path > 0.08;
    const isElevatedPath = layer.role === LayerRole.Path && intrinsic.elevatedPathMask[i] === 1;
    const isStructuralPathOutline =
      isElevatedPath &&
      luminanceRange >= 0.12 &&
      (layer.thinOutline[i] === 1 || (luminance[i] < 0.22 && paintedLightSignal[i] < -0.04));
    if (isStructuralPathOutline) {
      return;
    }

    let elevatedTopDist = 99;
    let elevatedBotDist = 99;
    if (isElevatedPath) {
      for (let dy = 1; dy <= 7; dy++) {
        if (y - dy < 0 || !foreground[(y - dy) * width + x]) {
          elevatedTopDist = dy - 1;
          break;
        }
      }
      for (let dy = 1; dy <= 5; dy++) {
        if (y + dy >= height || !foreground[(y + dy) * width + x]) {
          elevatedBotDist = dy - 1;
          break;
        }
      }
    }

    const edgeWave = (subClump - 0.5) * 3.4 + (driftWave - 0.5) * 2.2;
    const topEdgeWeight = isElevatedPath
      ? Math.max(0, Math.min(1, 1.0 - Math.max(0, elevatedTopDist - 1.2 - edgeWave * 0.45) / 5.5))
      : 0;
    const botEdgeWeight = isElevatedPath
      ? Math.max(0, Math.min(1, 1.0 - Math.max(0, elevatedBotDist - 0.6 - edgeWave * 0.35) / 3.4))
      : 0;
    const elevatedEdgeWeight = Math.max(topEdgeWeight, botEdgeWeight * 0.68);
    const isDeepPathSeam =
      layer.role === LayerRole.Path &&
      (layer.thinOutline[i] === 1 || (paintedLightSignal[i] < -0.048 && normL < 0.28));
    const mortarCreviceBonus =
      isPavedOrRoad && !isDeepPathSeam && microRelief < 0.45 ? (0.45 - microRelief) * 0.28 : 0;

    const shoreAnchor =
      layer.role === LayerRole.Ground && !isVerticalCliffFace[i] && distToWater[i] < 14
        ? (1.0 - distToWater[i] / 14.0) * 0.085
        : 0;
    const roadShoulderAnchor =
      !isElevatedPath && path > 0.04 && path < 0.42
        ? Math.sin(((path - 0.04) / 0.38) * Math.PI) * 0.07
        : 0;
    const aoTrap = Math.min(0.095, ao * 0.16) * Math.max(0, 1.0 - sh * 2.2);
    const edgeTrapBonus =
      aoTrap + shoreAnchor + roadShoulderAnchor + elevatedEdgeWeight * 0.18;

    const windDirScale = Math.max(
      0,
      Math.min(1, Number.isFinite(windStrength) ? windStrength / 0.35 : 1),
    );
    const alongWind = x * wx - y * wy;
    const crossWind = x * wy + y * wx;
    const broadWindBank =
      windDirScale > 1e-4
        ? smoothValueNoise2D(
            alongWind / (86 * sceneScale),
            crossWind / (46 * sceneScale),
            91 + salt,
          )
        : 0.5;
    const broadMeadowSwell = smoothValueNoise2D(
      (x * 0.85 + y * 0.52) / (64 * sceneScale),
      (-x * 0.52 + y * 0.85) / (64 * sceneScale),
      113 + salt,
    );
    const windWeight = 0.62 * windDirScale;
    const landscapeDrift = windWeight * broadWindBank + (1 - windWeight) * broadMeadowSwell;
    const stretchedDrift = Math.max(0, Math.min(1, (landscapeDrift - 0.22) / 0.56));
    const waveMod = (0.5 - stretchedDrift) * 0.28 * (1.0 - sh * 0.55);

    const detailField = isPavedOrRoad
      ? 0.54 * (1.0 - microRelief) + 0.26 * (1.0 - subClump) + 0.20 * (1.0 - fineGrain)
      : 0.42 * (1.0 - balancedRelief) + 0.26 * (1.0 - subClump) + 0.32 * (1.0 - fineGrain);
    const stretchedDetail = Math.max(0, Math.min(1, (detailField - 0.24) / 0.52));
    const microMod = (stretchedDetail - 0.5) * (0.34 + 0.26 * microReliefWeight);
    const shelterPenalty = sh * 0.56;

    const centerPlankPenalty =
      0.16 + path * roadClearance * 0.44 + (1.0 - subClump) * 0.14 + (isDeepPathSeam ? 0.14 : 0);
    const effectivePathPenalty = isElevatedPath
      ? 0.04 * elevatedEdgeWeight + centerPlankPenalty * (1.0 - elevatedEdgeWeight * 0.78)
      : isPavedOrRoad
        ? path * (roadClearance * 0.72) - mortarCreviceBonus + (isDeepPathSeam ? 0.11 : 0)
        : 0;

    const arrivalTau =
      0.48 +
      microMod +
      waveMod +
      shelterPenalty +
      effectivePathPenalty +
      cliffPenalty * 0.68 -
      edgeTrapBonus;
    this.writeStageAndRank(ctx, arrivalTau, 0.06, 0.98);

    const effectiveSnowRelief =
      microRelief + 0.24 * (driftWave - 0.5) - (Math.abs(paintedLightSignal[i]) < 0.004 ? 0.07 : 0);
    if (isVerticalCliffFace[i]) {
      if (
        (cliffTopDist[i] <= cliffTopBand && microRelief >= 0.44) ||
        paintedLightSignal[i] >= 0.045 ||
        microRelief >= 0.68
      ) {
        toneMap[i] = 4;
      } else if (microRelief >= 0.50 || cliffBotDist[i] <= cliffBotBand) {
        toneMap[i] = 3;
      } else if (layer.thinOutline[i] === 1 || microRelief < 0.36) {
        toneMap[i] = 1;
      } else {
        toneMap[i] = 2;
      }
    } else if (isElevatedPath) {
      const isBottomOverhangFace = elevatedBotDist <= 1 && paintedLightSignal[i] < 0.015;
      const pillowRelief =
        effectiveSnowRelief +
        topEdgeWeight * 0.20 +
        (subClump - 0.5) * 0.18 -
        botEdgeWeight * 0.14;
      if (isBottomOverhangFace || isDeepPathSeam) {
        toneMap[i] = 2;
      } else if (pillowRelief >= 0.48) {
        toneMap[i] = 4;
      } else if (pillowRelief >= 0.30) {
        toneMap[i] = 3;
      } else {
        toneMap[i] = 2;
      }
    } else if (isDeepPathSeam) {
      toneMap[i] = 2;
    } else if (effectiveSnowRelief >= 0.47) {
      toneMap[i] = 4;
    } else if (effectiveSnowRelief >= 0.28) {
      toneMap[i] = 3;
    } else {
      toneMap[i] = 2;
    }
  }
}
