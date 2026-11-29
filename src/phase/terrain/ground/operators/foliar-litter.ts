import { hashU } from "../../../../base/hash.js";
import { GroundPhaseOperator, type GroundPixelContext } from "./base.js";

/**
 * Discrete Foliar Litter (`GroundPhaseMode.FoliarLitter`):
 * fallen leaf / petal cellular clusters in wind-eddy traps, road gutters, cliff feet, and shore banks.
 */
export class FoliarLitterOperator extends GroundPhaseOperator {
  evaluatePixel(ctx: GroundPixelContext): void {
    const {
      intrinsic,
      x,
      y,
      i,
      driftWave,
      sh,
      ao,
      path,
      roadClearance,
      multiToneLitter,
      salt,
      toneMap,
    } = ctx;
    const { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater } = intrinsic;
    if (isVerticalCliffFace[i] && cliffBotDist[i] > 3 && cliffTopDist[i] > 2) {
      return;
    }

    const cellY = (y / 2) | 0;
    const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
    const cellHash = hashU(cellX, cellY, 101 + salt);
    const pixHash = hashU(x, y, 137 + salt);

    const roadGutter =
      path > 0.05 && path < 0.65 ? 0.34 : path >= 0.65 ? -0.28 * roadClearance : 0;
    const cliffFootTrap = isVerticalCliffFace[i] && cliffBotDist[i] <= 3 ? 0.45 : 0;
    const nearShore = distToWater[i] < 12 ? (1.0 - distToWater[i] / 12.0) * 0.28 : 0;
    const eddyTrap =
      0.65 * Math.min(1.0, sh * 1.4) + 0.75 * ao + roadGutter + cliffFootTrap + nearShore;

    const maxDensity = Math.max(
      0.025,
      Math.min(0.36, 0.045 + 0.34 * eddyTrap + 0.08 * (driftWave - 0.5)),
    );
    if (cellHash > maxDensity || pixHash > 0.74) {
      return;
    }

    const tau = (cellHash / Math.max(0.04, maxDensity)) * 0.88;
    this.writeStageAndRank(ctx, tau, 0.05, 0.95, 0.26, 0.50, 0.74);

    const speciesHash = hashU(cellX, cellY, 193 + salt);
    if (multiToneLitter) {
      toneMap[i] =
        speciesHash < 0.22
          ? 1
          : speciesHash < 0.52
            ? 2
            : speciesHash < 0.80
              ? 3
              : 4;
    } else {
      toneMap[i] = pixHash < 0.25 ? 2 : speciesHash < 0.60 ? 3 : 4;
    }
  }
}
