import { UINT8_MAX } from "@xprite/lighter";
import { hashU } from "../base/hash.js";
import {
  WaterPhaseMode,
  type LayerPhaseBake,
  type Rgba,
  type ScenePhaseBake,
} from "../base/types/index.js";

function packRgb(c: Rgba): number {
  return (c[0] << 16) | (c[1] << 8) | c[2];
}

export interface WaterShadeResult {
  packed: number;
  overlayNormalKind: 0 | 1 | 2;
}

/**
 * Evaluate water-body pixel shading for non-synchronized water modes
 * (`RainRipples`, `StefanFreeze`, `MagmaCrust`, `DroughtRecession`, `ShorelineMat`, `FloatingLitter`).
 */
export function evaluateWaterPixel(
  scene: ScenePhaseBake,
  bake: LayerPhaseBake,
  waterMode: WaterPhaseMode,
  idx: number,
  basePacked: number,
  stage: number,
  frontProgress: number,
  time: number,
  out: WaterShadeResult,
): void {
  const { width, preset, coupling } = scene;
  const st = bake.stageMap[idx];
  let packed = basePacked;
  let overlayNormalKind: 0 | 1 | 2 = 0;

  const maxD = Math.max(1.0, coupling.maxShoreDistance);
  const frontScale =
    waterMode === WaterPhaseMode.DroughtRecession
      ? Math.min(18.0, maxD * 0.42)
      : waterMode === WaterPhaseMode.ShorelineMat
        ? Math.min(11.0, maxD * 0.36)
        : waterMode === WaterPhaseMode.MagmaCrust
          ? maxD * 1.48 + 4.0
          : maxD + 2.5;
  const waterFrontProgress =
    waterMode === WaterPhaseMode.StefanFreeze
      ? Math.pow(Math.max(0, (frontProgress - 0.22) / 0.78), 1.45)
      : frontProgress;
  const front = waterFrontProgress * frontScale;
  const d = (bake.continuousRank[idx] / 240.0) * maxD;

  if (waterMode === WaterPhaseMode.RainRipples) {
    if (frontProgress > 0.001) {
      const x = idx % width;
      const y = (idx / width) | 0;
      const curR = (packed >>> 16) & UINT8_MAX;
      const curG = (packed >>> 8) & UINT8_MAX;
      const curB = packed & UINT8_MAX;
      const baseWater = preset.waterRamp[1];
      const wetTint = Math.min(1.0, frontProgress * 2.5) * 0.70;
      let col: Rgba = [
        Math.round(curR * (1 - wetTint) + baseWater[0] * wetTint),
        Math.round(curG * (1 - wetTint) + baseWater[1] * wetTint),
        Math.round(curB * (1 - wetTint) + baseWater[2] * wetTint),
        255,
      ];
      if (frontProgress > 0.05 && coupling.shoreDistance[idx] >= 2.0) {
        const cellSize = 18;
        const gx = (x / cellSize) | 0;
        const gy = (y / cellSize) | 0;
        const seed = hashU(gx, gy, 503);
        if (seed <= 0.32 + 0.45 * frontProgress) {
          const rx = gx * cellSize + 5 + Math.floor(hashU(gx, gy, 509) * (cellSize - 10));
          const ry = gy * cellSize + 4 + Math.floor(hashU(gx, gy, 521) * (cellSize - 8));
          const dx = x - rx;
          const dy = y - ry;
          const phase = (time * 1.15 + seed * 3.7) % 1.0;
          if (phase < 0.20) {
            if ((dx === 0 && dy === 0) || (Math.abs(dx) === 1 && dy === -1)) {
              col = preset.waterRamp[4];
            }
          } else if (phase < 0.52) {
            if ((Math.abs(dx) <= 1 && Math.abs(dy) === 1) || (Math.abs(dx) === 2 && dy === 0)) {
              col = preset.waterRamp[3];
            }
          } else if (phase < 0.80) {
            if ((Math.abs(dx) === 3 && dy === 0) || (Math.abs(dx) <= 1 && Math.abs(dy) === 1)) {
              const arcCol = preset.waterRamp[3];
              col = [
                Math.round(col[0] * 0.45 + arcCol[0] * 0.55),
                Math.round(col[1] * 0.45 + arcCol[1] * 0.55),
                Math.round(col[2] * 0.45 + arcCol[2] * 0.55),
                255,
              ];
            }
          }
        }
      }
      packed = packRgb(col);
    }
  } else if (st > 0 && waterFrontProgress > 0.001 && d < front) {
    const curR = (packed >>> 16) & UINT8_MAX;
    const curG = (packed >>> 8) & UINT8_MAX;
    const curB = packed & UINT8_MAX;
    const toneIdx = bake.toneMap[idx];
    let col: Rgba = preset.waterRamp[toneIdx];
    const upCol = preset.waterRamp[Math.min(4, toneIdx + 1)];

    const hasContinuousFrontRim = waterMode !== WaterPhaseMode.FloatingLitter;
    const rimWidth =
      waterMode === WaterPhaseMode.DroughtRecession || waterMode === WaterPhaseMode.ShorelineMat
        ? 0.95
        : 1.15;
    const isFrontRim =
      hasContinuousFrontRim &&
      Math.abs(d - front) < rimWidth &&
      d > 0.9 &&
      waterFrontProgress < 0.97;
    if (isFrontRim) {
      col = preset.rimColor;
    } else if (waterMode === WaterPhaseMode.MagmaCrust) {
      const isCrack =
        bake.crackMap[idx] > 0 && (frontProgress - 0.18) / 0.82 >= bake.crackMap[idx] / 250.0;
      if (isCrack) {
        col = bake.crackMap[idx] < 92 ? preset.waterRamp[4] : preset.waterRamp[1];
      } else {
        const reliefAlpha = toneIdx === 3 ? 0.18 : 0.24;
        col = [
          Math.round(col[0] * (1 - reliefAlpha) + curR * reliefAlpha),
          Math.round(col[1] * (1 - reliefAlpha) + curG * reliefAlpha),
          Math.round(col[2] * (1 - reliefAlpha) + curB * reliefAlpha),
          255,
        ];
      }
    } else if (waterMode === WaterPhaseMode.DroughtRecession) {
      if (
        bake.crackMap[idx] > 0 &&
        (frontProgress - 0.35) / 0.65 >= bake.crackMap[idx] / 250.0
      ) {
        col = preset.waterRamp[0];
      } else {
        col = [
          Math.round(col[0] * 0.82 + curR * 0.18),
          Math.round(col[1] * 0.82 + curG * 0.18),
          Math.round(col[2] * 0.82 + curB * 0.18),
          255,
        ];
      }
    } else if (hasContinuousFrontRim) {
      if (waterMode === WaterPhaseMode.StefanFreeze) {
        const isCrack =
          bake.crackMap[idx] > 0 &&
          waterFrontProgress >= 0.36 &&
          (waterFrontProgress - 0.36) / 0.64 >= bake.crackMap[idx] / 250.0;
        if (isCrack && toneIdx <= 2) {
          const crackCol = preset.waterRamp[0];
          col = [
            Math.round(col[0] * 0.42 + crackCol[0] * 0.58),
            Math.round(col[1] * 0.42 + crackCol[1] * 0.58),
            Math.round(col[2] * 0.42 + crackCol[2] * 0.58),
            255,
          ];
        }
        const reliefAlpha = toneIdx >= 4 ? 0.06 : toneIdx === 3 ? 0.12 : 0.20;
        col = [
          Math.round(col[0] * (1 - reliefAlpha) + curR * reliefAlpha),
          Math.round(col[1] * (1 - reliefAlpha) + curG * reliefAlpha),
          Math.round(col[2] * (1 - reliefAlpha) + curB * reliefAlpha),
          255,
        ];
      } else {
        if (st > 0 && st <= Math.max(0, stage - 1)) {
          col = upCol;
        }
        col = [
          Math.round(col[0] * 0.80 + curR * 0.20),
          Math.round(col[1] * 0.80 + curG * 0.20),
          Math.round(col[2] * 0.80 + curB * 0.20),
          255,
        ];
      }
    }

    const frontMargin = front - d;
    if (hasContinuousFrontRim && frontMargin < 2.2 && waterFrontProgress < 0.96) {
      const blendT = Math.max(0.25, Math.min(1.0, (frontMargin + 0.4) / 2.6));
      col = [
        Math.round(curR * (1 - blendT) + col[0] * blendT),
        Math.round(curG * (1 - blendT) + col[1] * blendT),
        Math.round(curB * (1 - blendT) + col[2] * blendT),
        255,
      ];
    }
    packed = packRgb(col);
    if (waterMode === WaterPhaseMode.StefanFreeze || waterMode === WaterPhaseMode.MagmaCrust) {
      overlayNormalKind = 2;
    }
  } else if (waterMode === WaterPhaseMode.DroughtRecession && frontProgress > 0.01) {
    const curR = (packed >>> 16) & UINT8_MAX;
    const curG = (packed >>> 8) & UINT8_MAX;
    const curB = packed & UINT8_MAX;
    const x = idx % width;
    const y = (idx / width) | 0;
    const shoreProx = Math.max(0, 1.0 - Math.max(0, d - front) / Math.max(8.0, maxD * 0.45));
    const siltStreak = 0.5 + 0.5 * Math.sin(x * 0.16 + y * 0.10 + time * 0.35);
    const turbidity = Math.min(
      0.86,
      frontProgress * (0.64 + 0.24 * shoreProx + 0.08 * siltStreak),
    );
    const siltDark = preset.waterRamp[0];
    const siltMid = preset.waterRamp[1];
    const curLum = (0.299 * curR + 0.587 * curG + 0.114 * curB) / 255;
    const shade = 0.66 + 0.54 * curLum;
    const targetR = Math.min(255, Math.round((siltDark[0] * 0.38 + siltMid[0] * 0.62 + 6) * shade));
    const targetG = Math.min(255, Math.round((siltDark[1] * 0.38 + siltMid[1] * 0.62 + 8) * shade));
    const targetB = Math.min(255, Math.round((siltDark[2] * 0.55 + siltMid[2] * 0.45) * shade));
    packed = packRgb([
      Math.round(curR * (1 - turbidity) + targetR * turbidity),
      Math.round(curG * (1 - turbidity) + targetG * turbidity),
      Math.round(curB * (1 - turbidity) + targetB * turbidity),
      255,
    ]);
  } else if (waterMode === WaterPhaseMode.ShorelineMat && frontProgress > 0.01) {
    const curR = (packed >>> 16) & UINT8_MAX;
    const curG = (packed >>> 8) & UINT8_MAX;
    const curB = packed & UINT8_MAX;
    const x = idx % width;
    const y = (idx / width) | 0;
    const shoreProx = Math.max(0, 1.0 - Math.max(0, d - front) / Math.max(10.0, maxD * 0.50));
    const algaeDrift =
      0.5 +
      0.5 *
        Math.sin(x * 0.11 - y * 0.08 + Math.cos(x * 0.05 + y * 0.09) * 1.4 + time * 0.18);
    const murk = Math.min(
      0.84,
      frontProgress * (0.58 + 0.24 * shoreProx + 0.08 * algaeDrift),
    );
    const pondDeep = preset.waterRamp[0];
    const pondMid = preset.waterRamp[1];
    const pondMoss = preset.waterRamp[2];
    const curLum = (0.299 * curR + 0.587 * curG + 0.114 * curB) / 255;
    const shade = 0.72 + 0.56 * curLum;
    const nearMix = 0.35 * shoreProx + 0.25 * algaeDrift;
    const targetR = Math.min(
      255,
      Math.round((pondDeep[0] * 0.45 + pondMid[0] * (0.55 - nearMix) + pondMoss[0] * nearMix) * shade),
    );
    const targetG = Math.min(
      255,
      Math.round((pondDeep[1] * 0.40 + pondMid[1] * (0.60 - nearMix) + pondMoss[1] * nearMix) * shade),
    );
    const targetB = Math.min(
      255,
      Math.round((pondDeep[2] * 0.45 + pondMid[2] * (0.55 - nearMix) + pondMoss[2] * nearMix) * shade),
    );
    packed = packRgb([
      Math.round(curR * (1 - murk) + targetR * murk),
      Math.round(curG * (1 - murk) + targetG * murk),
      Math.round(curB * (1 - murk) + targetB * murk),
      255,
    ]);
  }

  out.packed = packed;
  out.overlayNormalKind = overlayNormalKind;
}
