import { hashU, smoothValueNoise2D } from "../base/hash.js";
import {
  GroundPhaseMode,
  LayerRole,
  PropPhaseMode,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../base/types.js";
import { macroWave } from "./prop-deposition.js";
import type { PropCanopySurfaceIntrinsic } from "./prop-surface.js";

const RAD_PER_DEGREE = Math.PI / 180;
const DEFAULT_SCENE_LIGHT_DEG = 105;

/**
 * Pass 8: Unified 5-Tone 2.5D Pixel-Art Cel & Sculpted Pillow Shading.
 * Driven by `effectiveLightAngle` (custom GT override ?? auto-estimated ?? fixed overhead 105 deg),
 * strictly decoupled from `windAngleDeg`.
 */
export function shadePropOrCanopyTones(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  preset: PhasePresetConfig,
  useLayered25D: boolean,
  isBasalDrift: Uint8Array,
  stageMap: Uint8Array,
  toneMap: Uint8Array,
  salt: number,
): void {
  const {
    width,
    height,
    foreground,
    luminance,
    minLuminance,
    luminanceRange,
    thinOutline,
    normalX,
    normalY,
    normalZ,
    cavity,
  } = layer;
  const {
    compMap,
    compCelRank,
    topRun,
    botRun,
    compLedgeRows,
    smoothNy,
    contourRise,
    compIsConicalFoliage,
    hasLowerFacadeSeam,
  } = intrinsic;

  const surface = preset.surface ?? {};
  const celBandContrast = surface.celBandContrast ?? 0.55;
  const ops = preset.operators ?? {};
  const propMode = ops.propMode ?? PropPhaseMode.TopBlanket;
  const groundMode = ops.groundMode ?? GroundPhaseMode.CryoBlanket;
  const enableFractureVeins = ops.enableFractureVeins ?? false;

  const lightDeg = layer.effectiveLightAngle ?? DEFAULT_SCENE_LIGHT_DEG;
  const lRad = lightDeg * RAD_PER_DEGREE;
  const lx = Math.cos(lRad);
  const ly = Math.sin(lRad);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      if (!useLayered25D) {
        const relL = Math.max(0, Math.min(0.999, (luminance[i] - minLuminance) / luminanceRange));
        toneMap[i] = Math.min(4, Math.max(2, Math.floor(relL * 3.5) + 2));
        continue;
      }

      const nDotL = normalX[i] * lx + normalY[i] * ly + normalZ[i] * 0.42;
      const rnk = compCelRank[i];
      const isLowerCelBand = rnk < 0.36 * Math.min(1.35, celBandContrast * 1.6);
      const belowUncovered =
        y + 1 < height && (!foreground[i + width] || stageMap[i + width] === 0);
      const aboveUncovered =
        y > 0 && (!foreground[i - width] || stageMap[i - width] === 0);
      const aboveInSnow = y > 0 && foreground[i - width] && stageMap[i - width] > 0;
      const belowInSnow = y + 1 < height && foreground[i + width] && stageMap[i + width] > 0;

      if (propMode === PropPhaseMode.FoliarSenescence) {
        if (layer.role === LayerRole.Canopy) {
          const shift = ops.multiToneLitter
            ? macroWave(x * 1.15, y * 1.15, salt + 31) * 0.16
            : macroWave(x, y, salt + 31) * 0.07;
          const adj = Math.max(0, Math.min(1, rnk + shift));
          toneMap[i] = adj < 0.26 ? 0 : adj < 0.44 ? 1 : adj < 0.64 ? 2 : adj < 0.82 ? 3 : 4;
        } else {
          const cellY = (y / 2) | 0;
          const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
          const sh = hashU(cellX, cellY, 443 + salt);
          toneMap[i] = sh < 0.30 ? 2 : sh < 0.68 ? 3 : 4;
        }
      } else if (propMode === PropPhaseMode.FresnelWetSheen) {
        toneMap[i] = isBasalDrift[i]
          ? 0
          : nDotL >= 0.42 && compLedgeRows[i] <= 1.0
            ? 4
            : 3;
      } else if (propMode === PropPhaseMode.EpiphyticMoss) {
        toneMap[i] =
          isLowerCelBand || cavity[i] > 0.28 || nDotL < 0.15
            ? 1
            : nDotL >= 0.56
              ? 4
              : nDotL >= 0.36
                ? 3
                : 2;
      } else if (propMode === PropPhaseMode.AeolianDrift) {
        if (belowUncovered && aboveInSnow) toneMap[i] = 2;
        else if (nDotL < 0.20) toneMap[i] = 2;
        else if (nDotL >= 0.50 || (aboveUncovered && belowInSnow && nDotL >= 0.32)) toneMap[i] = 4;
        else toneMap[i] = 3;
      } else if (
        propMode === PropPhaseMode.TopBlanket &&
        groundMode === GroundPhaseMode.TephraCaldera
      ) {
        if (belowUncovered && aboveInSnow) toneMap[i] = 1;
        else if (nDotL < 0.22) toneMap[i] = 1;
        else if (nDotL >= 0.50 || (aboveUncovered && nDotL >= 0.34)) toneMap[i] = 3;
        else toneMap[i] = 2;
      } else if (propMode === PropPhaseMode.UpwardPetrify) {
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
          enableFractureVeins && !thinOutline[i] && rnk < 0.56 && (c1 < 0.032 || c2 < 0.026);
        if (isFractureVein || cavity[i] > 0.30 || rnk < 0.22) toneMap[i] = 0;
        else if (rnk < 0.40) toneMap[i] = 1;
        else if (rnk < 0.62) toneMap[i] = 2;
        else if (rnk < 0.82) toneMap[i] = 3;
        else toneMap[i] = 4;
      } else if (propMode === PropPhaseMode.UpwardPyrolysis) {
        const e1 = Math.abs(
          smoothValueNoise2D(
            (x * 0.87 + y * 0.49) / 7.2,
            (-x * 0.49 + y * 0.87) / 7.2,
            863 + salt,
          ) - 0.5,
        );
        const isFractureEmber = enableFractureVeins && !thinOutline[i] && rnk < 0.52 && e1 < 0.036;
        const isEmberCrevice =
          !thinOutline[i] &&
          (isFractureEmber ||
            cavity[i] > 0.28 ||
            (rnk < 0.28 && hashU(x >> 1, y >> 1, 751 + salt) < 0.22));
        toneMap[i] = isEmberCrevice ? 3 : rnk < 0.36 ? 0 : rnk < 0.70 ? 1 : 2;
      } else if (isBasalDrift[i]) {
        const aboveInDrift = y > 0 && isBasalDrift[i - width] === 1;
        toneMap[i] = botRun[i] <= 1 ? 4 : aboveInDrift ? 3 : 2;
      } else {
        const isBottomLip = belowUncovered && aboveInSnow;
        const isTopCrest = aboveUncovered && belowInSnow;
        const isConicalPix = compMap[i] >= 0 && compIsConicalFoliage[compMap[i]] === 1;
        const isVerticalFlankSnow =
          !isConicalPix && smoothNy[i] < 0.06 && !hasLowerFacadeSeam[i] && contourRise[i] < 4;
        const litScore = nDotL + (rnk - 0.5) * 0.22 * celBandContrast;
        if (isConicalPix) {
          if (aboveUncovered || topRun[i] <= 2 || litScore >= 0.34) {
            toneMap[i] = 4;
          } else if (isBottomLip && litScore < 0.06) {
            toneMap[i] = 2;
          } else {
            toneMap[i] = 3;
          }
        } else if (isVerticalFlankSnow) {
          const innerCore =
            !belowUncovered &&
            aboveInSnow &&
            x > 0 &&
            x < width - 1 &&
            stageMap[i - 1] > 0 &&
            stageMap[i + 1] > 0;
          if (litScore < 0.18) {
            toneMap[i] = 1;
          } else if (innerCore && litScore >= 0.52) {
            toneMap[i] = 3;
          } else {
            toneMap[i] = 2;
          }
        } else if (isBottomLip) {
          toneMap[i] = litScore < 0.14 ? 1 : 2;
        } else if (litScore < 0.08) {
          toneMap[i] = 1;
        } else if (litScore < 0.26 || isLowerCelBand) {
          toneMap[i] = 2;
        } else if (
          litScore >= 0.48 ||
          (isTopCrest && litScore >= 0.28) ||
          (compLedgeRows[i] <= 1.8 && litScore >= 0.24)
        ) {
          toneMap[i] = 4;
        } else {
          toneMap[i] = 3;
        }
      }
    }
  }
}
