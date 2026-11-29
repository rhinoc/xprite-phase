import { UINT8_MAX } from "@xprite/lighter";
import { hashU, smoothValueNoise2D } from "../base/hash.js";
import {
  ExtrudeKind,
  GroundPhaseMode,
  LayerRole,
  PropPhaseMode,
  type LayerGBuffer25D,
  type LayerPhaseBake,
  type Rgba,
  type ScenePhaseBake,
} from "../base/types/index.js";
import type { WaterShadeResult } from "./water-shader.js";

function packRgb(c: Rgba): number {
  return (c[0] << 16) | (c[1] << 8) | c[2];
}

/**
 * Write an exterior morphological pixel (lifted outline, extruded cap, overhang filament, or surface tuft).
 */
export function writeExtrudePixelToTarget(
  scene: ScenePhaseBake,
  layer: LayerGBuffer25D,
  bake: LayerPhaseBake,
  idx: number,
  stage: number,
  accumProgress: number,
  outData: Uint8ClampedArray,
  compPackedRgb: Int32Array,
  compNx: Float32Array,
  compNy: Float32Array,
  compNz: Float32Array,
): void {
  const { preset } = scene;
  const ops = preset.operators ?? {};
  const extKind = bake.extrudeKind[idx];
  const extRank = bake.extrudeRank[idx];
  const activeByRank =
    extRank > 0
      ? accumProgress >= extRank / 254.0 && accumProgress > 0.001
      : bake.extrudeStage[idx] <= stage;
  if (extKind === ExtrudeKind.None || !activeByRank) {
    return;
  }
  let col: Rgba;
  if (extKind === ExtrudeKind.LiftedOutline) {
    col = layer.dominantOutlineColor;
  } else if (extKind === ExtrudeKind.OverhangFilament) {
    if (ops.enableTaperedDrips && bake.extrudeTone[idx] === 4) {
      const oc = preset.overhangColor;
      const rc = preset.rimColor;
      col = [
        Math.round(oc[0] * 0.72 + rc[0] * 0.28),
        Math.round(oc[1] * 0.72 + rc[1] * 0.28),
        Math.round(oc[2] * 0.72 + rc[2] * 0.28),
        255,
      ];
    } else {
      col = preset.overhangColor;
    }
  } else {
    col = preset.overlayRamp[bake.extrudeTone[idx]];
  }
  const at = idx * 4;
  outData[at] = col[0];
  outData[at + 1] = col[1];
  outData[at + 2] = col[2];
  outData[at + 3] = UINT8_MAX;
  compPackedRgb[idx] = packRgb(col);
  compNx[idx] = 0;
  compNy[idx] = extKind === ExtrudeKind.OverhangFilament ? -0.3 : 0.65;
  compNz[idx] = 0.75;
}

/**
 * Evaluate peripheral silhouette ash-crumble erosion on dissolvable 2.5D layers (and elevated paths).
 * Returns `true` if the pixel was eroded away (emitting a spark pixel if on the frontier).
 */
export function tryErodeDissolvablePixel(
  scene: ScenePhaseBake,
  layer: LayerGBuffer25D,
  bake: LayerPhaseBake,
  idx: number,
  accumProgress: number,
  rankNorm: number,
  inPhaseMask: boolean,
  isGroundOrPath: boolean,
  outData: Uint8ClampedArray,
  compPackedRgb: Int32Array,
): boolean {
  const { width, preset, coupling } = scene;
  const ops = preset.operators ?? {};
  const st = bake.stageMap[idx];
  const isElevatedPath =
    Boolean(ops.erodeElevatedPaths) &&
    layer.role === LayerRole.Path &&
    (bake.elevatedPathMask ? bake.elevatedPathMask[idx] === 1 : coupling.groundMask[idx] === 0);
  const isDissolvableLayer =
    (!isGroundOrPath && layer.role !== LayerRole.Water && layer.role !== LayerRole.Backdrop) ||
    isElevatedPath;
  if (
    !inPhaseMask ||
    !preset.erodeOnFinalStage ||
    !isDissolvableLayer ||
    st === 0 ||
    bake.continuousRank[idx] >= UINT8_MAX ||
    accumProgress <= 0.05
  ) {
    return false;
  }

  const delta = accumProgress - rankNorm;
  const silDist = layer.silhouetteDistance[idx];
  const maxErodeDist = 1.5 + Math.max(0, delta - 0.05) * 44.0;
  if (delta <= 0.055 || silDist > maxErodeDist) {
    return false;
  }

  const x = idx % width;
  const y = (idx / width) | 0;
  const rowCell = y >> 1;
  const brickX = (x + (rowCell & 1) * 2) >> 1;
  const diamondParity = ((x + y) & 1) * 0.012;
  const cellH = hashU(brickX, rowCell, 709);
  const erodeThreshold = 0.055 + silDist * 0.015 + cellH * 0.055 + diamondParity;
  if (delta < erodeThreshold) {
    return false;
  }

  if (delta < erodeThreshold + 0.030 && cellH < 0.34 && ((x + y) & 1) === 0) {
    const sparkCol = delta < erodeThreshold + 0.014 ? preset.rimColor : preset.overlayRamp[4];
    const dstAt = idx * 4;
    outData[dstAt] = sparkCol[0];
    outData[dstAt + 1] = sparkCol[1];
    outData[dstAt + 2] = sparkCol[2];
    outData[dstAt + 3] = UINT8_MAX;
    compPackedRgb[idx] = packRgb(sparkCol);
  }
  return true;
}

/**
 * Evaluate non-water (and synchronized-wavefront water) phase overlay shading:
 * CryoBlanket, Pyrolysis, WetFilm, Moss, Petrify, TephraCaldera, AeolianSand, and micro-transitions.
 */
export function evaluateSurfaceOverlayPixel(
  scene: ScenePhaseBake,
  layer: LayerGBuffer25D,
  bake: LayerPhaseBake,
  idx: number,
  basePacked: number,
  accumProgress: number,
  rankNorm: number,
  isGroundOrPath: boolean,
  isSynchronizedWavefront: boolean,
  time: number,
  out: WaterShadeResult,
): void {
  const { width, preset, coupling } = scene;
  const ops = preset.operators ?? {};
  const groundMode = ops.groundMode ?? GroundPhaseMode.CryoBlanket;
  const propMode = ops.propMode ?? PropPhaseMode.TopBlanket;
  const st = bake.stageMap[idx];

  let packed = basePacked;
  let overlayNormalKind: 0 | 1 | 2 = 0;

  const isSyncWater = layer.role === LayerRole.Water && isSynchronizedWavefront;
  const isGroundOrSyncWater = isGroundOrPath || isSyncWater;
  const isPyrolysisMode = isGroundOrSyncWater
    ? groundMode === GroundPhaseMode.PyrolysisWavefront
    : propMode === PropPhaseMode.UpwardPyrolysis;
  const isPetrifyMode = isGroundOrSyncWater
    ? groundMode === GroundPhaseMode.GeodesicWavefront
    : propMode === PropPhaseMode.UpwardPetrify;
  const isCryoMode = isGroundOrPath
    ? groundMode === GroundPhaseMode.CryoBlanket
    : isSyncWater
      ? false
      : propMode === PropPhaseMode.TopBlanket;
  const isWetFilmMode = isGroundOrPath
    ? groundMode === GroundPhaseMode.PorousWetFilm
    : isSyncWater
      ? false
      : propMode === PropPhaseMode.FresnelWetSheen;
  const isMossMode = isGroundOrPath
    ? groundMode === GroundPhaseMode.BryophyteCarpet
    : isSyncWater
      ? false
      : propMode === PropPhaseMode.EpiphyticMoss;

  const frostBandWidth = isPyrolysisMode ? 0.075 : isGroundOrPath ? 0.078 : 0;
  const delta = accumProgress - rankNorm;

  if (delta >= 0) {
    const rimThreshold = isPetrifyMode
      ? 0.018
      : isPyrolysisMode
        ? isGroundOrPath
          ? 0.015
          : 0.022
        : 0;
    const isAdvancingRim = rimThreshold > 0 && delta < rimThreshold && accumProgress < 0.96;

    let toneIdx = bake.toneMap[idx];
    if (isCryoMode && isGroundOrPath && delta < 0.13 && toneIdx === 4) {
      toneIdx = 3;
    }

    if (isCryoMode && scene.layeredCoupling && isGroundOrPath) {
      const ao = coupling.contactAo[idx] + coupling.shelter[idx] * 0.20;
      if (ao > 0.24) {
        toneIdx = Math.max(2, toneIdx - 1);
      }
    }

    let col = isAdvancingRim
      ? preset.rimColor
      : isGroundOrPath &&
          groundMode === GroundPhaseMode.TephraCaldera &&
          toneIdx === 4 &&
          bake.continuousRank[idx] <= 22
        ? preset.rimColor
        : preset.overlayRamp[toneIdx];

    if (isCryoMode && isGroundOrPath && !isAdvancingRim && accumProgress < 0.96 && delta < 0.085) {
      const curR = (packed >>> 16) & UINT8_MAX;
      const curG = (packed >>> 8) & UINT8_MAX;
      const curB = packed & UINT8_MAX;
      const snowAlpha = 0.66 + 0.34 * (delta / 0.085);
      col = [
        Math.round(curR * (1 - snowAlpha) + col[0] * snowAlpha),
        Math.round(curG * (1 - snowAlpha) + col[1] * snowAlpha),
        Math.round(curB * (1 - snowAlpha) + col[2] * snowAlpha),
        255,
      ];
    }

    if (isPyrolysisMode && !isAdvancingRim) {
      const curR = (packed >>> 16) & UINT8_MAX;
      const curG = (packed >>> 8) & UINT8_MAX;
      const curB = packed & UINT8_MAX;
      const orangeEnd = isGroundOrPath ? 0.036 : 0.052;
      const crimsonEnd = isGroundOrPath ? 0.064 : 0.092;
      if (delta < orangeEnd) {
        const fc = preset.overlayRamp[4];
        col = [
          Math.round(fc[0] * 0.85 + curR * 0.15),
          Math.round(fc[1] * 0.85 + curG * 0.15),
          Math.round(fc[2] * 0.85 + curB * 0.15),
          255,
        ];
      } else if (delta < crimsonEnd) {
        const cc = preset.overlayRamp[3];
        col = [
          Math.round(cc[0] * 0.82 + curR * 0.18),
          Math.round(cc[1] * 0.82 + curG * 0.18),
          Math.round(cc[2] * 0.82 + curB * 0.18),
          255,
        ];
      } else {
        const baseCol = preset.overlayRamp[toneIdx];
        if (toneIdx === 3) {
          const pulse = 0.72 + 0.28 * Math.sin(time * 3.8 + (idx % 97) * 0.35);
          col = [
            Math.min(255, Math.round(baseCol[0] * pulse + 22)),
            Math.min(255, Math.round(baseCol[1] * pulse * 1.15)),
            Math.min(255, Math.round(baseCol[2] * pulse)),
            255,
          ];
        } else {
          col = [
            Math.round(baseCol[0] * 0.90 + curR * 0.10),
            Math.round(baseCol[1] * 0.90 + curG * 0.10),
            Math.round(baseCol[2] * 0.90 + curB * 0.10),
            255,
          ];
        }
      }
    }

    if (isWetFilmMode) {
      const curR = (packed >>> 16) & UINT8_MAX;
      const curG = (packed >>> 8) & UINT8_MAX;
      const curB = packed & UINT8_MAX;
      if (isGroundOrPath) {
        if (toneIdx === 0) {
          col = [
            Math.round(curR * 0.72),
            Math.round(curG * 0.74),
            Math.round(curB * 0.80),
            255,
          ];
        } else if (toneIdx >= 3) {
          const sheenAlpha = toneIdx === 4 ? 0.38 : 0.24;
          col = [
            Math.round(curR * (1 - sheenAlpha) + col[0] * sheenAlpha),
            Math.round(curG * (1 - sheenAlpha) + col[1] * sheenAlpha),
            Math.round(curB * (1 - sheenAlpha) + col[2] * sheenAlpha),
            255,
          ];
        } else {
          const skyWeight = toneIdx === 2 ? 0.42 : 0.26;
          const groundWeight = (1.0 - skyWeight) * 0.88;
          let pr = Math.round(curR * groundWeight + col[0] * skyWeight);
          let pg = Math.round(curG * groundWeight + col[1] * skyWeight);
          let pb = Math.round(curB * groundWeight + col[2] * skyWeight);
          if (st >= 3 && toneIdx === 2) {
            const x = idx % width;
            const y = (idx / width) | 0;
            const cellSize = 22;
            const gx = (x / cellSize) | 0;
            const gy = (y / cellSize) | 0;
            const seed = hashU(gx, gy, 607);
            if (seed < 0.45) {
              const rx = gx * cellSize + 5 + Math.floor(hashU(gx, gy, 613) * (cellSize - 10));
              const ry = gy * cellSize + 5 + Math.floor(hashU(gx, gy, 619) * (cellSize - 10));
              const dx = x - rx;
              const dy = y - ry;
              const phase = (time * 0.6 + seed * 4.1) % 1.0;
              if (
                (phase < 0.22 && dx === 0 && dy === 0) ||
                (phase >= 0.22 && phase < 0.56 && Math.abs(dx) <= 2 && Math.abs(dx) >= 1 && dy === 0)
              ) {
                const rCol = preset.overlayRamp[4];
                pr = Math.round(pr * 0.42 + rCol[0] * 0.58);
                pg = Math.round(pg * 0.42 + rCol[1] * 0.58);
                pb = Math.round(pb * 0.42 + rCol[2] * 0.58);
              }
            }
          }
          col = [pr, pg, pb, 255];
        }
      } else {
        if (toneIdx <= 1) {
          col = [
            Math.round(curR * 0.72),
            Math.round(curG * 0.74),
            Math.round(curB * 0.80),
            255,
          ];
        } else {
          const sheenAlpha = toneIdx === 4 ? 0.48 : 0.34;
          col = [
            Math.round(curR * (1 - sheenAlpha) + col[0] * sheenAlpha),
            Math.round(curG * (1 - sheenAlpha) + col[1] * sheenAlpha),
            Math.round(curB * (1 - sheenAlpha) + col[2] * sheenAlpha),
            255,
          ];
        }
      }
    } else if (isMossMode) {
      const curR = (packed >>> 16) & UINT8_MAX;
      const curG = (packed >>> 8) & UINT8_MAX;
      const curB = packed & UINT8_MAX;
      const mossWeight = delta < 0.08 ? 0.68 : 0.82;
      col = [
        Math.round(curR * (1 - mossWeight) + col[0] * mossWeight),
        Math.round(curG * (1 - mossWeight) + col[1] * mossWeight),
        Math.round(curB * (1 - mossWeight) + col[2] * mossWeight),
        255,
      ];
    }

    packed = packRgb(col);
    if (
      isCryoMode ||
      isMossMode ||
      (isGroundOrPath && groundMode === GroundPhaseMode.AeolianSand)
    ) {
      overlayNormalKind = 1;
    }
  } else if (delta >= -frostBandWidth && (isCryoMode || isPyrolysisMode)) {
    const curR = (packed >>> 16) & UINT8_MAX;
    const curG = (packed >>> 8) & UINT8_MAX;
    const curB = packed & UINT8_MAX;
    const bandT = (delta + frostBandWidth) / frostBandWidth;
    if (isPyrolysisMode) {
      const charTarget = preset.overlayRamp[0];
      const charStrength = bandT * bandT * 0.78;
      const fr = Math.round(curR * (1 - charStrength * 0.78) + charTarget[0] * charStrength * 0.45);
      const fg = Math.round(curG * (1 - charStrength * 0.86) + charTarget[1] * charStrength * 0.45);
      const fb = Math.round(curB * (1 - charStrength * 0.88) + charTarget[2] * charStrength * 0.45);
      packed = (fr << 16) | (fg << 8) | fb;
    } else {
      const x = idx % width;
      const y = (idx / width) | 0;
      const clumpN = smoothValueNoise2D(x / 2.2, y / 2.0, 701);
      const grainN = hashU(x, y, 719);
      const organicThresh = 0.56 * clumpN + 0.44 * grainN;
      if (bandT * 0.96 > organicThresh) {
        const frostCol = preset.overlayRamp[bandT > 0.68 ? 3 : 2];
        const frostAlpha = 0.24 + bandT * 0.34;
        const fr = Math.round(curR * (1 - frostAlpha) + frostCol[0] * frostAlpha);
        const fg = Math.round(curG * (1 - frostAlpha) + frostCol[1] * frostAlpha);
        const fb = Math.round(curB * (1 - frostAlpha) + frostCol[2] * frostAlpha);
        packed = (fr << 16) | (fg << 8) | fb;
      }
    }
  }

  out.packed = packed;
  out.overlayNormalKind = overlayNormalKind;
}
