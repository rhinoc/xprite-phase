import { exactEuclideanDistanceTransform } from "../base/edt.js";
import { hashU } from "../base/hash.js";
import { boxMeanSeparable } from "../base/integral-image.js";
import {
  GroundPhaseMode,
  LayerRole,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../base/types.js";
import { rgbToOklab } from "../palette/oklab.js";

const RAD_PER_DEGREE = Math.PI / 180;

export interface GroundSurfaceIntrinsic {
  readonly isVerticalCliffFace: Uint8Array;
  readonly cliffTopDist: Uint8Array;
  readonly cliffBotDist: Uint8Array;
  readonly distToWater: Float32Array;
}

/**
 * Precompute the 2.5D south-facing cliff facade mask, vertical cliff-top / cliff-foot distances,
 * and exact Euclidean distance from land pixels to the nearest water pixel.
 */
export function analyzeGroundSurfaceIntrinsic(
  layer: LayerGBuffer25D,
  coupling: CrossLayerCoupling,
): GroundSurfaceIntrinsic {
  const { width, height, foreground, pixels, paintedLightSignal } = layer;
  const count = width * height;
  const isVerticalCliffFace = new Uint8Array(count);
  const cliffTopDist = new Uint8Array(count);
  const cliffBotDist = new Uint8Array(count);
  let hasAnyWater = false;
  for (let i = 0; i < count; i++) {
    if (coupling.waterMask[i]) {
      hasAnyWater = true;
      break;
    }
  }
  const distToWater = hasAnyWater
    ? exactEuclideanDistanceTransform(width, height, (i) => coupling.waterMask[i] === 1)
    : new Float32Array(count).fill(999);

  if (layer.role !== LayerRole.Ground) {
    return { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater };
  }

  const data = pixels.data;
  const pixL = new Float32Array(count);
  const pixA = new Float32Array(count);
  const pixB = new Float32Array(count);

  const BINS = 8;
  const binCounts = new Int32Array(BINS * BINS);
  const binSumL = new Float64Array(BINS * BINS);
  const binSumA = new Float64Array(BINS * BINS);
  const binSumB = new Float64Array(BINS * BINS);
  let bestBin = 0;
  let bestCount = -1;

  for (let i = 0; i < count; i++) {
    if (!foreground[i]) continue;
    const at = i * 4;
    const [L, a, b] = rgbToOklab(data[at], data[at + 1], data[at + 2]);
    pixL[i] = L;
    pixA[i] = a;
    pixB[i] = b;

    const y = (i / width) | 0;
    if (
      y >= height >> 2 &&
      !coupling.waterMask[i] &&
      coupling.pathMask[i] < 0.12 &&
      Math.abs(paintedLightSignal[i]) < 0.045
    ) {
      const bx = Math.max(0, Math.min(BINS - 1, Math.floor(((a + 0.2) / 0.4) * BINS)));
      const by = Math.max(0, Math.min(BINS - 1, Math.floor(((b + 0.2) / 0.4) * BINS)));
      const bIdx = by * BINS + bx;
      binCounts[bIdx]++;
      binSumL[bIdx] += L;
      binSumA[bIdx] += a;
      binSumB[bIdx] += b;
      if (binCounts[bIdx] > bestCount) {
        bestCount = binCounts[bIdx];
        bestBin = bIdx;
      }
    }
  }

  const bgL = bestCount > 0 ? binSumL[bestBin] / bestCount : 0.65;
  const bgA = bestCount > 0 ? binSumA[bestBin] / bestCount : -0.06;
  const bgB = bestCount > 0 ? binSumB[bestBin] / bestCount : 0.08;

  const isBaseTerrainAt = (idx: number): boolean => {
    const dL = pixL[idx] - bgL;
    const dA = pixA[idx] - bgA;
    const dB = pixB[idx] - bgB;
    return Math.sqrt(0.28 * dL * dL + dA * dA + dB * dB) <= 0.056;
  };

  for (let x = 0; x < width; x++) {
    let runStart = -1;
    for (let y = 0; y <= height; y++) {
      const i = y * width + x;
      const isElevated = y < height && foreground[i] && !isBaseTerrainAt(i);
      if (isElevated) {
        if (runStart < 0) runStart = y;
      } else if (runStart >= 0) {
        const runLen = y - runStart;
        if (runLen >= 11 && y < height - 6) {
          let baseBelow = 0;
          const checkEnd = Math.min(height, y + 10);
          for (let gy = y; gy < checkEnd; gy++) {
            const gi = gy * width + x;
            if (foreground[gi] && isBaseTerrainAt(gi)) {
              baseBelow++;
            }
          }
          if (baseBelow >= 2) {
            const wallTop = Math.max(runStart + 2, y - 30);
            let minWallL = 1.0;
            let sumWallL = 0;
            let wallCnt = 0;
            for (let wy = wallTop; wy < y; wy++) {
              const wl = pixL[wy * width + x];
              if (wl < minWallL) minWallL = wl;
              sumWallL += wl;
              wallCnt++;
            }
            const meanWallL = wallCnt > 0 ? sumWallL / wallCnt : bgL;
            const isShadedCliffFacade =
              minWallL < bgL - 0.08 && meanWallL < bgL - 0.045;
            if (isShadedCliffFacade) {
              for (let wy = wallTop; wy < y; wy++) {
                const wi = wy * width + x;
                isVerticalCliffFace[wi] = 1;
                cliffTopDist[wi] = wy - wallTop;
                cliffBotDist[wi] = y - 1 - wy;
              }
            }
          }
        }
        runStart = -1;
      }
    }
  }

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 3; x < width - 3; x++) {
      const i = row + x;
      if (isVerticalCliffFace[i]) continue;
      let leftIdx = -1;
      let rightIdx = -1;
      for (let d = 1; d <= 3; d++) {
        if (leftIdx < 0 && isVerticalCliffFace[i - d]) leftIdx = i - d;
        if (rightIdx < 0 && isVerticalCliffFace[i + d]) rightIdx = i + d;
      }
      if (leftIdx >= 0 && rightIdx >= 0) {
        isVerticalCliffFace[i] = 1;
        cliffTopDist[i] = (cliffTopDist[leftIdx] + cliffTopDist[rightIdx]) >> 1;
        cliffBotDist[i] = (cliffBotDist[leftIdx] + cliffBotDist[rightIdx]) >> 1;
      }
    }
  }

  const visited = new Uint8Array(count);
  const queue = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    if (!isVerticalCliffFace[i] || visited[i]) continue;
    let head = 0;
    let tail = 0;
    let minX = width;
    let maxX = 0;
    queue[tail++] = i;
    visited[i] = 1;
    while (head < tail) {
      const curr = queue[head++];
      const cx = curr % width;
      const cy = (curr / width) | 0;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cx > 0 && isVerticalCliffFace[curr - 1] && !visited[curr - 1]) {
        visited[curr - 1] = 1;
        queue[tail++] = curr - 1;
      }
      if (cx < width - 1 && isVerticalCliffFace[curr + 1] && !visited[curr + 1]) {
        visited[curr + 1] = 1;
        queue[tail++] = curr + 1;
      }
      if (cy > 0 && isVerticalCliffFace[curr - width] && !visited[curr - width]) {
        visited[curr - width] = 1;
        queue[tail++] = curr - width;
      }
      if (cy < height - 1 && isVerticalCliffFace[curr + width] && !visited[curr + width]) {
        visited[curr + width] = 1;
        queue[tail++] = curr + width;
      }
    }
    if (maxX - minX + 1 < 26) {
      for (let k = 0; k < tail; k++) {
        isVerticalCliffFace[queue[k]] = 0;
      }
    }
  }

  return { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater };
}

/**
 * Bake phenomenon-specific phase arrival thresholds and 5-tone shading for a `Ground` or `Path` layer:
 * - `WinterSnow`: Fearing (2000 SIGGRAPH) continuous micro-relief snow blanket + 3D cliff cornices
 * - `SpringSakura` & `AutumnGolden`: Desbenoit et al. (2004) discrete wind-eddy petal / leaf clusters
 * - `NeonRain`: Jensen, Legakis, & Dorsey (1999 Eurographics) reflective puddle basins & wet specular glints
 * - `CavityMoss`: Desbenoit et al. (2004 Eurographics) & Dorsey et al. (1999 SIGGRAPH) hygroscopic crevice/AO moss colonies
 * - `DesertSandstorm`: Nishimori & Ouchi (1993 Phys. Rev. Lett.) transverse aeolian sand ripples & leeward drifts
 * - `VolcanicAsh`: Stora et al. (1999) dark tephra fallout on ridges + incandescent magma fissures in crevices
 * - `GeodesicPetrify` & `EmberDissolve`: 2D spatial geodesic wavefront propagation
 */
export function bakeGroundOrPathLayer(
  layer: LayerGBuffer25D,
  intrinsic: GroundSurfaceIntrinsic,
  coupling: CrossLayerCoupling,
  preset: PhasePresetConfig,
  windAngleDeg: number,
  macroDrift: Float32Array,
  medDrift: Float32Array,
  jitter: Float32Array,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  salt: number,
): void {
  const {
    width,
    height,
    foreground,
    paintedLightSignal,
    luminance,
    minLuminance,
    luminanceRange,
  } = layer;
  const { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater } = intrinsic;
  const surface = preset.surface ?? {};
  const cliffDrape = surface.cliffDrape ?? 0.52;
  const microReliefWeight = surface.microReliefWeight ?? 0.48;
  const roadClearance = surface.roadClearance ?? 0.54;
  const ops = preset.operators ?? {};
  const groundMode = ops.groundMode ?? GroundPhaseMode.CryoBlanket;
  const multiToneLitter = ops.multiToneLitter ?? false;
  const enableFractureVeins = ops.enableFractureVeins ?? false;

  const wRad = windAngleDeg * RAD_PER_DEGREE;
  const wx = Math.cos(wRad);
  const wy = Math.sin(wRad);

  // Two-pass box mean over macroDrift upgrades the single-pass box noise into a C^2 cubic-B-spline
  // Gaussian field with zero pixel-to-pixel step jumps and zero square-window artifacts!
  const smoothMacro = boxMeanSeparable(
    boxMeanSeparable(macroDrift, width, height, 4),
    width,
    height,
    4,
  );
  const smoothRelief = boxMeanSeparable(paintedLightSignal, width, height, 2);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      // Never skip over-water bridges/piers on LayerRole.Path (e.g. Tiny Swords wooden bridge L2 over ocean L0)!
      // Only skip Ground pixels that are underneath an exposed Water layer.
      if (!foreground[i] || (layer.role === LayerRole.Ground && coupling.waterMask[i])) continue;

      const isOverWaterBridge = layer.role === LayerRole.Path && coupling.waterMask[i] === 1;
      const normL = Math.max(0, Math.min(0.999, (luminance[i] - minLuminance) / luminanceRange));
      // On over-water wooden bridges, preserve the dark 1px wood plank seams and dark railing outlines!
      if (isOverWaterBridge && (layer.thinOutline[i] || normL < 0.24)) continue;

      const microRelief = Math.max(0, Math.min(1, 0.54 + paintedLightSignal[i] * 3.8));
      const driftWave = Math.max(
        0,
        Math.min(1, 0.5 + 0.22 * macroDrift[i] + 0.14 * medDrift[i] + 0.06 * jitter[i]),
      );

      let cliffPenalty = 0;
      if (isVerticalCliffFace[i]) {
        const dTop = cliffTopDist[i];
        const dBot = cliffBotDist[i];
        const drapeScale = 0.35 + 1.25 * cliffDrape;
        const overhangDepth =
          (3.2 + 4.8 * driftWave + 2.2 * (1.0 - microRelief) + 1.4 * jitter[i]) * drapeScale;
        const topFactor = Math.max(
          0,
          Math.min(1, (dTop - overhangDepth * 0.35) / Math.max(1.2, overhangDepth * 0.65)),
        );
        const bankHeight =
          (1.8 + 3.6 * driftWave + 1.6 * microRelief + 1.1 * jitter[i]) * drapeScale;
        const botFactor = Math.max(
          0,
          Math.min(1, (dBot - bankHeight * 0.32) / Math.max(1.2, bankHeight * 0.68)),
        );
        const wallExposure = topFactor * botFactor;

        const shelfSupport =
          Math.max(
            0,
            Math.min(
              1.0,
              Math.max(0, normL - 0.59) * 2.8 + Math.max(0, microRelief - 0.55) * 2.2,
            ),
          ) * Math.min(1.3, drapeScale);
        cliffPenalty = wallExposure * Math.max(0.18, 0.76 - 0.48 * shelfSupport);
      }

      const sh = coupling.shelter[i];
      const ao = coupling.contactAo[i];
      // Over-water wooden bridges behave like an elevated walkway: railings & plank edges (low pathMask)
      // catch snow, moss, sand, and ash, while the trodden center planks stay partially clear!
      const path = isOverWaterBridge
        ? Math.max(0.18, coupling.pathMask[i] * 0.72)
        : layer.role === LayerRole.Path
          ? Math.max(0.28, coupling.pathMask[i])
          : coupling.pathMask[i];

      // -----------------------------------------------------------------------
      // Phenomenon 2: Discrete Foliar Litter (`GroundPhaseMode.FoliarLitter`)
      // Petals & fallen leaves form discrete 2-4px cellular clusters in wind-eddy traps,
      // road gutters, cliff feet, and under-canopy zones (leaving 65-75% of grass & road visible!)
      // -----------------------------------------------------------------------
      if (groundMode === GroundPhaseMode.FoliarLitter) {
        if (isVerticalCliffFace[i] && cliffBotDist[i] > 3 && cliffTopDist[i] > 2) {
          continue;
        }
        // Staggered 3x2px leaf/petal cell coordinates
        const cellY = (y / 2) | 0;
        const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
        const cellHash = hashU(cellX, cellY, 101 + salt);
        const pixHash = hashU(x, y, 137 + salt);

        // Litter trap affinity: highest near tree/building wind shadows, contact AO, road gutters, pond banks, and cliff bases
        const roadGutter = path > 0.05 && path < 0.65 ? 0.34 : path >= 0.65 ? -0.28 * roadClearance : 0;
        const cliffFootTrap = isVerticalCliffFace[i] && cliffBotDist[i] <= 3 ? 0.45 : 0;
        const nearShore = coupling.shoreDistance[i] < 12 ? (1.0 - coupling.shoreDistance[i] / 12.0) * 0.28 : 0;
        const eddyTrap =
          0.65 * Math.min(1.0, sh * 1.4) +
          0.75 * ao +
          roadGutter +
          cliffFootTrap +
          nearShore;

        // Open grass far from trees/walls gets only a light scattering (~4% of cells),
        // while wind-eddy traps under trees and along road/wall borders collect dense drifts (~34% of cells)
        const maxDensity = Math.max(
          0.025,
          Math.min(0.36, 0.045 + 0.34 * eddyTrap + 0.08 * (driftWave - 0.5)),
        );
        if (cellHash > maxDensity || pixHash > 0.74) {
          continue;
        }

        const clampedTau = Math.max(0.05, Math.min(0.95, (cellHash / Math.max(0.04, maxDensity)) * 0.88));
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.26 ? 1 : clampedTau <= 0.50 ? 2 : clampedTau <= 0.74 ? 3 : 4;

        // Multi-species leaf/petal color variation per cell
        const speciesHash = hashU(cellX, cellY, 193 + salt);
        if (multiToneLitter) {
          toneMap[i] =
            speciesHash < 0.22
              ? 1 // Crimson maple leaf
              : speciesHash < 0.52
                ? 2 // Burnt pumpkin orange leaf
                : speciesHash < 0.80
                  ? 3 // Amber leaf
                  : 4; // Bright ginkgo gold leaf
        } else {
          toneMap[i] = pixHash < 0.25 ? 2 : speciesHash < 0.60 ? 3 : 4;
        }
        continue;
      }

      // -----------------------------------------------------------------------
      // Phenomenon 3: Wet Porous Surfaces, Micro-Relief Water Film & Specular Sheen (`GroundPhaseMode.PorousWetFilm` - Jensen et al. 1999)
      // Eliminates artificial cow-spot blobs with dark rings!
      // Instead, rainwater follows the actual pixel-art tile & turf micro-relief:
      // - Concave cobblestone mortar joints, road ruts, and natural turf depressions (`microRelief < 0.48`)
      //   fill with a smooth, borderless cool night-sky reflection glaze (`Tone 1..2`).
      // - Raised cobblestone centers, cliff lips, and wet turf ridges (`microRelief >= 0.56`)
      //   catch a translucent cool moonlight Fresnel wet sheen (`Tone 3..4`)!
      // -----------------------------------------------------------------------
      if (groundMode === GroundPhaseMode.PorousWetFilm) {
        if (isVerticalCliffFace[i]) {
          if (cliffTopDist[i] <= 2 && microRelief >= 0.52) {
            continuousRank[i] = 70;
            stageMap[i] = 2;
            toneMap[i] = cliffTopDist[i] === 0 ? 4 : 3;
          } else if (cliffBotDist[i] <= 2 || microRelief < 0.40) {
            continuousRank[i] = 90;
            stageMap[i] = 2;
            toneMap[i] = 0; // Wet darkened cliff crevice / base
          }
          continue;
        }

        // Concave tile/turf micro-grooves & smooth road/plaza basins collect a borderless sky-reflection water film
        const grooveDepth = Math.max(0, 0.52 - microRelief) * (0.9 + 0.8 * microReliefWeight);
        const basinMod = Math.max(0, -smoothMacro[i] * 0.25) + (path > 0.12 ? 0.18 : 0);
        const wetPoolScore = grooveDepth + basinMod - sh * 0.25;

        if (microRelief >= 0.56 && (path > 0.1 || smoothMacro[i] > -0.25)) {
          // Raised cobblestone faces & wet grass tips catch a subtle Fresnel wet specular sheen (Tone 3..4)
          const sheenStrength = Math.min(1.0, (microRelief - 0.56) * 3.2 + (path > 0.15 ? 0.25 : 0));
          const clampedTau = Math.max(0.12, Math.min(0.92, 0.78 - sheenStrength * 0.55));
          continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
          stageMap[i] = clampedTau <= 0.32 ? 3 : 2;
          toneMap[i] = microRelief >= 0.66 && path > 0.15 ? 4 : 3;
        } else if (wetPoolScore >= 0.14) {
          // Natural micro-relief water film in cobblestone grooves, road hollows & wet turf depressions (no dark ring!)
          const depthNorm = Math.min(1.0, (wetPoolScore - 0.14) / 0.34);
          const clampedTau = Math.max(0.06, Math.min(0.92, 0.82 - depthNorm * 0.68));
          continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
          stageMap[i] =
            clampedTau <= 0.26 ? 4 : clampedTau <= 0.48 ? 3 : clampedTau <= 0.72 ? 2 : 1;
          toneMap[i] = depthNorm >= 0.52 ? 2 : 1;
        }
        continue;
      }

      // -----------------------------------------------------------------------
      // Phenomenon 4: Cohesive Forest Bryophyte Carpet & Crevice Moss (`GroundPhaseMode.BryophyteCarpet` - Desbenoit et al. 2004)
      // Eliminates isolated "magic circles" under tree trunks!
      // Instead, moss nucleates across the entire scene in stone mortar joints, cliff faces, shoreline banks,
      // and natural turf hollows (`1.0 - microRelief`), expanding smoothly with C^2 meadow waves into a
      // lush velvet mossy forest floor while keeping road centers partially clear!
      // -----------------------------------------------------------------------
      if (groundMode === GroundPhaseMode.BryophyteCarpet) {
        const shoreBonus =
          !isOverWaterBridge && distToWater[i] < 16
            ? (1.0 - distToWater[i] / 16.0) * 0.24
            : 0;
        // Subtle +0.10 affinity near walls/trees so moss blends seamlessly across the meadow without forming a circular ring under trees!
        const shadeBonus = Math.min(0.14, ao * 0.22 + sh * 0.08);
        // On paved stone paths & plazas (`path > 0.1`), moss grows first in the concave mortar grooves (`microRelief < 0.48`)
        // and along road borders, while on open turf it follows the natural grass micro-relief and C^2 meadow waves
        const pathPenalty =
          path > 0.08
            ? microRelief < 0.46
              ? path * roadClearance * 0.25 // mortar groove between cobblestones catches moss early!
              : path * roadClearance * 1.05 // raised center of cobblestone stays exposed stone longer!
            : 0;
        const reliefTerm =
          path > 0.08
            ? microRelief * (0.22 + 0.35 * microReliefWeight)
            : (1.0 - microRelief) * (0.14 + 0.36 * microReliefWeight);
        const cliffTerm = isVerticalCliffFace[i]
          ? cliffPenalty * 0.42 - 0.14 // moss thrives on damp vertical cliff faces, drapes from top & base!
          : 0;
        const meadowWave = (0.48 - smoothMacro[i]) * 0.24 + (0.5 - driftWave) * 0.12;

        const arrivalTau =
          0.12 +
          reliefTerm +
          pathPenalty +
          cliffTerm +
          meadowWave -
          shoreBonus -
          shadeBonus;

        const clampedTau = Math.max(0.03, Math.min(0.98, arrivalTau));
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.26 ? 1 : clampedTau <= 0.46 ? 2 : clampedTau <= 0.72 ? 3 : 4;

        // 3D velvet moss cushion shading preserving grass tufts, cliff stones & cobble grooves
        const effectiveMossRelief =
          microRelief +
          0.20 * smoothMacro[i] -
          (Math.abs(paintedLightSignal[i]) < 0.004 ? 0.06 : 0);
        if (isVerticalCliffFace[i]) {
          toneMap[i] =
            cliffTopDist[i] <= 3 && microRelief >= 0.44
              ? 4
              : microRelief >= 0.52 || cliffBotDist[i] <= 2
                ? 3
                : 2;
        } else if (ao > 0.42 || (path > 0.12 && microRelief < 0.44)) {
          toneMap[i] = 1; // Deep emerald moss in stone mortar joints & structural crevices
        } else if (effectiveMossRelief >= 0.50) {
          toneMap[i] = 4; // Sunlit tender moss crest
        } else if (effectiveMossRelief >= 0.30) {
          toneMap[i] = 3; // Lush velvet jade moss
        } else {
          toneMap[i] = 2; // Shaded forest moss hollow
        }
        continue;
      }

      // -----------------------------------------------------------------------
      // Phenomenon 5: Cohesive Aeolian Desert Sand Expanse & Leeward Sandbanks (`GroundPhaseMode.AeolianSand` - Bagnold 1941)
      // Eliminates noisy zebra stripes: forms a smooth, cohesive golden desert sand sheet that banks first
      // against walls, cliffs, tree trunks, and oasis shores, clears paved road centers, and preserves
      // terrain micro-relief modulated by broad C^2 wind-swept dune undulations!
      // -----------------------------------------------------------------------
      if (groundMode === GroundPhaseMode.AeolianSand) {
        const shoreBank =
          distToWater[i] < 16
            ? (1.0 - distToWater[i] / 16.0) * 0.26
            : 0;
        const leewardTrap = Math.min(0.38, ao * 0.55 + sh * 0.28 + shoreBank);
        const microPenalty = (1.0 - microRelief) * (0.12 + 0.34 * microReliefWeight);
        const pathPenalty = path > 0.08 ? path * (roadClearance * 0.92) : 0;

        // Smooth C^2 long-wavelength wind-dune undulation (period ~44px, zero high-frequency zebra stripes!)
        const alongWind = x * wx + y * wy;
        const crossWind = -x * wy + y * wx;
        const duneWave =
          0.5 +
          0.5 * Math.sin(alongWind * 0.14 + Math.sin(crossWind * 0.06) * 1.2 + smoothMacro[i] * 1.4);

        const arrivalTau =
          0.12 +
          microPenalty +
          pathPenalty +
          cliffPenalty * 0.92 -
          leewardTrap +
          (0.5 - smoothMacro[i]) * 0.18 +
          (0.5 - duneWave) * 0.10;

        const clampedTau = Math.max(0.03, Math.min(0.98, arrivalTau));
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.26 ? 1 : clampedTau <= 0.46 ? 2 : clampedTau <= 0.72 ? 3 : 4;

        // Clean 3D desert sand relief preserving tile/tuft micro-relief + smooth dune crests (like WinterSnow in warm sand tones!)
        const effectiveSandRelief =
          microRelief +
          0.20 * (duneWave - 0.5) +
          0.16 * smoothMacro[i] -
          (Math.abs(paintedLightSignal[i]) < 0.004 ? 0.06 : 0);

        if (isVerticalCliffFace[i]) {
          if (cliffTopDist[i] <= 3 && microRelief >= 0.44) {
            toneMap[i] = 4;
          } else if (microRelief >= 0.52 || cliffBotDist[i] <= 2) {
            toneMap[i] = 3;
          } else {
            toneMap[i] = 2;
          }
        } else if (ao > 0.42) {
          toneMap[i] = 1; // Warm contact shadow at building/cliff base
        } else if (effectiveSandRelief >= 0.49) {
          toneMap[i] = 4; // Sunlit golden dune crest
        } else if (effectiveSandRelief >= 0.29) {
          toneMap[i] = 3; // Warm mid desert sand
        } else {
          toneMap[i] = 2; // Soft sand hollow
        }
        continue;
      }

      // -----------------------------------------------------------------------
      // Phenomenon 6: Volcanic Pumice-Ash Blanket & Lava Caldera Rim Fissures (`GroundPhaseMode.TephraCaldera` - Stora et al. 1999)
      // Uses `distToWater[i]` (exact Euclidean distance from land to the molten lava pool!):
      // 1. Within `distToWater <= 8px` of the molten lava lake (or inside localized deep volcanic rifts),
      //    renders a charred black basalt bank (`Tone 0`) fractured by 3-tier glowing magma veins
      //    (white-hot yellow core `rank <= 24` -> molten orange-red `Tone 4` -> dark basalt rim `Tone 0`).
      // 2. Across the remaining ~88% of the terrain, settles a cohesive, 3D-shaded volcanic pumice-ash blanket
      //    (`Tone 1..3`) matching the pumice-ash caps on the roofs and trees!
      // -----------------------------------------------------------------------
      if (groundMode === GroundPhaseMode.TephraCaldera) {
        const dWater = distToWater[i];
        const fWave = Math.abs(
          Math.sin(x * 0.095 - y * 0.075 + smoothMacro[i] * 0.85) * 0.65 +
            Math.cos(x * 0.065 + y * 0.105 - smoothMacro[i] * 0.75) * 0.55,
        );
        // Never treat an elevated over-water wooden bridge as underground lava bank!
        const inLavaShoreRim = !isOverWaterBridge && !isVerticalCliffFace[i] && dWater <= 6.5;
        const radialTaper = Math.max(0, 1.0 - dWater / 26.0);
        const inRadiatingMagmaFault =
          !isOverWaterBridge &&
          !isVerticalCliffFace[i] &&
          path < 0.20 &&
          dWater <= 26.0 &&
          fWave < 0.070 * radialTaper;

        if (inLavaShoreRim || inRadiatingMagmaFault) {
          const crackWidth = inLavaShoreRim ? 0.068 : 0.048 * radialTaper;
          const isHotCore = fWave < crackWidth * 0.42;
          const isOrangeMagma = fWave < crackWidth;
          const clampedTau = isHotCore ? 0.06 : isOrangeMagma ? 0.16 : 0.26;
          continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
          stageMap[i] = isOrangeMagma ? 1 : 2;
          toneMap[i] = isOrangeMagma ? 4 : 0; // Tone 4: molten magma (with rank<=22 glowing yellow core!), Tone 0: black basalt rim
          continue;
        }

        // Cohesive volcanic pumice-ash fallout blanket across the terrain (preserving micro-relief, roads, and cliffs)
        const microPenalty = (1.0 - microRelief) * (0.14 + 0.40 * microReliefWeight);
        const shelterPenalty = sh * 0.38;
        const pathPenalty = path > 0.08 ? path * roadClearance : 0;
        const waveMod = -smoothMacro[i] * 0.18;

        const arrivalTau = 0.14 + microPenalty + shelterPenalty + pathPenalty + cliffPenalty + waveMod;
        const clampedTau = Math.max(0.12, Math.min(0.98, arrivalTau));
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.26 ? 1 : clampedTau <= 0.46 ? 2 : clampedTau <= 0.72 ? 3 : 4;

        const effectiveAshRelief =
          microRelief + 0.18 * smoothMacro[i] - (Math.abs(paintedLightSignal[i]) < 0.004 ? 0.07 : 0);
        if (isVerticalCliffFace[i]) {
          toneMap[i] = cliffTopDist[i] <= 3 && microRelief >= 0.44 ? 3 : microRelief >= 0.54 ? 2 : 1;
        } else if (ao > 0.38) {
          toneMap[i] = 0; // Deep charcoal soot in structural contact shadow
        } else if (effectiveAshRelief >= 0.49) {
          toneMap[i] = 3; // Light pumice tephra crest
        } else if (effectiveAshRelief >= 0.29) {
          toneMap[i] = 2; // Mid volcanic ash
        } else {
          toneMap[i] = 1; // Dark settled ash hollow
        }
        continue;
      }

      // -----------------------------------------------------------------------
      // Phenomenon 7: 2D Spatial Geodesic & Combustion Wavefront (`GeodesicWavefront` & `PyrolysisWavefront`)
      // Propagates along the wind vector (from upwind edge to downwind edge) with C^2-smooth FBM flame-tongue
      // warping (zero boxy single-pass box noise!), enhanced with Pixel Composer `MK_Fracture` staggered cell seams.
      // -----------------------------------------------------------------------
      if (
        groundMode === GroundPhaseMode.GeodesicWavefront ||
        groundMode === GroundPhaseMode.PyrolysisWavefront
      ) {
        // Screen wind propagation direction: at windAngle=135 deg, (-wx, wy) = (+0.707, +0.707) sweeps top-left -> bottom-right!
        const dirX = -wx;
        const dirY = wy;
        const normX = (x / Math.max(1, width - 1)) - 0.5;
        const normY = (y / Math.max(1, height - 1)) - 0.5;
        const alongSweep = normX * dirX + normY * dirY + 0.5; // 0 at upwind corner, 1 at downwind corner
        const crossSweep = -normX * dirY + normY * dirX;

        // Monotonic C^2-smooth flame/mineral tongue perturbation (small amplitude prevents disconnected floating islands/donuts!)
        const fbmWarp =
          0.042 * smoothMacro[i] +
          0.032 * Math.sin(crossSweep * 7.5 + smoothMacro[i] * 0.65) +
          0.016 * Math.cos(alongSweep * 11.0 - crossSweep * 6.0);

        const clampedTau = Math.max(
          0.04,
          Math.min(
            0.96,
            0.08 +
              0.82 * alongSweep +
              fbmWarp -
              0.025 * (1.0 - microRelief) * microReliefWeight,
          ),
        );
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.26 ? 1 : clampedTau <= 0.50 ? 2 : clampedTau <= 0.74 ? 3 : 4;

        // Pixel Composer `sh_mk_fracture.fsh` staggered brick/stone fracture seam check (`cellID` with `brickShift`)
        const rowCell = (y / 7) | 0;
        const brickShift = (rowCell & 1) * 5;
        const colCell = ((x + brickShift) / 10) | 0;
        const isFractureSeam =
          enableFractureVeins &&
          microRelief < 0.46 &&
          (((x + brickShift) % 10 === 0 && hashU(colCell, rowCell, 811 + salt) < 0.28) ||
            (y % 7 === 0 && hashU(colCell, rowCell, 823 + salt) < 0.24));

        if (groundMode === GroundPhaseMode.GeodesicWavefront) {
          // 5-tone chiselled stone relief preserving grass/cobble/cliff detail + subtle `MK_Fracture` mineral seams
          if (
            isFractureSeam ||
            microRelief < 0.26 ||
            (isVerticalCliffFace[i] && microRelief < 0.36)
          ) {
            toneMap[i] = 0; // Deep carved joint / mineral fracture seam
          } else if (isVerticalCliffFace[i] || microRelief < 0.40) {
            toneMap[i] = 1; // Shadowed stone relief
          } else if (microRelief < 0.52) {
            toneMap[i] = 2; // Mid weathered limestone
          } else if (microRelief < 0.64) {
            toneMap[i] = 3; // Lit marble face
          } else {
            toneMap[i] = 4; // Chiselled specular stone highlight
          }
        } else {
          // Post-combustion 3D scorched charcoal & wood-ash bed (Tone 0..2) with sparse glowing ember sparks in crevices (Tone 3)
          const isEmberSpark =
            !isVerticalCliffFace[i] &&
            (isFractureSeam ||
              (microRelief < 0.38 && hashU(x >> 1, y >> 1, 733 + salt) < 0.14));
          if (isEmberSpark) {
            toneMap[i] = 3; // Glowing crimson ember spark inside charred crevice / fracture seam
          } else if (ao > 0.35 || microRelief < 0.38) {
            toneMap[i] = 0; // Deep carbonized charcoal hollow
          } else if (microRelief < 0.56) {
            toneMap[i] = 1; // Dark smoldering ash
          } else {
            toneMap[i] = 2; // Cooled grey-brown cinder ash ridge
          }
        }
        continue;
      }

      // -----------------------------------------------------------------------
      // Phenomenon 1 (Default): Continuous Cryosphere Blanket (WinterSnow - Fearing 2000 SIGGRAPH)
      // -----------------------------------------------------------------------
      const microPenalty = (1.0 - microRelief) * (0.14 + 0.42 * microReliefWeight);
      const shelterPenalty = sh * 0.46;
      const pathPenalty = path > 0.08 ? path * roadClearance : 0;
      const waveMod = (driftWave - 0.5) * 0.22;

      const arrivalTau = 0.12 + microPenalty + shelterPenalty + pathPenalty + cliffPenalty + waveMod;
      const clampedTau = Math.max(0.03, Math.min(0.98, arrivalTau));
      const rank = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
      continuousRank[i] = rank;

      stageMap[i] =
        clampedTau <= 0.26 ? 1 : clampedTau <= 0.46 ? 2 : clampedTau <= 0.72 ? 3 : 4;

      const effectiveSnowRelief =
        microRelief + 0.24 * (driftWave - 0.5) - (Math.abs(paintedLightSignal[i]) < 0.004 ? 0.07 : 0);
      if (isVerticalCliffFace[i]) {
        if (cliffTopDist[i] <= 3 && microRelief >= 0.44) {
          toneMap[i] = 4;
        } else if (microRelief >= 0.54 || cliffBotDist[i] <= 2) {
          toneMap[i] = 3;
        } else {
          toneMap[i] = 2;
        }
      } else if (effectiveSnowRelief >= 0.47) {
        toneMap[i] = 4;
      } else if (effectiveSnowRelief >= 0.28) {
        toneMap[i] = 3;
      } else {
        toneMap[i] = 2;
      }
    }
  }
}
