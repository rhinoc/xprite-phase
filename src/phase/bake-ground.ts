import { exactEuclideanDistanceTransform } from "../base/edt.js";
import { hashU, smoothValueNoise2D } from "../base/hash.js";
import { boxMeanSeparable } from "../base/integral-image.js";
import {
  GroundPhaseMode,
  LayerRole,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../base/types.js";
import {
  evaluateGeodesicWavefrontTau,
  evaluatePyrolysisWavefrontBasis,
  evaluatePyrolysisWavefrontTau,
} from "./wavefront.js";

const RAD_PER_DEGREE = Math.PI / 180;

export interface GroundSurfaceIntrinsic {
  readonly isVerticalCliffFace: Uint8Array;
  readonly cliffTopDist: Uint16Array;
  readonly cliffBotDist: Uint16Array;
  readonly distToWater: Float32Array;
  readonly elevatedPathMask: Uint8Array;
}

/**
 * Precompute the 2.5D south-facing cliff facade mask, vertical cliff-top / cliff-foot distances,
 * exact Euclidean distance from land pixels to the nearest water pixel, and component-level
 * elevated Path mask (bridges/docks spanning non-ground void, including their shoreline abutments).
 */
export function analyzeGroundSurfaceIntrinsic(
  layer: LayerGBuffer25D,
  coupling: CrossLayerCoupling,
): GroundSurfaceIntrinsic {
  const { width, height, foreground, paintedLightSignal, pixL, pixA, pixB } = layer;
  const count = width * height;
  const isVerticalCliffFace = new Uint8Array(count);
  const cliffTopDist = new Uint16Array(count);
  const cliffBotDist = new Uint16Array(count);
  const elevatedPathMask = new Uint8Array(count);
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

  if (layer.role === LayerRole.Path) {
    // Classify elevated structures (bridges, docks, catwalks) per 8-connected component rather than
    // per-pixel `groundMask === 0` so bridge abutments & posts resting on the shoreline keep consistent
    // structural outlines, snow caps, and erosion instead of splitting at a vertical shoreline seam.
    const visited = new Uint8Array(count);
    const queue = new Int32Array(count);
    for (let start = 0; start < count; start++) {
      if (!foreground[start] || visited[start]) continue;
      let head = 0;
      let tail = 0;
      let overVoid = 0;
      visited[start] = 1;
      queue[tail++] = start;
      while (head < tail) {
        const cur = queue[head++];
        if (coupling.groundMask[cur] === 0) overVoid++;
        const cx = cur % width;
        const cy = (cur / width) | 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= height) continue;
          const nRow = ny * width;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = cx + dx;
            if (nx < 0 || nx >= width) continue;
            const ni = nRow + nx;
            if (foreground[ni] && !visited[ni]) {
              visited[ni] = 1;
              queue[tail++] = ni;
            }
          }
        }
      }
      if (overVoid > 0 && overVoid / tail >= 0.30) {
        for (let qi = 0; qi < tail; qi++) {
          elevatedPathMask[queue[qi]] = 1;
        }
      }
    }
  }

  if (layer.role !== LayerRole.Ground) {
    return { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater, elevatedPathMask };
  }

  const BINS = 8;
  const binCounts = new Int32Array(BINS * BINS);
  const binSumL = new Float64Array(BINS * BINS);
  const binSumA = new Float64Array(BINS * BINS);
  const binSumB = new Float64Array(BINS * BINS);
  let bestBin = 0;
  let bestCount = -1;

  let totalFlat = 0;
  for (let i = 0; i < count; i++) {
    if (!foreground[i]) continue;
    const L = pixL[i];
    const a = pixA[i];
    const b = pixB[i];

    if (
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
      totalFlat++;
      if (binCounts[bIdx] > bestCount) {
        bestCount = binCounts[bIdx];
        bestBin = bIdx;
      }
    }
  }

  // Multi-biome flat ground palette (up to 3 significant flat biomes: e.g. grass + sand + stone plateau).
  // Matching each cliff foot against its OWN lower biome (`footMode`) lets cliffs dropping onto any
  // secondary biome (sand, plaza, dirt) be detected while preventing an upper plateau of a different
  // biome from fragmenting a same-hue stone cliff wall below it.
  const bgL = bestCount > 0 ? binSumL[bestBin] / bestCount : 0.65;
  const bgA = bestCount > 0 ? binSumA[bestBin] / bestCount : 0;
  const bgB = bestCount > 0 ? binSumB[bestBin] / bestCount : 0;
  const terrainModes: Array<{ L: number; a: number; b: number }> = [{ L: bgL, a: bgA, b: bgB }];
  if (bestCount > 0 && totalFlat > 0) {
    const sortedBins: number[] = [];
    for (let bIdx = 0; bIdx < BINS * BINS; bIdx++) {
      if (
        bIdx !== bestBin &&
        binCounts[bIdx] >= Math.max(bestCount * 0.22, totalFlat * 0.14)
      ) {
        sortedBins.push(bIdx);
      }
    }
    sortedBins.sort((x, y) => binCounts[y] - binCounts[x]);
    for (const bIdx of sortedBins) {
      if (terrainModes.length >= 3) break;
      const mL = binSumL[bIdx] / binCounts[bIdx];
      const mA = binSumA[bIdx] / binCounts[bIdx];
      const mB = binSumB[bIdx] / binCounts[bIdx];
      const distinct = terrainModes.every(
        (m) => Math.sqrt(0.45 * (mL - m.L) ** 2 + (mA - m.a) ** 2 + (mB - m.b) ** 2) > 0.055,
      );
      if (distinct) terrainModes.push({ L: mL, a: mA, b: mB });
    }
  }

  const matchesModeAt = (idx: number, modeIdx: number): boolean => {
    const mode = terrainModes[modeIdx];
    const dL = pixL[idx] - mode.L;
    if (dL < -0.075) return false;
    const dA = pixA[idx] - mode.a;
    const dB = pixB[idx] - mode.b;
    return Math.sqrt(0.28 * dL * dL + dA * dA + dB * dB) <= 0.056;
  };

  const matchTerrainModeAt = (idx: number): number => {
    for (let m = 0; m < terrainModes.length; m++) {
      if (matchesModeAt(idx, m)) return m;
    }
    return -1;
  };

  // Scale cliff detection bounds proportionally to scene resolution (works on 128px mini-maps through 512px+ scenes)
  const minCliffH = Math.max(6, Math.round(height * 0.04));
  const maxCliffH = Math.max(16, Math.round(height * 0.117));
  const minCliffW = Math.max(14, Math.round(width * 0.07));
  const baseProbeBelow = Math.max(6, Math.round(height * 0.04));
  const bottomMargin = Math.max(4, minCliffH >> 1);

  for (let x = 0; x < width; x++) {
    for (let y = minCliffH; y < height - bottomMargin; y++) {
      const i = y * width + x;
      if (!foreground[i]) continue;
      const footMode = matchTerrainModeAt(i);
      if (footMode < 0) continue;
      const prevIdx = (y - 1) * width + x;
      if (!foreground[prevIdx] || matchesModeAt(prevIdx, footMode)) continue;

      // Verify genuine lower flat ground of `footMode` immediately below the cliff foot.
      let baseBelow = 0;
      let baseBelowSumL = 0;
      const checkEnd = Math.min(height, y + baseProbeBelow);
      for (let gy = y; gy < checkEnd; gy++) {
        const gi = gy * width + x;
        if (foreground[gi] && matchesModeAt(gi, footMode)) {
          baseBelow++;
          baseBelowSumL += pixL[gi];
        }
      }
      if (baseBelow < 2) continue;

      // Trace upward through the non-footMode column to measure run height (up to maxCliffH + 2).
      let runStart = y - 1;
      const traceFloor = Math.max(0, y - maxCliffH - 4);
      while (runStart > traceFloor) {
        const upIdx = (runStart - 1) * width + x;
        if (!foreground[upIdx] || matchesModeAt(upIdx, footMode)) break;
        runStart--;
      }
      const runLen = y - runStart;
      if (runLen < minCliffH) continue;

      const localBaseL = baseBelowSumL / baseBelow;
      const wallTop = Math.max(runStart + 2, y - maxCliffH);
      let minWallL = 1.0;
      let maxWallL = 0.0;
      let sumWallL = 0;
      let wallCnt = 0;
      let flatOtherModeCnt = 0;
      for (let wy = wallTop; wy < y; wy++) {
        const wi = wy * width + x;
        const wl = pixL[wi];
        if (wl < minWallL) minWallL = wl;
        if (wl > maxWallL) maxWallL = wl;
        sumWallL += wl;
        wallCnt++;
        const wm = matchTerrainModeAt(wi);
        if (wm >= 0 && wm !== footMode) flatOtherModeCnt++;
      }
      const meanWallL = wallCnt > 0 ? sumWallL / wallCnt : localBaseL;
      // Reject flat uniform transitions between two distinct flat biomes (e.g. flat dark soil
      // bordering bright sand) while preserving textured/creviced vertical cliff facades.
      const isFlatOtherBiome =
        wallCnt > 0 && flatOtherModeCnt / wallCnt >= 0.7 && maxWallL - minWallL < 0.08;
      const isShadedCliffFacade =
        !isFlatOtherBiome && minWallL < localBaseL - 0.08 && meanWallL < localBaseL - 0.045;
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

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 3; x < width - 3; x++) {
      const i = row + x;
      if (!foreground[i] || isVerticalCliffFace[i]) continue;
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
    if (maxX - minX + 1 < minCliffW) {
      for (let k = 0; k < tail; k++) {
        isVerticalCliffFace[queue[k]] = 0;
      }
    }
  }

  return { isVerticalCliffFace, cliffTopDist, cliffBotDist, distToWater, elevatedPathMask };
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
  incidentOcclusion: Float32Array,
  preset: PhasePresetConfig,
  windAngleDeg: number,
  macroDrift: Float32Array,
  medDrift: Float32Array,
  jitter: Float32Array,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  salt: number,
  windStrength = 0.35,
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
  // Gentle resolution-proportional spatial scale (1.0 at 352x256, adapts naturally across 64px..1024px canvases)
  const sceneScale = Math.max(0.6, Math.min(2.2, Math.sqrt((width * height) / (352 * 256))));
  const macroBoxR = Math.max(2, Math.min(8, Math.round(4 * sceneScale)));

  // Two-pass box mean over macroDrift upgrades the single-pass box noise into a C^2 cubic-B-spline
  // Gaussian field with zero pixel-to-pixel step jumps and zero square-window artifacts!
  const smoothMacro = boxMeanSeparable(
    boxMeanSeparable(macroDrift, width, height, macroBoxR),
    width,
    height,
    macroBoxR,
  );

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i] || (layer.role === LayerRole.Ground && coupling.waterMask[i])) continue;
      if (layer.phaseMask && !layer.phaseMask[i]) continue;
      // Block falling/incident surface deposits directly underneath higher-Z solid occluders
      const isWavefrontGround =
        groundMode === GroundPhaseMode.GeodesicWavefront ||
        groundMode === GroundPhaseMode.PyrolysisWavefront ||
        groundMode === GroundPhaseMode.BryophyteCarpet;
      if (!isWavefrontGround && incidentOcclusion[i] >= 0.75) continue;

      const normL = Math.max(0, Math.min(0.999, (luminance[i] - minLuminance) / luminanceRange));
      const microRelief = Math.max(0, Math.min(1, 0.54 + paintedLightSignal[i] * 3.8));
      const driftWave = Math.max(
        0,
        Math.min(1, 0.5 + 0.22 * macroDrift[i] + 0.14 * medDrift[i] + 0.06 * jitter[i]),
      );

      // Organic noise-modulated cliff rim/base transition bands (never hard constant-Y stripes!)
      const cliffTopBand = 1.8 + 2.0 * driftWave;
      const cliffBotBand = 1.0 + 1.8 * driftWave;

      let cliffPenalty = 0;
      if (isVerticalCliffFace[i]) {
        const dTop = cliffTopDist[i];
        const dBot = cliffBotDist[i];
        const drapeScale = 0.35 + 1.25 * cliffDrape;
        // Protruding top stone rims carry deeper snow cornices while dark vertical seams stay crisp!
        const overhangDepth =
          (3.0 + 4.4 * driftWave + 2.6 * microRelief + 1.2 * jitter[i]) * drapeScale;
        const topFactor = Math.max(
          0,
          Math.min(1, (dTop - overhangDepth * 0.35) / Math.max(1.2, overhangDepth * 0.65)),
        );
        const bankHeight =
          (1.8 + 3.4 * driftWave + 1.8 * microRelief + 1.0 * jitter[i]) * drapeScale;
        const botFactor = Math.max(
          0,
          Math.min(1, (dBot - bankHeight * 0.32) / Math.max(1.2, bankHeight * 0.68)),
        );
        const wallExposure = topFactor * botFactor;

        // Protruding rock ledges/bosses on vertical cliff facades (`paintedLightSignal > 0`, raised `microRelief`)
        // catch snow early during transition, while recessed shadowed vertical stone faces & dark crevices hold off!
        const localProtrusion = Math.max(
          0,
          Math.min(
            1.0,
            Math.max(0, paintedLightSignal[i] - 0.015) * 5.2 +
              Math.max(0, microRelief - 0.56) * 2.4 +
              Math.max(0, normL - 0.56) * 1.6,
          ),
        );
        const shelfSupport = Math.min(1.0, localProtrusion * Math.min(1.35, drapeScale));
        const creviceHold =
          paintedLightSignal[i] < -0.025 || layer.thinOutline[i] === 1 ? 0.14 : 0;
        cliffPenalty = wallExposure * Math.max(0.05, 0.78 - 0.73 * shelfSupport + creviceHold);
      }

      const sh = coupling.shelter[i];
      const ao = coupling.contactAo[i];
      const path =
        layer.role === LayerRole.Path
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
        const nearShore = distToWater[i] < 12 ? (1.0 - distToWater[i] / 12.0) * 0.28 : 0;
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
          if (cliffTopDist[i] <= cliffTopBand * 0.72 && microRelief >= 0.52) {
            const rankTau = 0.24 + (1.0 - microRelief) * 0.26 + (1.0 - driftWave) * 0.14;
            continuousRank[i] = Math.max(1, Math.min(254, Math.round(rankTau * 254)));
            stageMap[i] = 2;
            toneMap[i] = microRelief >= 0.62 ? 4 : 3;
          } else if (cliffBotDist[i] <= cliffBotBand || microRelief < 0.40) {
            const rankTau = 0.30 + microRelief * 0.24 + (1.0 - driftWave) * 0.14;
            continuousRank[i] = Math.max(1, Math.min(254, Math.round(rankTau * 254)));
            stageMap[i] = 2;
            toneMap[i] = 0; // Wet darkened cliff crevice / base
          }
          continue;
        }

        // Compact localized rain puddles scaled smoothly with scene resolution + concave stone mortar grooves
        const puddlePocket = smoothValueNoise2D(x / (17 * sceneScale), y / (14 * sceneScale), 223 + salt);
        const puddleDetail = smoothValueNoise2D(x / (8.5 * sceneScale), y / (7.5 * sceneScale), 241 + salt);
        const pocketDepth = Math.max(0, (0.72 * puddlePocket + 0.28 * puddleDetail) - 0.58) * 1.15;
        const grooveDepth = Math.max(0, 0.48 - microRelief) * (0.65 + 0.55 * microReliefWeight);
        const pathPocketBonus = path > 0.12 && pocketDepth > 0.04 ? 0.08 : 0;
        const wetPoolScore = pocketDepth + grooveDepth * 0.72 + pathPocketBonus - sh * 0.28;

        if (microRelief >= 0.56 && (path > 0.1 || smoothMacro[i] > -0.25)) {
          // Raised cobblestone faces & wet grass tips catch a subtle Fresnel wet specular sheen (Tone 3..4)
          const sheenStrength = Math.min(1.0, (microRelief - 0.56) * 3.2 + (path > 0.15 ? 0.25 : 0));
          const clampedTau = Math.max(0.24, Math.min(0.96, 0.94 - sheenStrength * 0.58));
          continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
          stageMap[i] = clampedTau <= 0.44 ? 3 : 2;
          toneMap[i] = microRelief >= 0.66 && path > 0.15 ? 4 : 3;
        } else if (wetPoolScore >= 0.20) {
          // Compact borderless rain puddles & cobblestone mortar water film
          // Puddles build gradually across the progress slider (~50% slower early expansion)
          const depthNorm = Math.min(1.0, (wetPoolScore - 0.20) / 0.26);
          const clampedTau = Math.max(0.22, Math.min(0.98, 0.98 - depthNorm * 0.72));
          continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
          stageMap[i] =
            clampedTau <= 0.36 ? 4 : clampedTau <= 0.58 ? 3 : clampedTau <= 0.78 ? 2 : 1;
          toneMap[i] = depthNorm >= 0.48 ? 2 : 1;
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
          layer.role === LayerRole.Ground && distToWater[i] < 16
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
            cliffTopDist[i] <= cliffTopBand && microRelief >= 0.44
              ? 4
              : microRelief >= 0.52 || cliffBotDist[i] <= cliffBotBand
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
          layer.role === LayerRole.Ground && distToWater[i] < 16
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
          if (cliffTopDist[i] <= cliffTopBand && microRelief >= 0.44) {
            toneMap[i] = 4;
          } else if (microRelief >= 0.52 || cliffBotDist[i] <= cliffBotBand) {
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
        const inLavaShoreRim =
          layer.role === LayerRole.Ground && !isVerticalCliffFace[i] && dWater <= 5.5 + smoothMacro[i] * 2.5;
        const radialTaper = Math.max(0, 1.0 - dWater / 26.0);
        const inRadiatingMagmaFault =
          layer.role === LayerRole.Ground &&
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
          toneMap[i] = cliffTopDist[i] <= cliffTopBand && microRelief >= 0.44 ? 3 : microRelief >= 0.54 ? 2 : 1;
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
      // - `GeodesicWavefront` (Petrification): Radial crystalline mineral wavefront expanding from a focal
      //   origin into pale chiselled marble/limestone with carved stone fracture joints.
      // - `PyrolysisWavefront` (Ember Dissolve): Wind-driven wildfire sweep mapped into [0.03..0.72] so
      //   dragging progress to 100% completely engulfs & chars every corner (including bridges!) with glowing embers.
      // -----------------------------------------------------------------------
      if (
        groundMode === GroundPhaseMode.GeodesicWavefront ||
        groundMode === GroundPhaseMode.PyrolysisWavefront
      ) {
        const normX = (x / Math.max(1, width - 1)) - 0.5;
        const normY = (y / Math.max(1, height - 1)) - 0.5;
        let clampedTau: number;
        if (groundMode === GroundPhaseMode.GeodesicWavefront) {
          // Ground petrification nucleates early beneath standing object footprints (`ao`) & cliff bases
          // and expands smoothly so stone visibly spreads across the floor and climbs UP every object's feet!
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
            0.034 * smoothMacro[i] -
            0.022 * (1.0 - microRelief) * microReliefWeight;
          clampedTau = evaluateGeodesicWavefrontTau({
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
        } else {
          const { alongSweep, crossSweep } = evaluatePyrolysisWavefrontBasis(normX, normY, wx, wy);
          const fbmWarp =
            0.036 * smoothMacro[i] +
            0.028 * Math.sin(crossSweep * 7.5 + smoothMacro[i] * 0.65) +
            0.014 * Math.cos(alongSweep * 11.0 - crossSweep * 6.0);
          clampedTau = evaluatePyrolysisWavefrontTau({
            normX,
            normY,
            wx,
            wy,
            extraTerm: fbmWarp - 0.020 * (1.0 - microRelief) * microReliefWeight,
            minTau: 0.03,
            maxTau: 0.72,
          });
        }
        continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
        stageMap[i] =
          clampedTau <= 0.22 ? 1 : clampedTau <= 0.42 ? 2 : clampedTau <= 0.62 ? 3 : 4;

        // Organic rotated isotropic mineral/ember fracture veins (zero axis-aligned brick grid lines!)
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
        const isFractureSeam =
          enableFractureVeins &&
          microRelief < 0.48 &&
          (crack1 < 0.032 || crack2 < 0.028);

        if (groundMode === GroundPhaseMode.GeodesicWavefront) {
          // 5-tone bright pale chiselled marble/limestone relief preserving grass/cobble/cliff detail + carved seams
          if (
            isFractureSeam ||
            microRelief < 0.24 ||
            (isVerticalCliffFace[i] && microRelief < 0.34)
          ) {
            toneMap[i] = 0; // Deep carved joint / mineral fracture seam
          } else if (isVerticalCliffFace[i] || microRelief < 0.38) {
            toneMap[i] = 1; // Shadowed stone relief
          } else if (microRelief < 0.50) {
            toneMap[i] = 2; // Mid pale limestone
          } else if (microRelief < 0.62) {
            toneMap[i] = 3; // Bright alabaster marble face
          } else {
            toneMap[i] = 4; // Chiselled specular marble highlight
          }
        } else {
          // Post-combustion 3D blackened charcoal & smoldering glowing ember veins (Tone 3 stays glowing in crevices!)
          const isEmberSpark =
            isFractureSeam ||
            (microRelief < 0.42 && hashU(x >> 1, y >> 1, 733 + salt) < 0.24);
          if (isEmberSpark) {
            toneMap[i] = 3; // Glowing crimson-orange ember coal inside charred crevice / fracture vein
          } else if (ao > 0.32 || microRelief < 0.42) {
            toneMap[i] = 0; // Deep blackened carbonized charcoal hollow
          } else if (microRelief < 0.60) {
            toneMap[i] = 1; // Dark smoldering soot
          } else {
            toneMap[i] = 2; // Warm charred cinder ridge
          }
        }
        continue;
      }

      // -----------------------------------------------------------------------
      // Phenomenon 1 (Default): Continuous Cryosphere Blanket (WinterSnow - Fearing 2000 SIGGRAPH)
      // Real snowfall progression synchronized with 2.5D Props & Canopies:
      // - Eliminates medium-scale "vitiligo / cow-spot" blobs by replacing 10-25px isotropic blotches
      //   with (1) broad 64-90px wind-swept landscape snowbanks, (2) structural geometry anchors
      //   (shorelines, wall/tree contact pockets, road shoulders, cliff rims), and (3) crisp 2-3px
      //   pixel-art micro-dusting & genuine painted micro-relief matching tree/roof snow cluster scale.
      // - Synchronizes median arrival (`~0.51`, spanning `[0.16..0.88]`) with buildings & canopies
      //   (`~0.53..0.56`) so ground, plateaus, roofs, and trees build snow at a unified visual density!
      // -----------------------------------------------------------------------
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
      // Symmetric, clamped surface relief so high-contrast stone pavers do not jump ahead of flat grass
      const balancedRelief = Math.max(0.15, Math.min(0.85, 0.5 + paintedLightSignal[i] * 2.6));
      const isPavedOrRoad = path > 0.08;
      // Elevated walkway / bridge (`LayerRole.Path` with no underlying Ground — identical over water vs dry empty gully!):
      // preserve crisp dark structural ink outlines & plank gaps, pile thick bright snow pillows on rails/edges,
      // and keep trodden center planks sculpted with 3D snow-drift volume instead of flat recoloring!
      const isElevatedPath = layer.role === LayerRole.Path && intrinsic.elevatedPathMask[i] === 1;
      const isStructuralPathOutline =
        isElevatedPath &&
        luminanceRange >= 0.12 &&
        (layer.thinOutline[i] === 1 || (luminance[i] < 0.22 && paintedLightSignal[i] < -0.04));
      if (isStructuralPathOutline) {
        continue;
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
      // Structural snowdrift anchors: shoreline banks, road shoulders, cliff feet/lips, and sheltered wall/rock bases
      const shoreAnchor =
        layer.role === LayerRole.Ground && !isVerticalCliffFace[i] && distToWater[i] < 14
          ? (1.0 - distToWater[i] / 14.0) * 0.085
          : 0;
      const roadShoulderAnchor =
        !isElevatedPath && path > 0.04 && path < 0.42
          ? Math.sin(((path - 0.04) / 0.38) * Math.PI) * 0.07
          : 0;
      const edgeTrapBonus =
        Math.min(0.095, ao * 0.16) +
        shoreAnchor +
        roadShoulderAnchor +
        elevatedEdgeWeight * 0.18;

      // Broad, sweeping landscape snowdrifts (64-90px wind-elongated bands, zero 12px vitiligo blobs!).
      // Aligns strictly with documented wind vector (135 deg = NW -> SE: `(cos(rad), -sin(rad))`) and
      // scales wind-directional anisotropy continuously from `0` (isotropic calm) to `1` (`windStrength >= 0.35`).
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
      // Stretch smooth noise (whose values cluster near 0.3..0.7) to fill [0..1] cleanly,
      // matching `prop-deposition.ts`'s temporal spread so ground coverage tracks buildings/trees
      // smoothly across 20% -> 37% -> 55% -> 78% -> 100% without a sudden jump at 50%!
      const stretchedDrift = Math.max(0, Math.min(1, (landscapeDrift - 0.22) / 0.56));
      const waveMod = (0.5 - stretchedDrift) * 0.28;

      // Crisp 2-3px pixel-art dusting detail + genuine painted relief (stretched around 0.5)
      const detailField = isPavedOrRoad
        ? 0.54 * (1.0 - microRelief) + 0.26 * (1.0 - subClump) + 0.20 * (1.0 - fineGrain)
        : 0.42 * (1.0 - balancedRelief) + 0.26 * (1.0 - subClump) + 0.32 * (1.0 - fineGrain);
      const stretchedDetail = Math.max(0, Math.min(1, (detailField - 0.24) / 0.52));
      const microMod = (stretchedDetail - 0.5) * (0.34 + 0.26 * microReliefWeight);
      const shelterPenalty = sh * 0.36;

      // On elevated bridges/walkways, snow drifts organically from posts/edges across the planks with
      // smooth continuous gradients (never a flat horizontal step cutoff or straight stripe across planks!)
      // and keeps visibly filling plank centers all the way from 45% to 94%!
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
      const clampedTau = Math.max(0.06, Math.min(0.96, arrivalTau));
      const rank = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
      continuousRank[i] = rank;

      stageMap[i] =
        clampedTau <= 0.26 ? 1 : clampedTau <= 0.46 ? 2 : clampedTau <= 0.72 ? 3 : 4;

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
        // Organic 3D volumetric snow-pillow shading on elevated walkways/bridges (zero constant-Y step/stripe!):
        // sunlit rounded top crests (`Tone 4`), continuous snowdrift slopes (`Tone 3`), and cool shadow
        // ONLY on the physical bottom overhang face (`elevatedBotDist <= 1`), deep plank seams, or drift hollows.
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
}
