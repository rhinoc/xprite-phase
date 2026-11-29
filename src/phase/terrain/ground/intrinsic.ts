import { exactEuclideanDistanceTransform } from "../../../base/edt.js";
import {
  LayerRole,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
} from "../../../base/types/index.js";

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
