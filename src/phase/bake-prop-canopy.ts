import { hashU } from "../base/hash.js";
import {
  GroundPhaseMode,
  LayerRole,
  PropPhaseMode,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../base/types.js";
import { rgbToOklab } from "../palette/oklab.js";
import { evaluateGeometricAffinity } from "./affinity.js";
import { applySandpileAndValleyBridging } from "./morphology.js";
import { assignQuantileStages } from "./quantile.js";

const RAD_PER_DEGREE = Math.PI / 180;
const W_TRI = [1, 2, 3, 4, 5, 4, 3, 2, 1];

export interface PropCanopySurfaceIntrinsic {
  readonly pixL: Float32Array;
  readonly pixA: Float32Array;
  readonly pixB: Float32Array;
  readonly compMap: Int32Array;
  readonly compMinX: readonly number[];
  readonly compMaxX: readonly number[];
  readonly compMinY: readonly number[];
  readonly compMaxY: readonly number[];
  readonly compPixels: readonly (readonly number[])[];
  readonly compCrownMaxY: Int32Array;
  readonly compCelRank: Float32Array;
  readonly topRun: Uint16Array;
  readonly botRun: Uint16Array;
  readonly compLedgeRows: Float32Array;
  readonly smoothLedge: Float32Array;
  readonly boughRunMap: Float32Array;
  readonly dropFromApexMap: Float32Array;
  readonly isPeakedBuilding: Uint8Array;
  readonly isTreeLikeComponent: Uint8Array;
  readonly hasDistinctRoofMaterial: Uint8Array;
  readonly dRoofMap: Float32Array;
  readonly dWallMap: Float32Array;
}

/**
 * Precompute the 2.5D Oklab material clusters, detached foliage crowns, connected component bounds,
 * roof-vs-wall Oklab centroids, 9-tap triangle-smoothed ledge depth, dome-step-aware apex drop,
 * and multi-tier foliage bough runs for a `Prop`, `Canopy`, or `WaterProp` layer.
 * Cached inside `createScenePhaseBaker` so interactive customization sliders evaluate in < 2ms.
 */
export function analyzePropCanopySurfaceIntrinsic(
  layer: LayerGBuffer25D,
): PropCanopySurfaceIntrinsic {
  const {
    width,
    height,
    foreground,
    pixels,
    luminance,
    minLuminance,
    luminanceRange,
    thinOutline,
    ledgeRows,
  } = layer;
  const count = width * height;
  const data = pixels.data;

  const pixL = new Float32Array(count);
  const pixA = new Float32Array(count);
  const pixB = new Float32Array(count);
  const celScore = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    if (!foreground[i]) continue;
    const at = i * 4;
    const [L, a, b] = rgbToOklab(data[at], data[at + 1], data[at + 2]);
    pixL[i] = L;
    pixA[i] = a;
    pixB[i] = b;
    celScore[i] = L + 0.45 * b - 0.20 * a;
  }

  // On Prop layers (including Tier-2 sprite sheets and Tier-3 Auto Props), identify standalone green foliage crowns
  // that do NOT rest on a full-width non-green building wall across their central 50% span.
  const isDetachedFoliageCrown = new Uint8Array(count);
  if (layer.role === LayerRole.Prop) {
    const rawFoliage = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      if (foreground[i] && pixA[i] < -0.014 && pixB[i] > 0.006) {
        rawFoliage[i] = 1;
      }
    }
    const closedFoliage = new Uint8Array(rawFoliage);
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (!foreground[i] || closedFoliage[i]) continue;
        let fn = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (rawFoliage[(y + dy) * width + (x + dx)]) fn++;
          }
        }
        if (fn >= 4) closedFoliage[i] = 1;
      }
    }

    const fVisited = new Uint8Array(count);
    const fQueue = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      if (!closedFoliage[i] || fVisited[i]) continue;
      let head = 0;
      let tail = 0;
      let fMinX = width,
        fMaxX = 0,
        fMinY = height,
        fMaxY = 0;
      fQueue[tail++] = i;
      fVisited[i] = 1;
      while (head < tail) {
        const curr = fQueue[head++];
        const cx = curr % width;
        const cy = (curr / width) | 0;
        if (cx < fMinX) fMinX = cx;
        if (cx > fMaxX) fMaxX = cx;
        if (cy < fMinY) fMinY = cy;
        if (cy > fMaxY) fMaxY = cy;
        if (cx > 0 && closedFoliage[curr - 1] && !fVisited[curr - 1]) {
          fVisited[curr - 1] = 1;
          fQueue[tail++] = curr - 1;
        }
        if (cx < width - 1 && closedFoliage[curr + 1] && !fVisited[curr + 1]) {
          fVisited[curr + 1] = 1;
          fQueue[tail++] = curr + 1;
        }
        if (cy > 0 && closedFoliage[curr - width] && !fVisited[curr - width]) {
          fVisited[curr - width] = 1;
          fQueue[tail++] = curr - width;
        }
        if (cy < height - 1 && closedFoliage[curr + width] && !fVisited[curr + width]) {
          fVisited[curr + width] = 1;
          fQueue[tail++] = curr + width;
        }
      }
      const fSpanX = fMaxX - fMinX + 1;
      const fSpanY = fMaxY - fMinY + 1;
      if (fSpanX < 18 || fSpanY < 16 || tail < 140) continue;

      const cX0 = Math.round(fMinX + fSpanX * 0.22);
      const cX1 = Math.round(fMaxX - fSpanX * 0.22);
      const cY0 = Math.round(fMinY + fSpanY * 0.42);
      const cY1 = Math.round(fMaxY - fSpanY * 0.08);
      let boxFg = 0;
      let boxNonFoliage = 0;
      for (let cy = cY0; cy <= cY1; cy++) {
        const row = cy * width;
        for (let cx = cX0; cx <= cX1; cx++) {
          const wi = row + cx;
          if (foreground[wi]) {
            boxFg++;
            if (!closedFoliage[wi]) boxNonFoliage++;
          }
        }
      }
      // A mossy building roof (e.g. Ninja Adventure cabin) encloses a non-foliage wooden gable wall (> 24% of lower-center box),
      // whereas a true tree crown's interior is solid foliage (< 18% non-foliage)!
      const interiorWallRatio = boxFg > 0 ? boxNonFoliage / boxFg : 1;
      if (interiorWallRatio < 0.22) {
        for (let k = 0; k < tail; k++) {
          isDetachedFoliageCrown[fQueue[k]] = 1;
        }
      }
    }
  }

  const compMap = new Int32Array(count).fill(-1);
  const compMinX: number[] = [];
  const compMaxX: number[] = [];
  const compMinY: number[] = [];
  const compMaxY: number[] = [];
  const queue = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    if (!foreground[i] || compMap[i] >= 0) continue;
    const cid = compMaxY.length;
    const isFol = isDetachedFoliageCrown[i];
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = i;
    compMap[i] = cid;
    let minX = i % width;
    let maxX = minX;
    let minY = (i / width) | 0;
    let maxY = minY;
    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cx = cur % width;
      const cy = (cur / width) | 0;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          if (
            foreground[ni] &&
            compMap[ni] < 0 &&
            isDetachedFoliageCrown[ni] === isFol
          ) {
            compMap[ni] = cid;
            queue[qTail++] = ni;
          }
        }
      }
    }
    compMinX.push(minX);
    compMaxX.push(maxX);
    compMinY.push(minY);
    compMaxY.push(maxY);
  }

  const topRun = new Uint16Array(count);
  const botRun = new Uint16Array(count);
  const compLedgeRows = new Float32Array(count).fill(999);
  for (let x = 0; x < width; x++) {
    let r = 0;
    let cLedge = 999;
    let prevCid = -1;
    for (let y = 0; y < height; y++) {
      const i = y * width + x;
      if (!foreground[i]) {
        r = 0;
        cLedge = 999;
        prevCid = -1;
      } else {
        const cid = compMap[i];
        if (cid !== prevCid) {
          r = 1;
          cLedge = 0;
          prevCid = cid;
        } else {
          r++;
          cLedge = ledgeRows[i] === 0 ? 0 : Math.min(999, cLedge + 1);
        }
        topRun[i] = r;
        compLedgeRows[i] = Math.min(ledgeRows[i], cLedge);
      }
    }
    let br = 0;
    prevCid = -1;
    for (let y = height - 1; y >= 0; y--) {
      const i = y * width + x;
      if (!foreground[i]) {
        br = 0;
        prevCid = -1;
      } else {
        const cid = compMap[i];
        if (cid !== prevCid) {
          br = 1;
          prevCid = cid;
        } else {
          br++;
        }
        botRun[i] = br;
      }
    }
  }

  const compPixels: number[][] = Array.from({ length: compMaxY.length }, () => []);
  for (let i = 0; i < count; i++) {
    if (!foreground[i]) continue;
    const cid = compMap[i];
    if (cid >= 0) compPixels[cid].push(i);
  }

  const compCelRank = new Float32Array(count).fill(0.5);
  for (let cid = 0; cid < compPixels.length; cid++) {
    const list = compPixels[cid].filter(
      (idx) => !thinOutline[idx] && (luminance[idx] - minLuminance) / luminanceRange >= 0.16,
    );
    if (list.length < 4) continue;
    let sumCel = 0;
    let minCel = Infinity;
    let maxCel = -Infinity;
    for (const idx of list) {
      const s = celScore[idx];
      sumCel += s;
      if (s < minCel) minCel = s;
      if (s > maxCel) maxCel = s;
    }
    const meanCel = sumCel / list.length;
    const spanCel = Math.max(0.04, maxCel - minCel);
    for (const idx of list) {
      const delta = celScore[idx] - meanCel;
      if (Math.abs(delta) < 0.012) {
        compCelRank[idx] = 0.55;
      } else {
        compCelRank[idx] = Math.max(0, Math.min(1, 0.52 + (delta / spanCel) * 1.15));
      }
    }
  }

  const isPeakedBuilding = new Uint8Array(compMaxY.length);
  const isTreeLikeComponent = new Uint8Array(compMaxY.length);
  const compCrownMaxY = new Int32Array(compMaxY.length);
  const hasDistinctRoofMaterial = new Uint8Array(compMaxY.length);
  const dRoofMap = new Float32Array(count);
  const dWallMap = new Float32Array(count);

  for (let cid = 0; cid < compMaxY.length; cid++) {
    compCrownMaxY[cid] = compMaxY[cid];
    const cSpanX = compMaxX[cid] - compMinX[cid] + 1;
    const cSpanY = compMaxY[cid] - compMinY[cid] + 1;
    if (cSpanX < 20 || cSpanY < 20) continue;

    const rowMinX = new Int32Array(cSpanY).fill(width);
    const rowMaxX = new Int32Array(cSpanY).fill(-1);
    let greenFoliageCount = 0;
    for (const idx of compPixels[cid]) {
      const px = idx % width;
      const py = (idx / width) | 0;
      const ry = py - compMinY[cid];
      if (px < rowMinX[ry]) rowMinX[ry] = px;
      if (px > rowMaxX[ry]) rowMaxX[ry] = px;
      if (pixA[idx] < -0.015 && pixB[idx] > 0.01) {
        greenFoliageCount++;
      }
    }
    const foliageRatio = compPixels[cid].length > 0 ? greenFoliageCount / compPixels[cid].length : 0;
    let lastWideRow = Math.round(cSpanY * 0.78);
    for (let ry = Math.round(cSpanY * 0.35); ry < cSpanY; ry++) {
      const rw = rowMaxX[ry] >= rowMinX[ry] ? rowMaxX[ry] - rowMinX[ry] + 1 : 0;
      if (rw >= cSpanX * 0.42) {
        lastWideRow = ry;
      }
    }
    compCrownMaxY[cid] = compMinY[cid] + lastWideRow;

    if (layer.role !== LayerRole.Prop || cSpanX < 28 || cSpanY < 30) continue;

    const baseZoneTop = Math.max(compMinY[cid], Math.round(compMaxY[cid] - cSpanY * 0.18));
    let baseMinX = compMaxX[cid];
    let baseMaxX = compMinX[cid];
    for (const idx of compPixels[cid]) {
      const py = (idx / width) | 0;
      if (py >= baseZoneTop) {
        const px = idx % width;
        if (px < baseMinX) baseMinX = px;
        if (px > baseMaxX) baseMaxX = px;
      }
    }
    const baseSpanX = Math.max(0, baseMaxX - baseMinX + 1);
    if (
      isDetachedFoliageCrown[compPixels[cid][0]] === 1 ||
      (foliageRatio >= 0.30 && baseSpanX < cSpanX * 0.46) ||
      (foliageRatio >= 0.48 && baseSpanX < cSpanX * 0.82)
    ) {
      isTreeLikeComponent[cid] = 1;
      continue;
    }
    if (cSpanX < 44 || cSpanX > 165 || cSpanY < 42 || cSpanY > 165) continue;

    const topYAtX = (x: number): number => {
      for (let y = compMinY[cid]; y <= compMaxY[cid]; y++) {
        if (compMap[y * width + x] === cid) return y;
      }
      return compMaxY[cid];
    };

    const midX = (compMinX[cid] + compMaxX[cid]) * 0.5;
    const leftX = compMinX[cid] + 4;
    const rightX = compMaxX[cid] - 4;
    const midTopY = topYAtX(Math.round(midX));
    const sideTopY = Math.min(topYAtX(leftX), topYAtX(rightX));
    if (sideTopY - midTopY < 7) continue;

    isPeakedBuilding[cid] = 1;
    const halfSpanX = Math.max(1, cSpanX * 0.5);

    let sumRoofL = 0,
      sumRoofA = 0,
      sumRoofB = 0,
      roofSamples = 0;
    let sumWallL = 0,
      sumWallA = 0,
      sumWallB = 0,
      wallSamples = 0;
    for (const idx of compPixels[cid]) {
      if (thinOutline[idx]) continue;
      const relL = (luminance[idx] - minLuminance) / luminanceRange;
      if (relL < 0.18) continue;
      const px = idx % width;
      const py = (idx / width) | 0;
      const relY = (py - compMinY[cid]) / Math.max(1, cSpanY);
      const sFrac = Math.min(1.0, Math.abs(px - midX) / (halfSpanX * 0.78));
      if (relY >= 0.04 && relY <= 0.44 && compLedgeRows[idx] <= 6.5) {
        sumRoofL += pixL[idx];
        sumRoofA += pixA[idx];
        sumRoofB += pixB[idx];
        roofSamples++;
      } else if (relY >= 0.58 && relY <= 0.90 && sFrac < 0.42) {
        sumWallL += pixL[idx];
        sumWallA += pixA[idx];
        sumWallB += pixB[idx];
        wallSamples++;
      }
    }
    const roofL = roofSamples > 0 ? sumRoofL / roofSamples : 0.65;
    const roofA = roofSamples > 0 ? sumRoofA / roofSamples : 0;
    const roofB = roofSamples > 0 ? sumRoofB / roofSamples : 0;
    const wallL = wallSamples > 0 ? sumWallL / wallSamples : roofL;
    const wallA = wallSamples > 0 ? sumWallA / wallSamples : roofA;
    const wallB = wallSamples > 0 ? sumWallB / wallSamples : roofB;
    const roofWallContrast =
      roofSamples > 6 && wallSamples > 6
        ? Math.sqrt(
            0.25 * (roofL - wallL) ** 2 + (roofA - wallA) ** 2 + (roofB - wallB) ** 2,
          )
        : 0;
    if (roofWallContrast > 0.055) {
      hasDistinctRoofMaterial[cid] = 1;
    }

    for (const i of compPixels[cid]) {
      dRoofMap[i] = Math.sqrt(
        0.22 * (pixL[i] - roofL) ** 2 + (pixA[i] - roofA) ** 2 + (pixB[i] - roofB) ** 2,
      );
      dWallMap[i] = Math.sqrt(
        0.22 * (pixL[i] - wallL) ** 2 + (pixA[i] - wallA) ** 2 + (pixB[i] - wallB) ** 2,
      );
    }
  }

  const smoothLum = new Float32Array(count);
  const smoothLedge = new Float32Array(count);
  const dropFromApexMap = new Float32Array(count);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];

      let lSum = 0;
      let lCnt = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        const nrow = ny * width;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = nrow + nx;
          if (foreground[ni]) {
            lSum += luminance[ni];
            lCnt++;
          }
        }
      }
      smoothLum[i] = lCnt > 0 ? lSum / lCnt : luminance[i];

      let dSum = 0;
      let wSum = 0;
      for (let dx = -4; dx <= 4; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= width) continue;
        const ni = row + nx;
        if (foreground[ni] && compMap[ni] === cid) {
          const w = W_TRI[dx + 4];
          dSum += w * compLedgeRows[ni];
          wSum += w;
        }
      }
      const horizMean = wSum > 0 ? dSum / wSum : compLedgeRows[i];
      smoothLedge[i] = Math.max(compLedgeRows[i], 0.42 * compLedgeRows[i] + 0.58 * horizMean);

      // Dome-step-aware local apex marching:
      // March left and right along the current dome contour while column ledge starts change smoothly (<= 4px/col).
      // Stops at abrupt dome-to-dome step junctions (e.g. Ninja Adventure's 3-dome tree), while suppressing tiny (< 6px)
      // side leaf protrusions on the flank of a taller tree crown!
      const yStart = y - compLedgeRows[i];
      let localApexY = yStart;
      let shelfSpan = 1;
      let abuttingDeepApex = yStart;

      let prevStart = yStart;
      for (let dx = -1; dx >= -16; dx--) {
        const nx = x + dx;
        if (nx < 0) break;
        const ni = row + nx;
        if (!foreground[ni] || compMap[ni] !== cid) break;
        const nyStart = y - compLedgeRows[ni];
        if (Math.abs(nyStart - prevStart) <= 4) {
          shelfSpan++;
          if (nyStart < localApexY) localApexY = nyStart;
          prevStart = nyStart;
        } else {
          if (nyStart < abuttingDeepApex) abuttingDeepApex = nyStart;
          break;
        }
      }

      prevStart = yStart;
      for (let dx = 1; dx <= 16; dx++) {
        const nx = x + dx;
        if (nx >= width) break;
        const ni = row + nx;
        if (!foreground[ni] || compMap[ni] !== cid) break;
        const nyStart = y - compLedgeRows[ni];
        if (Math.abs(nyStart - prevStart) <= 4) {
          shelfSpan++;
          if (nyStart < localApexY) localApexY = nyStart;
          prevStart = nyStart;
        } else {
          if (nyStart < abuttingDeepApex) abuttingDeepApex = nyStart;
          break;
        }
      }

      if (shelfSpan < 6 && abuttingDeepApex < localApexY - 5) {
        localApexY = abuttingDeepApex;
      }
      dropFromApexMap[i] = Math.max(0, yStart - localApexY);
    }
  }

  const compMeanLum = new Float32Array(compMaxY.length);
  const compStdLum = new Float32Array(compMaxY.length).fill(0.05);
  for (let cid = 0; cid < compMaxY.length; cid++) {
    const crownMax = compCrownMaxY[cid];
    let sum = 0;
    let sum2 = 0;
    let cnt = 0;
    for (const idx of compPixels[cid]) {
      const py = (idx / width) | 0;
      if (py <= crownMax && !thinOutline[idx]) {
        const l = smoothLum[idx];
        sum += l;
        sum2 += l * l;
        cnt++;
      }
    }
    if (cnt > 4) {
      const mean = sum / cnt;
      compMeanLum[cid] = mean;
      compStdLum[cid] = Math.sqrt(Math.max(1e-4, sum2 / cnt - mean * mean));
    }
  }

  const boughRunMap = new Float32Array(count).fill(999);
  for (let x = 0; x < width; x++) {
    let bRun = 999;
    let sawCrease = false;
    let prevCid = -1;
    for (let y = 0; y < height; y++) {
      const i = y * width + x;
      const cid = compMap[i];
      if (!foreground[i] || cid < 0 || cid !== prevCid) {
        bRun = 999;
        sawCrease = false;
        prevCid = cid;
        continue;
      }
      const meanL = compMeanLum[cid];
      const stdL = compStdLum[cid];
      const sl = smoothLum[i];
      if (sl < meanL - 0.16 * stdL) {
        sawCrease = true;
        bRun = 999;
      } else if (sawCrease && sl >= meanL + 0.10 * stdL) {
        bRun = 0;
        sawCrease = false;
      } else if (bRun < 999) {
        if (sl >= meanL - 0.02 * stdL) bRun++;
        else bRun = 999;
      }
      boughRunMap[i] = bRun;
    }
  }

  return {
    pixL,
    pixA,
    pixB,
    compMap,
    compMinX,
    compMaxX,
    compMinY,
    compMaxY,
    compPixels,
    compCrownMaxY,
    compCelRank,
    topRun,
    botRun,
    compLedgeRows,
    smoothLedge,
    boughRunMap,
    dropFromApexMap,
    isPeakedBuilding,
    isTreeLikeComponent,
    hasDistinctRoofMaterial,
    dRoofMap,
    dWallMap,
  };
}

/**
 * Bake 2.5D phase stages, continuous arrival ranks, and 5-tone shading for a `Prop`, `Canopy`, or `WaterProp` layer.
 */
export function bakePropOrCanopyLayer(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  coupling: CrossLayerCoupling,
  preset: PhasePresetConfig,
  windAngleDeg: number,
  wx: number,
  wy: number,
  jitter: Float32Array,
  useLayered25D: boolean,
  useMorphology: boolean,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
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
    paintedLightSignal,
    normalX,
    normalY,
    normalZ,
    ledgeRows,
    maxCapDepth,
  } = layer;
  const {
    pixA,
    pixB,
    compMap,
    compMinX,
    compMaxX,
    compMinY,
    compMaxY,
    compPixels,
    compCrownMaxY,
    compCelRank,
    topRun,
    botRun,
    compLedgeRows,
    smoothLedge,
    boughRunMap,
    dropFromApexMap,
    isPeakedBuilding,
    isTreeLikeComponent,
    hasDistinctRoofMaterial,
    dRoofMap,
    dWallMap,
  } = intrinsic;
  const count = width * height;
  const surface = preset.surface ?? {};
  const roofSlopeDepth = surface.roofSlopeDepth ?? 0.54;
  const gableArchSlope = surface.gableArchSlope ?? 0.37;
  const celBandContrast = surface.celBandContrast ?? 0.55;
  const ops = preset.operators ?? {};
  const propMode = ops.propMode ?? PropPhaseMode.TopBlanket;
  const groundMode = ops.groundMode ?? GroundPhaseMode.CryoBlanket;
  const enableFractureVeins = ops.enableFractureVeins ?? false;
  const isWavefrontPreset =
    propMode === PropPhaseMode.UpwardPetrify ||
    propMode === PropPhaseMode.UpwardPyrolysis;

  const eligibleMask = new Uint8Array(count);
  const scoreMap = new Float32Array(count);

  const roofExposure = new Float32Array(count);
  for (let cid = 0; cid < compMaxY.length; cid++) {
    if (!isPeakedBuilding[cid]) continue;
    const cSpanX = compMaxX[cid] - compMinX[cid] + 1;
    const cSpanY = compMaxY[cid] - compMinY[cid] + 1;
    const midX = (compMinX[cid] + compMaxX[cid]) * 0.5;
    const halfSpanX = Math.max(1, cSpanX * 0.5);
    const distinctMat = hasDistinctRoofMaterial[cid] === 1;

    for (let x = compMinX[cid]; x <= compMaxX[cid]; x++) {
      let colTop = compMaxY[cid];
      for (let y = compMinY[cid]; y <= compMaxY[cid]; y++) {
        if (compMap[y * width + x] === cid) {
          colTop = y;
          break;
        }
      }
      const sideFrac = Math.min(1.0, Math.abs(x - midX) / (halfSpanX * 0.78));
      for (let y = colTop; y <= compMaxY[cid]; y++) {
        const i = y * width + x;
        if (compMap[i] !== cid) continue;
        const hComp = (compMaxY[cid] - y) / Math.max(1, cSpanY);

        let archRatio = Math.min(0.92, roofSlopeDepth + gableArchSlope * sideFrac);
        if (distinctMat) {
          const dRoof = dRoofMap[i];
          const dWall = dWallMap[i];
          if (dWall < dRoof - 0.012 && compLedgeRows[i] > 5.0 && y - colTop > 5) {
            continue;
          }
          if (dRoof < dWall - 0.008 && dRoof <= 0.072 && !(sideFrac < 0.48 && hComp < 0.28)) {
            archRatio = Math.max(archRatio, 0.90);
          }
        }
        const gableArchY = compMinY[cid] + cSpanY * archRatio + 2.4 * jitter[i];
        const distAboveArch = gableArchY - y;
        if (distAboveArch > -3.0) {
          roofExposure[i] = Math.max(0.05, Math.min(1.0, (distAboveArch + 3.0) / 7.5));
        }
      }
    }
  }

  if (!useLayered25D) {
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        const relLum = (luminance[i] - minLuminance) / luminanceRange;
        const dj = ledgeRows[i] + 0.6 * jitter[i];
        if (dj < 3.2 && luminance[i] > 0.28 && !(dj < 0.5 && relLum < 0.15)) {
          eligibleMask[i] = 1;
          scoreMap[i] =
            0.35 * (dj / 3.2) + 0.25 * (1.0 - luminance[i]) + 0.4 * hashU(x, y, 62 + salt);
        }
      }
    }
  } else {
    const affinity = evaluateGeometricAffinity(layer, coupling, preset, windAngleDeg);
    const isCanopyPixel = new Uint8Array(count);
    const canopyEligible = new Uint8Array(count);
    const canopyScore = new Float32Array(count);

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;

        if (!isWavefrontPreset && thinOutline[i] && compLedgeRows[i] === 0) continue;

        const relLum = (luminance[i] - minLuminance) / luminanceRange;
        const inDeepShadow = paintedLightSignal[i] < -0.13 && relLum < 0.08;
        if (!isWavefrontPreset && inDeepShadow) continue;

        const cid = compMap[i];
        const windDot = normalX[i] * wx + normalY[i] * wy;
        const upAlign = Math.max(0, 0.65 * normalY[i] + 0.35 * windDot);
        const maxD = maxCapDepth[i] * (0.75 + 0.45 * upAlign);
        const dj = compLedgeRows[i] + 0.55 * jitter[i];
        const microRelief = Math.max(0, Math.min(1, 0.54 + paintedLightSignal[i] * 3.8));
        const isLowerCelBand = compCelRank[i] < 0.38 * Math.min(1.35, celBandContrast * 1.6);

        let eligible = false;
        let score = 0;
        const isCanopyOrTree =
          layer.role === LayerRole.Canopy || (cid >= 0 && isTreeLikeComponent[cid] === 1);
        const isGreenFoliagePx = pixA[i] < -0.014 && pixB[i] > 0.012 && !thinOutline[i];

        // ---------------------------------------------------------------------
        // Phenomenon 2: Botanical Pigment Senescence & Discrete Litter (`PropPhaseMode.FoliarSenescence`)
        // - Mochizuki et al. (2007): Green foliage crowns undergo chlorophyll -> anthocyanin/carotenoid
        //   pigment phase transition from sun-exposed outer/upper boughs inward, preserving 100% of 3D leaf shading!
        // - Non-foliage buildings & props only catch discrete 2-4px fallen petals/leaves on ledges & eaves!
        // ---------------------------------------------------------------------
        if (propMode === PropPhaseMode.FoliarSenescence) {
          const cMinY = cid >= 0 ? compMinY[cid] : 0;
          const crownMaxY = cid >= 0 ? compCrownMaxY[cid] : height - 1;
          const crownSpanY = Math.max(12, crownMaxY - cMinY + 1);
          const crownRelY = Math.max(0, (y - cMinY) / crownSpanY);
          const cSpanX = cid >= 0 ? compMaxX[cid] - compMinX[cid] + 1 : width;
          const cSpanY = cid >= 0 ? compMaxY[cid] - compMinY[cid] + 1 : height;
          // A tree trunk is brown/grey wood bark (never green foliage!), so green lobes at the bottom of a multi-tree cluster are never cut off as trunk
          const isTrunk =
            !isGreenFoliagePx &&
            (y > crownMaxY + 2 ||
              (topRun[i] >= 12 && botRun[i] <= 18 && botRun[i] > 2));

          // Full-crown botanical foliar pigment phase transition ONLY on actual tree canopies!
          // (Never convert mossy stone statues, watchtowers, or blue-armored knights into cherry blossoms!)
          if (isCanopyOrTree && !isTrunk && isGreenFoliagePx) {
            if (!thinOutline[i] && relLum >= 0.14) {
              eligible = true;
              const driftJ = (jitter[i] + 1.0) * 0.5;
              score =
                0.38 * Math.min(1.0, crownRelY) +
                0.38 * (1.0 - compCelRank[i]) +
                0.14 * Math.min(1.0, compLedgeRows[i] / 18.0) +
                0.10 * driftJ;
            }
          } else if (!isCanopyOrTree && cSpanX >= 22 && cSpanY >= 22) {
            // Discrete 2-4px fallen petals / autumn leaves resting strictly on building roof slopes & top horizontal ledges
            const cellY = (y / 2) | 0;
            const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
            const cellH = hashU(cellX, cellY, 401 + salt);
            const pixH = hashU(x, y, 409 + salt);
            const rExp = cid >= 0 && isPeakedBuilding[cid] ? roofExposure[i] : 0;
            const onRoofOrTopLedge =
              !thinOutline[i] &&
              relLum >= 0.18 &&
              ((rExp > 0.22 && compLedgeRows[i] <= 4.5) || compLedgeRows[i] <= 1.8);
            if (onRoofOrTopLedge && cellH < 0.18 && pixH < 0.72) {
              eligible = true;
              score = 0.25 + 0.65 * (cellH / 0.18);
            }
          }
        } else if (propMode === PropPhaseMode.FresnelWetSheen) {
          // -------------------------------------------------------------------
          // Phenomenon 3: Wet Porous Surfaces & Fresnel Specular Sheen (`PropPhaseMode.FresnelWetSheen` - Jensen et al. 1999)
          // Base materials are darkened/saturated by wetness; only crisp 1px upward rims catch cool Fresnel
          // specular glints (Tone 3..4) and bottom 2px building walls show capillary rising damp (Tone 0)!
          // -------------------------------------------------------------------
          const distFromBase = cid >= 0 ? compMaxY[cid] - y : 99;
          const cSpanY = cid >= 0 ? compMaxY[cid] - compMinY[cid] + 1 : height;
          const isWetSpecularRidge =
            !thinOutline[i] &&
            compLedgeRows[i] <= 1.2 &&
            paintedLightSignal[i] >= 0.005 &&
            relLum >= 0.24;
          const isRisingDampBase =
            !isCanopyOrTree && cSpanY >= 20 && !thinOutline[i] && distFromBase <= 2 && relLum >= 0.16;
          if (isWetSpecularRidge || isRisingDampBase) {
            eligible = true;
            score = isWetSpecularRidge
              ? 0.18 + 0.45 * Math.min(1.0, compLedgeRows[i] / 1.5)
              : 0.55 + 0.12 * distFromBase;
          }
        } else if (propMode === PropPhaseMode.EpiphyticMoss) {
          // -------------------------------------------------------------------
          // Phenomenon 4: Hygroscopic Lichen, Epiphytic Bough Moss & Ruin Overgrowth (`PropPhaseMode.EpiphyticMoss`)
          // - Excludes small characters, animals, and multi-limb warrior sprites (`fillRatio < 0.56`)!
          // - On trees (`isCanopyOrTree`): colonizes both the lower wooden trunk base AND forms
          //   2D-morphologically-despeckled epiphytic bough moss cushions & hanging vine tendrils on upper boughs!
          // - On buildings, towers, mines, wells & pillars: forms cohesive roof-eave/ledge moss cushions + basal foundation moss!
          // -------------------------------------------------------------------
          const cSpanX = cid >= 0 ? Math.max(1, compMaxX[cid] - compMinX[cid] + 1) : width;
          const cSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - compMinY[cid] + 1) : height;
          const distFromBase = cid >= 0 ? compMaxY[cid] - y : 0;
          const driftJ = (jitter[i] + 1.0) * 0.5;

          if (isCanopyOrTree) {
            const cMinY = cid >= 0 ? compMinY[cid] : 0;
            const crownMaxY = cid >= 0 ? compCrownMaxY[cid] : height - 1;
            const crownSpanY = Math.max(12, crownMaxY - cMinY + 1);
            const crownRelY = Math.max(0, (y - cMinY) / crownSpanY);

            // Basal moss climbing up the bottom of the wooden tree trunk
            if (!isGreenFoliagePx && !thinOutline[i] && distFromBase <= 3.5 + 2.5 * driftJ && relLum >= 0.15) {
              eligible = true;
              score = 0.22 + 0.45 * (distFromBase / 6.0);
              continue;
            }
            if (
              y > crownMaxY + 2 ||
              (topRun[i] >= 12 && botRun[i] <= 18 && botRun[i] > 2 && pixA[i] > -0.015)
            ) {
              continue;
            }
            isCanopyPixel[i] = 1;
            // Cohesive epiphytic moss & hanging vine cushions on upper boughs (65% depth of snow, despeckled!)
            const depthScale = 0.52 + 0.58 * roofSlopeDepth;
            const lobeWave =
              0.65 * jitter[i] +
              0.60 * Math.sin(x * 0.36 + y * 0.14 + salt) +
              0.35 * Math.cos(x * 0.20 - y * 0.22);
            const colHeight = topRun[i] + botRun[i];
            const crownScaleD = Math.max(
              maxCapDepth[i] * 0.92,
              Math.min(8.2, 1.8 + 0.13 * Math.min(crownSpanY, colHeight * 1.15)),
            );
            const domeMaxD =
              Math.max(0, crownScaleD - 0.68 * dropFromApexMap[i]) * depthScale +
              0.75 * lobeWave;
            const hasLateralMargin =
              x >= 3 &&
              x < width - 3 &&
              foreground[i - 3] === 1 &&
              foreground[i + 3] === 1;
            const maxBoughD = (3.2 + 0.55 * lobeWave) * depthScale;
            const isCoherentBoughCushion =
              crownRelY >= 0.20 &&
              crownRelY <= 0.64 &&
              botRun[i] >= 8 &&
              hasLateralMargin &&
              boughRunMap[i] <= maxBoughD;
            const inUpperDome =
              smoothLedge[i] < domeMaxD && (crownSpanY > 85 || crownRelY <= 0.40);

            if ((inUpperDome || isCoherentBoughCushion) && !thinOutline[i] && relLum >= 0.18) {
              const depthRatio = inUpperDome
                ? Math.max(0, smoothLedge[i] / Math.max(1.5, domeMaxD))
                : 0.46 + 0.22 * (boughRunMap[i] / Math.max(1.5, maxBoughD));
              canopyEligible[i] = 1;
              canopyScore[i] = 0.48 * depthRatio - 0.10 * affinity[i] + 0.12 * driftJ;
            }
            continue;
          }

          // Exclude small character/animal sprites (ninjas, pigs, slimes, sheep) and multi-limb warrior/scarecrow sprites
          // (whose bounding-box fill ratio `area / (spanX * spanY)` is < 0.56 due to outstretched weapons/arms/limbs!)
          const compArea = cid >= 0 ? compPixels[cid].length : count;
          const fillRatio = compArea / Math.max(1, cSpanX * cSpanY);
          const isCharacterLike =
            (cSpanX < 28 && cSpanY < 28) ||
            (layer.role === LayerRole.Prop &&
              !isPeakedBuilding[cid] &&
              cSpanX <= 64 &&
              cSpanY <= 64 &&
              fillRatio < 0.56);
          if (isCharacterLike || thinOutline[i] || relLum < 0.16) {
            continue;
          }

          const bankH = 2.8 + 2.6 * driftJ + 1.2 * (1.0 - microRelief);
          if (distFromBase <= bankH) {
            eligible = true;
            score = 0.18 + 0.42 * (distFromBase / Math.max(1, bankH));
          } else if (cid >= 0 && isPeakedBuilding[cid]) {
            const rExp = roofExposure[i];
            const isStructuralCrevice =
              relLum < 0.17 ||
              (paintedLightSignal[i] < -0.042 && compLedgeRows[i] > 2.0) ||
              (rExp < 0.48 * Math.min(1.4, celBandContrast * 1.6) &&
                (isLowerCelBand || paintedLightSignal[i] < -0.015));
            if (rExp > 0.24 && !isStructuralCrevice && compLedgeRows[i] <= 6.2) {
              eligible = true;
              score =
                0.28 * (compLedgeRows[i] / 6.5) +
                0.32 * (1.0 - rExp) +
                0.18 * (1.0 - microRelief) +
                0.12 * driftJ;
            }
          } else if (
            dj < Math.min(3.8, maxD * 0.78) &&
            (upAlign > 0.05 || compLedgeRows[i] <= 2.0) &&
            paintedLightSignal[i] >= -0.04
          ) {
            eligible = true;
            score = 0.26 + 0.48 * (dj / 3.8) + 0.14 * driftJ;
          }
        } else if (propMode === PropPhaseMode.AeolianDrift) {
          // -------------------------------------------------------------------
          // Phenomenon 5: Aeolian Leeward Basal Sandbanks & Windward Ledge/Roof Drifts (`PropPhaseMode.AeolianDrift`)
          // - On buildings & props: wedge-shaped basal sandbank at foundation + windward lower roof eave & timber ledge sand drifts
          // - On trees (`isCanopyOrTree`): basal trunk sandbank + thin windward-facing upper bough sand dusting (morphologically despeckled!)
          // -------------------------------------------------------------------
          const distFromBase = cid >= 0 ? compMaxY[cid] - y : 99;
          const cMidX = cid >= 0 ? (compMinX[cid] + compMaxX[cid]) * 0.5 : width * 0.5;
          const cSpanX = cid >= 0 ? Math.max(1, compMaxX[cid] - compMinX[cid] + 1) : width;
          const windSideBias = Math.max(-0.4, Math.min(0.6, ((x - cMidX) / (cSpanX * 0.5)) * (-wx)));
          const driftJ = (jitter[i] + 1.0) * 0.5;

          if (isCanopyOrTree) {
            const cMinY = cid >= 0 ? compMinY[cid] : 0;
            const crownMaxY = cid >= 0 ? compCrownMaxY[cid] : height - 1;
            const crownSpanY = Math.max(12, crownMaxY - cMinY + 1);
            const crownRelY = Math.max(0, (y - cMinY) / crownSpanY);

            // Basal sandbank around bottom of tree trunk
            if (distFromBase <= 2.2 + 2.0 * driftJ && relLum >= 0.16 && !thinOutline[i]) {
              eligible = true;
              score = 0.20 + 0.35 * (distFromBase / 4.0);
              continue;
            }
            if (
              y > crownMaxY + 2 ||
              (topRun[i] >= 12 && botRun[i] <= 18 && botRun[i] > 2 && pixA[i] > -0.015)
            ) {
              continue;
            }
            isCanopyPixel[i] = 1;
            // Thin windward-biased sand dusting on upper tree dome & bough ledges (45% thickness of snow)
            const depthScale = (0.42 + 0.45 * roofSlopeDepth) * (0.85 + 0.45 * Math.max(0, windSideBias));
            const lobeWave =
              0.55 * jitter[i] +
              0.55 * Math.sin(x * 0.36 + y * 0.14 + salt) +
              0.35 * Math.cos(x * 0.20 - y * 0.22);
            const colHeight = topRun[i] + botRun[i];
            const crownScaleD = Math.max(
              maxCapDepth[i] * 0.85,
              Math.min(7.5, 1.8 + 0.12 * Math.min(crownSpanY, colHeight * 1.1)),
            );
            const domeMaxD =
              Math.max(0, crownScaleD - 0.68 * dropFromApexMap[i]) * depthScale +
              0.65 * lobeWave;
            const inUpperDome =
              smoothLedge[i] < domeMaxD && (crownSpanY > 85 || crownRelY <= 0.36);
            if (inUpperDome && !thinOutline[i] && relLum >= 0.18) {
              canopyEligible[i] = 1;
              canopyScore[i] =
                0.35 + 0.48 * (smoothLedge[i] / Math.max(1.2, domeMaxD)) + 0.12 * driftJ;
            }
            continue;
          }

          // Peaked buildings & props: wedge-shaped basal sandbank + clean roof eave/ledge sand drift
          const bankH = 2.8 + 2.6 * driftJ + 1.8 * Math.max(0, windSideBias) + 1.2 * microRelief;
          if (!thinOutline[i] && distFromBase <= bankH && relLum >= 0.16) {
            eligible = true;
            score = 0.14 + 0.42 * (distFromBase / Math.max(1, bankH));
          } else if (cid >= 0 && isPeakedBuilding[cid]) {
            const rExp = roofExposure[i];
            const isStructuralCrevice =
              thinOutline[i] ||
              relLum < 0.17 ||
              (paintedLightSignal[i] < -0.042 && compLedgeRows[i] > 2.0) ||
              (rExp < 0.52 * Math.min(1.4, celBandContrast * 1.6) &&
                (isLowerCelBand || paintedLightSignal[i] < -0.015));
            if (rExp > 0.28 && !isStructuralCrevice && compLedgeRows[i] <= 4.8) {
              eligible = true;
              score = 0.34 + 0.38 * (compLedgeRows[i] / 5.0) + 0.18 * (1.0 - rExp);
            }
          } else if (
            !thinOutline[i] &&
            relLum >= 0.20 &&
            dj < Math.min(3.2, maxD * 0.68) &&
            (upAlign > 0.08 || compLedgeRows[i] <= 1.8) &&
            paintedLightSignal[i] >= -0.035
          ) {
            eligible = true;
            score = 0.32 + 0.45 * (dj / 3.2);
          }
        } else if (isWavefrontPreset) {
          // -------------------------------------------------------------------
          // Phenomenon 7: Scene-Coupled Upward Buoyancy & Geodesic Wavefront (`UpwardPetrify` & `UpwardPyrolysis`)
          // Each 2.5D object ignites / petrifies when the scene wavefront reaches its ground base `(x, baseY)`,
          // and then climbs UPWARD from the base (`distFromBase / cSpanY`) via thermal buoyancy and INWARD
          // from the outer silhouette edges (`silhouetteDistance`) — never putting top-down snow caps on unreached trees!
          // -------------------------------------------------------------------
          const cSpanY = cid >= 0 ? Math.max(1, compMaxY[cid] - compMinY[cid] + 1) : height;
          const baseY = cid >= 0 ? compMaxY[cid] : y;
          const distFromBase = Math.max(0, baseY - y);

          // Evaluate the 2D scene wavefront at the object's ground contact point `(x, baseY)`
          // using the exact same formula as `bake-ground.ts` so Ground, Water, Prop & Canopy stay 100% synchronized!
          const dirX = -wx;
          const dirY = wy;
          const normX = (x / Math.max(1, width - 1)) - 0.5;
          const normBaseY = (baseY / Math.max(1, height - 1)) - 0.5;
          const baseAlongSweep = normX * dirX + normBaseY * dirY + 0.5;
          const crossSweep = -normX * dirY + normBaseY * dirX;
          const waveWarp = 0.032 * Math.sin(crossSweep * 7.5) + 0.018 * jitter[i];

          // Upward buoyancy / geodesic climb: starts at the ground contact base (`distFromBase = 0`)
          // and climbs up the height of the sprite (`distFromBase -> cSpanY`), adding up to +0.16 arrival delay at the apex!
          const climbDelay = Math.min(0.16, (distFromBase / Math.max(16, cSpanY)) * 0.16);
          const outerEdgeBonus =
            propMode === PropPhaseMode.UpwardPyrolysis
              ? Math.max(0, 1.0 - layer.silhouetteDistance[i] / 5.0) * 0.045
              : 0;

          const clampedTau = Math.max(
            0.04,
            Math.min(
              0.96,
              0.08 +
                0.82 * baseAlongSweep +
                climbDelay -
                outerEdgeBonus +
                waveWarp,
            ),
          );
          continuousRank[i] = Math.max(1, Math.min(254, Math.round(clampedTau * 254)));
          stageMap[i] =
            clampedTau <= 0.26 ? 1 : clampedTau <= 0.50 ? 2 : clampedTau <= 0.74 ? 3 : 4;
          continue;
        } else if (cid >= 0 && isPeakedBuilding[cid]) {
          const rExp = roofExposure[i];

          if (rExp > 0) {
            const isStructuralCrevice =
              thinOutline[i] ||
              relLum < 0.17 ||
              (paintedLightSignal[i] < -0.042 && compLedgeRows[i] > 2.0) ||
              (rExp < 0.48 * Math.min(1.4, celBandContrast * 1.6) &&
                (isLowerCelBand || paintedLightSignal[i] < -0.015));
            if (!isStructuralCrevice) {
              eligible = true;
              const ledgeFactor = Math.min(1.0, Math.max(0, dj) / 9.0);
              const roofSlopeRun = Math.min(1.0, topRun[i] / 36.0);
              const archTaper = 1.0 - rExp;
              const shadePenalty = isLowerCelBand
                ? 0.42 * celBandContrast
                : (1.0 - microRelief) * 0.18;
              const driftJitter = (jitter[i] + 1.0) * 0.5;
              score =
                0.26 * ledgeFactor +
                0.16 * roofSlopeRun +
                0.26 * archTaper +
                shadePenalty -
                0.08 * affinity[i] +
                0.12 * driftJitter;
            }
          } else {
            const distFromBase = compMaxY[cid] - y;
            const bankHeight = 2.4 + 2.2 * ((jitter[i] + 1.0) * 0.5) + 1.5 * microRelief;
            const isWindowOrTimberLedge =
              dj < 2.4 && paintedLightSignal[i] > 0.012 && relLum > 0.24 && !thinOutline[i];
            const isFoundationSnowbank =
              distFromBase <= bankHeight && relLum > 0.16 && !thinOutline[i];
            if (isWindowOrTimberLedge || isFoundationSnowbank) {
              eligible = true;
              score =
                0.68 +
                0.18 * (1.0 - microRelief) +
                0.14 * ((jitter[i] + 1.0) * 0.5);
            }
          }
        } else if (layer.role === LayerRole.Canopy || (cid >= 0 && isTreeLikeComponent[cid])) {
          const cMinY = cid >= 0 ? compMinY[cid] : 0;
          const crownMaxY = cid >= 0 ? compCrownMaxY[cid] : height - 1;
          const crownSpanY = Math.max(12, crownMaxY - cMinY + 1);
          const crownRelY = Math.max(0, (y - cMinY) / crownSpanY);

          if (
            y > crownMaxY + 2 ||
            (topRun[i] >= 12 && botRun[i] <= 18 && botRun[i] > 2 && pixA[i] > -0.015)
          ) {
            continue;
          }
          isCanopyPixel[i] = 1;

          const depthScale = 0.78 + 0.85 * roofSlopeDepth;
          const lobeWave =
            0.75 * jitter[i] +
            0.70 * Math.sin(x * 0.36 + y * 0.14 + salt) +
            0.40 * Math.cos(x * 0.20 - y * 0.22);

          const colHeight = topRun[i] + botRun[i];
          const crownScaleD = Math.max(
            maxCapDepth[i] * 1.18,
            Math.min(10.2, 2.2 + 0.16 * Math.min(crownSpanY, colHeight * 1.18)),
          );
          const dropFromApex = dropFromApexMap[i];
          const effLedge = smoothLedge[i];
          const domeMaxD =
            Math.max(0, crownScaleD * 1.24 - 0.68 * dropFromApex) * depthScale +
            0.90 * lobeWave;

          const hasLateralMargin =
            x >= 3 &&
            x < width - 3 &&
            foreground[i - 3] === 1 &&
            foreground[i + 3] === 1;
          const maxBoughD = (3.8 + 0.65 * lobeWave) * depthScale;
          const isCoherentBoughCushion =
            crownRelY >= 0.20 &&
            crownRelY <= 0.64 &&
            botRun[i] >= 8 &&
            hasLateralMargin &&
            boughRunMap[i] <= maxBoughD;

          const inUpperDome =
            effLedge < domeMaxD && (crownSpanY > 85 || crownRelY <= 0.45);

          if ((inUpperDome || isCoherentBoughCushion) && !thinOutline[i] && relLum >= 0.18) {
            const depthRatio = inUpperDome
              ? Math.max(0, effLedge / Math.max(1.5, domeMaxD))
              : 0.46 + 0.22 * (boughRunMap[i] / Math.max(1.5, maxBoughD));
            const shadePenalty =
              !inUpperDome && isLowerCelBand ? 0.20 * celBandContrast : 0;
            canopyEligible[i] = 1;
            canopyScore[i] =
              0.52 * depthRatio +
              shadePenalty -
              0.12 * affinity[i] +
              0.12 * ((jitter[i] + 1.0) * 0.5);
          }
          continue;
        } else {
          const depthScale = 0.55 + 0.9 * roofSlopeDepth;
          const effectiveMaxD = maxD * 1.15 * depthScale;
          if (
            dj < effectiveMaxD &&
            (upAlign > 0.05 || compLedgeRows[i] <= 2) &&
            paintedLightSignal[i] >= -0.045
          ) {
            eligible = true;
            score =
              0.54 * (dj / Math.max(0.5, effectiveMaxD)) +
              0.22 * (1.0 - microRelief) -
              0.16 * affinity[i] +
              0.08 * ((jitter[i] + 1.0) / 2.0);
          }
        }

        if (eligible) {
          eligibleMask[i] = 1;
          scoreMap[i] = score;
        }
      }
    }

    // 2D Morphological Canopy Post-Filter:
    // (a) 2-pass Pinhole Closing: fill 1px dither holes inside snow caps (>= 5 eligible 8-neighbors)
    // (b) 1-pass Spur Pruning: trim 1px dangling needles (<= 2 eligible 8-neighbors)
    // (c) 4-Connected Component Despeckle Opening: remove any isolated snow patch with area < 10px or width < 4px
    for (let pass = 0; pass < 2; pass++) {
      for (let y = 1; y < height - 1; y++) {
        const row = y * width;
        for (let x = 1; x < width - 1; x++) {
          const i = row + x;
          if (!isCanopyPixel[i] || canopyEligible[i] || thinOutline[i]) continue;
          let nbs = 0;
          let sSum = 0;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const ni = (y + dy) * width + (x + dx);
              if (canopyEligible[ni]) {
                nbs++;
                sSum += canopyScore[ni];
              }
            }
          }
          if (nbs >= 5) {
            canopyEligible[i] = 1;
            canopyScore[i] = sSum / nbs;
          }
        }
      }
    }

    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (!canopyEligible[i]) continue;
        let nbs = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            if (canopyEligible[(y + dy) * width + (x + dx)]) nbs++;
          }
        }
        if (nbs <= 2) {
          canopyEligible[i] = 0;
        }
      }
    }

    const visitedCanopy = new Uint8Array(count);
    const bfsQueue = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      if (!canopyEligible[i] || visitedCanopy[i]) continue;
      let head = 0;
      let tail = 0;
      let minCX = width;
      let maxCX = 0;
      bfsQueue[tail++] = i;
      visitedCanopy[i] = 1;
      while (head < tail) {
        const curr = bfsQueue[head++];
        const cx = curr % width;
        const cy = (curr / width) | 0;
        if (cx < minCX) minCX = cx;
        if (cx > maxCX) maxCX = cx;
        if (cx > 0 && canopyEligible[curr - 1] && !visitedCanopy[curr - 1]) {
          visitedCanopy[curr - 1] = 1;
          bfsQueue[tail++] = curr - 1;
        }
        if (cx < width - 1 && canopyEligible[curr + 1] && !visitedCanopy[curr + 1]) {
          visitedCanopy[curr + 1] = 1;
          bfsQueue[tail++] = curr + 1;
        }
        if (cy > 0 && canopyEligible[curr - width] && !visitedCanopy[curr - width]) {
          visitedCanopy[curr - width] = 1;
          bfsQueue[tail++] = curr - width;
        }
        if (cy < height - 1 && canopyEligible[curr + width] && !visitedCanopy[curr + width]) {
          visitedCanopy[curr + width] = 1;
          bfsQueue[tail++] = curr + width;
        }
      }
      const patchWidth = maxCX - minCX + 1;
      if (tail >= 10 && patchWidth >= 4) {
        for (let k = 0; k < tail; k++) {
          const idx = bfsQueue[k];
          eligibleMask[idx] = 1;
          scoreMap[idx] = canopyScore[idx];
        }
      }
    }
  }

  // O(N) Zero-Allocation Quantile Stage Assignment (skipped for synchronized spatial wavefront presets)
  if (!isWavefrontPreset) {
    assignQuantileStages(count, eligibleMask, scoreMap, stageMap, continuousRank, 0.24, 0.62, 185);
  }

  if (useLayered25D && useMorphology) {
    applySandpileAndValleyBridging(
      layer,
      stageMap,
      continuousRank,
      preset.enableSandpileSlide,
    );
  }

  const lightDeg = layer.estimatedLightAngle ?? windAngleDeg;
  const lRad = lightDeg * RAD_PER_DEGREE;
  const lx = Math.cos(lRad);
  const ly = Math.sin(lRad);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      if (useLayered25D) {
        const nDotL = normalX[i] * lx + normalY[i] * ly + normalZ[i] * 0.65;
        const cid = compMap[i];
        const isLowerCelBand = compCelRank[i] < 0.38 * Math.min(1.35, celBandContrast * 1.6);
        const isUpperCelBand = compCelRank[i] >= 0.82;
        const isCanopyOrTree =
          layer.role === LayerRole.Canopy || (cid >= 0 && isTreeLikeComponent[cid] === 1);

        if (propMode === PropPhaseMode.FoliarSenescence) {
          // Botanical 5-tone shading: directly maps the artist's 3D leaf cel-shading bands (compCelRank)
          // into the 5-tone Sakura blossom ramp or Crimson->Orange->Gold Autumn Maple ramp!
          const rnk = compCelRank[i];
          if (isCanopyOrTree && pixA[i] < -0.014 && pixB[i] > 0.012) {
            toneMap[i] =
              rnk < 0.26 ? 0 : rnk < 0.44 ? 1 : rnk < 0.64 ? 2 : rnk < 0.82 ? 3 : 4;
          } else {
            const cellY = (y / 2) | 0;
            const cellX = ((x + (cellY & 1) * 2) / 3) | 0;
            const sh = hashU(cellX, cellY, 443 + salt);
            toneMap[i] = sh < 0.30 ? 2 : sh < 0.68 ? 3 : 4;
          }
        } else if (propMode === PropPhaseMode.FresnelWetSheen) {
          const distFromBase = cid >= 0 ? compMaxY[cid] - y : 99;
          if (!isCanopyOrTree && distFromBase <= 2 && compLedgeRows[i] > 1.5) {
            toneMap[i] = 0; // Capillary rising damp dark base
          } else {
            toneMap[i] = compCelRank[i] >= 0.84 && compLedgeRows[i] <= 0.8 ? 4 : 3; // Cool wet Fresnel specular glint
          }
        } else if (propMode === PropPhaseMode.EpiphyticMoss) {
          toneMap[i] =
            isLowerCelBand || layer.cavity[i] > 0.28
              ? 1
              : compCelRank[i] >= 0.72 && nDotL >= 0
                ? 4
                : compCelRank[i] >= 0.50
                  ? 3
                  : 2;
        } else if (propMode === PropPhaseMode.AeolianDrift) {
          const belowUncovered =
            y + 1 < height && (!foreground[i + width] || stageMap[i + width] === 0);
          if (belowUncovered || isLowerCelBand) {
            toneMap[i] = 2;
          } else if (compLedgeRows[i] <= 1.8 || (nDotL >= 0.08 && compCelRank[i] >= 0.65)) {
            toneMap[i] = 4;
          } else {
            toneMap[i] = 3;
          }
        } else if (
          propMode === PropPhaseMode.TopBlanket &&
          groundMode === GroundPhaseMode.TephraCaldera
        ) {
          // 3D pumice-ash shading on roofs, trees, and props (preserving roof crevices & bough depth like WinterSnow,
          // using Tone 1..3 for volcanic pumice ash and Tone 0 for deep shadow creases!)
          const belowUncovered =
            y + 1 < height && (!foreground[i + width] || stageMap[i + width] === 0);
          if (belowUncovered || isLowerCelBand) {
            toneMap[i] = 1;
          } else if (compLedgeRows[i] <= 2.2 || (nDotL >= 0.08 && compCelRank[i] >= 0.62)) {
            toneMap[i] = 3; // Light pumice tephra crest
          } else {
            toneMap[i] = 2; // Mid volcanic ash slope
          }
        } else if (propMode === PropPhaseMode.UpwardPetrify) {
          // 5-tone normal-lit chiselled stone statue relief preserving intrinsic cel-shading & crevices + `MK_Fracture` veins
          const rnk = compCelRank[i];
          const rowCell = (y / 6) | 0;
          const brickShift = (rowCell & 1) * 4;
          const colCell = ((x + brickShift) / 8) | 0;
          const isFractureVein =
            enableFractureVeins &&
            !thinOutline[i] &&
            rnk < 0.56 &&
            (((x + brickShift) % 8 === 0 && hashU(colCell, rowCell, 839 + salt) < 0.25) ||
              (y % 6 === 0 && hashU(colCell, rowCell, 853 + salt) < 0.20));
          if (isFractureVein || layer.cavity[i] > 0.30 || rnk < 0.22) {
            toneMap[i] = 0;
          } else if (rnk < 0.40) {
            toneMap[i] = 1;
          } else if (rnk < 0.62) {
            toneMap[i] = 2;
          } else if (rnk < 0.82) {
            toneMap[i] = 3;
          } else {
            toneMap[i] = 4;
          }
        } else if (propMode === PropPhaseMode.UpwardPyrolysis) {
          // 3D carbonized charcoal ruin relief (Tone 0..2) with glowing crimson ember fissures in deep crevices & `MK_Fracture` seams (Tone 3)
          const rnk = compCelRank[i];
          const rowCell = (y / 5) | 0;
          const brickShift = (rowCell & 1) * 3;
          const colCell = ((x + brickShift) / 6) | 0;
          const isFractureEmber =
            enableFractureVeins &&
            !thinOutline[i] &&
            rnk < 0.52 &&
            ((x + brickShift) % 6 === 0 || y % 5 === 0) &&
            hashU(colCell, rowCell, 863 + salt) < 0.22;
          const isEmberCrevice =
            !thinOutline[i] &&
            (isFractureEmber ||
              layer.cavity[i] > 0.28 ||
              (rnk < 0.28 && hashU(x >> 1, y >> 1, 751 + salt) < 0.22));
          toneMap[i] = isEmberCrevice ? 3 : rnk < 0.36 ? 0 : rnk < 0.70 ? 1 : 2;
        } else if (cid >= 0 && isPeakedBuilding[cid]) {
          const relL = (luminance[i] - minLuminance) / luminanceRange;
          const belowUncovered =
            y + 1 < height && (!foreground[i + width] || stageMap[i + width] === 0);

          if (belowUncovered || roofExposure[i] < 0.38 || isLowerCelBand) {
            toneMap[i] = 2;
          } else if (
            (compLedgeRows[i] <= 1.4 && paintedLightSignal[i] >= -0.005) ||
            relL >= 0.72 ||
            isUpperCelBand ||
            (paintedLightSignal[i] >= 0.032 && nDotL >= 0.08)
          ) {
            toneMap[i] = 4;
          } else if (paintedLightSignal[i] >= -0.020 && nDotL >= -0.15) {
            toneMap[i] = 3;
          } else {
            toneMap[i] = 2;
          }
        } else if (layer.role === LayerRole.Canopy || (cid >= 0 && isTreeLikeComponent[cid])) {
          const belowUncovered =
            y + 1 < height && (!foreground[i + width] || stageMap[i + width] === 0);
          if (belowUncovered || isLowerCelBand) {
            toneMap[i] = 2;
          } else if (compLedgeRows[i] <= 2.6 || (nDotL >= 0.06 && compCelRank[i] >= 0.55)) {
            toneMap[i] = 4;
          } else {
            toneMap[i] = 3;
          }
        } else if (compLedgeRows[i] <= 1.5 && nDotL >= -0.05) {
          toneMap[i] = 4;
        } else if (compLedgeRows[i] <= 3.2 && nDotL >= -0.15) {
          toneMap[i] = 3;
        } else if (nDotL >= -0.25) {
          toneMap[i] = 2;
        } else {
          toneMap[i] = 1;
        }
      } else {
        const relL = Math.max(0, Math.min(0.999, (luminance[i] - minLuminance) / luminanceRange));
        toneMap[i] = Math.min(4, Math.max(2, Math.floor(relL * 3.5) + 2));
      }
    }
  }
}
