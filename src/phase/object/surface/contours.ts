import type { LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropTopologyIntrinsic } from "../topology/index.js";

const W_GAUSS5 = [1, 2, 3, 2, 1];

export interface SlopedContoursAndDomesResult {
  readonly contourEaveY: Int16Array;
  readonly contourRise: Float32Array;
  readonly contourSideFrac: Float32Array;
  readonly smoothTopDist: Float32Array;
  readonly dropFromApexMap: Float32Array;
}

/**
 * Geometric Primitive A (Wedge / Gable / Cone sloped upper silhouettes) &
 * Geometric Primitive B (Dome / Convex volume local apex drop).
 */
export function analyzeSlopedContoursAndDomes(
  layer: LayerGBuffer25D,
  topo: PropTopologyIntrinsic,
): SlopedContoursAndDomesResult {
  const { width, height, foreground } = layer;
  const {
    compMap,
    compMinX,
    compMaxX,
    compLedgeRows,
    topBorderFullBleed,
    croppedTopCol,
  } = topo;
  const count = width * height;

  const contourEaveY = new Int16Array(count).fill(-1);
  const contourRise = new Float32Array(count);
  const contourSideFrac = new Float32Array(count);
  const smoothTopDist = new Float32Array(count).fill(999);
  const dropFromApexMap = new Float32Array(count);

  const colSkyY = new Int16Array(count).fill(-1);
  for (let x = 0; x < width; x++) {
    let skyY = -1;
    for (let y = 0; y < height; y++) {
      const i = y * width + x;
      if (!foreground[i]) {
        skyY = -1;
      } else {
        if (skyY === -1) {
          skyY = y === 0 && (topBorderFullBleed || croppedTopCol[x]) ? -2 : y;
        }
        colSkyY[i] = skyY >= 0 ? skyY : -1;
      }
    }
  }

  const surfEaveY = new Int16Array(count).fill(-1);
  const surfRise = new Float32Array(count);
  const surfSideFrac = new Float32Array(count);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (colSkyY[i] !== y) continue;
      const cid = compMap[i];
      const compW = cid >= 0 ? Math.max(12, compMaxX[cid] - compMinX[cid] + 1) : 32;
      const maxMarch = Math.max(24, Math.min(72, Math.round(compW * 0.65)));
      let peakY = y;
      let peakX = x;
      let eaveY = y;

      const marchSide = (stepX: -1 | 1): number => {
        let curY = y;
        let dirSign = 0;
        let span = 0;
        for (let step = 1; step <= maxMarch; step++) {
          const nx = x + stepX * step;
          if (nx < 0 || nx >= width) break;
          let foundY = -1;
          let bestAbs = 99;
          for (let dy = -3; dy <= 3; dy++) {
            const ny = curY + dy;
            if (ny < 0 || ny >= height) continue;
            const ni = ny * width + nx;
            if (colSkyY[ni] === ny && compMap[ni] === cid && Math.abs(dy) < bestAbs) {
              bestAbs = Math.abs(dy);
              foundY = ny;
            }
          }
          if (foundY < 0) break;
          const d = foundY - curY;
          if (dirSign > 0 && d < 0) break;
          if (d > 0) dirSign = 1;
          else if (d < 0 && dirSign === 0) dirSign = -1;
          curY = foundY;
          span++;
          if (curY < peakY) {
            peakY = curY;
            peakX = nx;
          }
          if (curY > eaveY) eaveY = curY;
        }
        return span;
      };

      const spanL = marchSide(-1);
      const spanR = marchSide(1);

      const rise = eaveY - peakY;
      const totalSpan = spanL + spanR;
      if (rise >= 4 && totalSpan >= 6) {
        surfEaveY[i] = eaveY;
        surfRise[i] = rise;
        const halfSpan = Math.max(2, totalSpan * 0.5);
        surfSideFrac[i] = Math.min(1.0, Math.abs(x - peakX) / halfSpan);
      }
    }
  }

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      const sy = colSkyY[i];
      if (sy >= 0) {
        const surfIdx = sy * width + x;
        contourEaveY[i] = surfEaveY[surfIdx];
        contourRise[i] = surfRise[surfIdx];
        contourSideFrac[i] = surfSideFrac[surfIdx];
        const rawD = y - sy;
        let dSum = 0;
        let wSum = 0;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = row + nx;
          if (foreground[ni] && compMap[ni] === cid && colSkyY[ni] >= 0) {
            const nd = y - colSkyY[ni];
            if (Math.abs(nd - rawD) <= 5) {
              const w = W_GAUSS5[dx + 2];
              dSum += w * nd;
              wSum += w;
            }
          }
        }
        smoothTopDist[i] = wSum > 0 ? dSum / wSum : rawD;
      }

      const compW = cid >= 0 ? Math.max(12, compMaxX[cid] - compMinX[cid] + 1) : 32;
      const domeRadius = Math.max(10, Math.min(34, Math.round(compW * 0.34)));
      const minShelfSpan = Math.max(4, Math.min(8, Math.round(compW * 0.12)));
      const yStart = y - compLedgeRows[i];
      let localApexY = yStart;
      let shelfSpan = 1;
      let abuttingDeepApex = yStart;

      let prevStart = yStart;
      for (let dx = -1; dx >= -domeRadius; dx--) {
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
      for (let dx = 1; dx <= domeRadius; dx++) {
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
      if (shelfSpan < minShelfSpan && abuttingDeepApex < localApexY - 5) {
        localApexY = abuttingDeepApex;
      }
      dropFromApexMap[i] = Math.max(0, yStart - localApexY);
    }
  }

  return {
    contourEaveY,
    contourRise,
    contourSideFrac,
    smoothTopDist,
    dropFromApexMap,
  };
}
