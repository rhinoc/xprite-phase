import type { LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropComponentsResult } from "./components.js";

const W_TRI = [1, 2, 3, 4, 5, 4, 3, 2, 1];
const W_GAUSS5 = [1, 2, 3, 2, 1];

export interface PropRunsNormalsCelResult {
  readonly rawSumL: Float64Array;
  readonly rawStdLum: Float32Array;
  readonly compCelRank: Float32Array;
  readonly rowCelRank: Float32Array;
  readonly topRun: Uint16Array;
  readonly botRun: Uint16Array;
  readonly smoothSpanY: Float32Array;
  readonly compLedgeRows: Float32Array;
  readonly localRowRunW: Uint16Array;
  readonly localRowMidX: Uint16Array;
  readonly smoothNx: Float32Array;
  readonly smoothNy: Float32Array;
  readonly localRelief: Float32Array;
  readonly silNormalX: Float32Array;
  readonly silNormalY: Float32Array;
  readonly flankCatchiness: Float32Array;
  readonly smoothLum: Float32Array;
  readonly compMeanLum: Float32Array;
  readonly compStdLum: Float32Array;
}

/**
 * Passes 2-4: Column vertical runs & local horizontal span, edge-preserving intra-component
 * smoothed normals & silhouette relief/catchiness, and component-local cel quantiles + 3x3 luminance.
 */
export function computeRunsNormalsAndCel(
  layer: LayerGBuffer25D,
  comps: PropComponentsResult,
  topBorderFullBleed: boolean,
  celScore: Float32Array,
): PropRunsNormalsCelResult {
  const {
    width,
    height,
    foreground,
    luminance,
    thinOutline,
    normalX,
    normalY,
    normalZ,
    curvature,
    ledgeRows,
    collisionLedge,
    silhouetteDistance: silDist,
  } = layer;
  const {
    rawComp,
    numRaw,
    rawArea,
    compMap,
    nextCid,
    compMinY,
    compMaxY,
    compPixels,
    compHasInterior,
  } = comps;
  const count = width * height;

  // Pass 2: Column Vertical Runs (`topRun`, `botRun`, `compLedgeRows`) & Local Horizontal Span
  const topRun = new Uint16Array(count);
  const botRun = new Uint16Array(count);
  const compLedgeRows = new Float32Array(count).fill(999);
  const rawSpanY = new Float32Array(count);

  for (let x = 0; x < width; x++) {
    let skyR = topBorderFullBleed ? 999 : 0;
    let cLedge = 999;
    let prevCid = -1;
    for (let y = 0; y < height; y++) {
      const i = y * width + x;
      if (!foreground[i]) {
        skyR = 0;
        cLedge = 999;
        prevCid = -1;
      } else {
        skyR = Math.min(999, skyR + 1);
        const cid = compMap[i];
        if (cid !== prevCid) {
          cLedge = y === 0 && topBorderFullBleed ? 999 : 0;
          prevCid = cid;
        } else {
          cLedge = ledgeRows[i] === 0 ? 0 : Math.min(999, cLedge + 1);
        }
        topRun[i] = skyR;
        compLedgeRows[i] = Math.min(ledgeRows[i], cLedge);
      }
    }
    let br = 0;
    let sbr = 0;
    prevCid = -1;
    for (let y = height - 1; y >= 0; y--) {
      const i = y * width + x;
      if (!foreground[i]) {
        br = 0;
        sbr = 0;
        prevCid = -1;
      } else {
        const cid = compMap[i];
        if (cid !== prevCid) {
          br = 1;
          sbr = 1;
          prevCid = cid;
        } else {
          br++;
          sbr++;
        }
        botRun[i] = br;
        rawSpanY[i] = Math.min(180, compLedgeRows[i] + sbr);
        if (
          thinOutline[i] &&
          y + 1 < height &&
          foreground[i + width] &&
          compMap[i + width] === cid &&
          !thinOutline[i + width] &&
          ledgeRows[i + width] === 0
        ) {
          sbr = 0;
        }
      }
    }
  }

  const localRowRunW = new Uint16Array(count);
  const localRowMidX = new Uint16Array(count);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let x = 0;
    while (x < width) {
      if (!foreground[row + x]) {
        x++;
        continue;
      }
      const cid = compMap[row + x];
      const start = x;
      while (x < width && foreground[row + x] && compMap[row + x] === cid) x++;
      const runW = x - start;
      const midX = (start + x - 1) >> 1;
      for (let rx = start; rx < x; rx++) {
        localRowRunW[row + rx] = runW;
        localRowMidX[row + rx] = midX;
      }
    }
  }

  const smoothSpanY = new Float32Array(count);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      const yStart = y - compLedgeRows[i];
      let sum = 0;
      let wSum = 0;
      for (let dx = -4; dx <= 4; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= width) continue;
        const ni = row + nx;
        if (!foreground[ni] || compMap[ni] !== cid) continue;
        if (Math.abs(y - compLedgeRows[ni] - yStart) > 8) continue;
        const w = W_TRI[dx + 4];
        sum += w * rawSpanY[ni];
        wSum += w;
      }
      smoothSpanY[i] = wSum > 0 ? sum / wSum : rawSpanY[i];
    }
  }

  // Pass 3: Edge-Preserving Intra-Component Smoothed Normals & Local Relief
  const tmpNx = new Float32Array(count);
  const tmpNy = new Float32Array(count);
  const tmpNz = new Float32Array(count);
  const smoothNx = new Float32Array(count);
  const smoothNy = new Float32Array(count);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      const skipOut = !thinOutline[i];
      let sx = 0;
      let sy = 0;
      let sz = 0;
      let ws = 0;
      for (let dx = -2; dx <= 2; dx++) {
        const nx = x + dx;
        if (nx < 0 || nx >= width) continue;
        const ni = row + nx;
        if (!foreground[ni] || compMap[ni] !== cid) continue;
        if (skipOut && thinOutline[ni]) continue;
        const w = W_GAUSS5[dx + 2];
        sx += w * normalX[ni];
        sy += w * normalY[ni];
        sz += w * normalZ[ni];
        ws += w;
      }
      if (ws > 0) {
        tmpNx[i] = sx / ws;
        tmpNy[i] = sy / ws;
        tmpNz[i] = sz / ws;
      } else {
        tmpNx[i] = normalX[i];
        tmpNy[i] = normalY[i];
        tmpNz[i] = normalZ[i];
      }
    }
  }
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      const skipOut = !thinOutline[i];
      let sx = 0;
      let sy = 0;
      let sz = 0;
      let ws = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        const ni = ny * width + x;
        if (!foreground[ni] || compMap[ni] !== cid) continue;
        if (skipOut && thinOutline[ni]) continue;
        const w = W_GAUSS5[dy + 2];
        sx += w * tmpNx[ni];
        sy += w * tmpNy[ni];
        sz += w * tmpNz[ni];
        ws += w;
      }
      if (ws > 0) {
        const vx = sx / ws;
        const vy = sy / ws;
        const vz = sz / ws;
        const len = Math.hypot(vx, vy, vz) || 1;
        smoothNx[i] = vx / len;
        smoothNy[i] = vy / len;
      } else {
        smoothNx[i] = normalX[i];
        smoothNy[i] = normalY[i];
      }
    }
  }

  const rawSumL = new Float64Array(numRaw);
  const rawSumL2 = new Float64Array(numRaw);
  for (let i = 0; i < count; i++) {
    const r = rawComp[i];
    if (r < 0) continue;
    const l = luminance[i];
    rawSumL[r] += l;
    rawSumL2[r] += l * l;
  }
  const rawStdLum = new Float32Array(numRaw);
  for (let r = 0; r < numRaw; r++) {
    const area = Math.max(1, rawArea[r]);
    const mean = rawSumL[r] / area;
    rawStdLum[r] = Math.sqrt(Math.max(0, rawSumL2[r] / area - mean * mean));
  }

  const localRelief = new Float32Array(count);
  const silNormalX = new Float32Array(count);
  const silNormalY = new Float32Array(count);
  const flankCatchiness = new Float32Array(count);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const dN = Math.hypot(normalX[i] - smoothNx[i], normalY[i] - smoothNy[i]);
      localRelief[i] = Math.min(
        1.0,
        dN * 1.6 + Math.max(0, curvature[i]) * 0.65 + (collisionLedge[i] ? 0.30 : 0),
      );
      const sdL = x > 0 && foreground[i - 1] ? silDist[i - 1] : 0;
      const sdR = x < width - 1 && foreground[i + 1] ? silDist[i + 1] : 0;
      const sdU = y > 0 && foreground[i - width] ? silDist[i - width] : 0;
      const sdD = y < height - 1 && foreground[i + width] ? silDist[i + width] : 0;
      const gx = -(sdR - sdL) * 0.5;
      const gy = (sdD - sdU) * 0.5;
      const glen = Math.hypot(gx, gy);
      if (glen > 0.06) {
        const halfBodyW = Math.max(4, Math.min(18, localRowRunW[i] * 0.44));
        const flankFade = Math.max(0, Math.min(1, 1.0 - Math.max(0, silDist[i] - 1.5) / halfBodyW));
        silNormalX[i] = (gx / glen) * flankFade;
        silNormalY[i] = (gy / glen) * flankFade;
      }
    }
  }

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i] || thinOutline[i]) continue;
      const rid = rawComp[i];
      const regionStd = rid >= 0 ? rawStdLum[rid] : 0;
      let minL = luminance[i];
      let maxL = luminance[i];
      let minRowW = localRowRunW[i];
      let maxRowW = localRowRunW[i];
      for (let dy = -2; dy <= 2; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        const nRow = ny * width;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = nRow + nx;
          if (!foreground[ni] || rawComp[ni] !== rid || thinOutline[ni]) continue;
          const l = luminance[ni];
          if (l < minL) minL = l;
          if (l > maxL) maxL = l;
          const rw = localRowRunW[ni];
          if (rw < minRowW) minRowW = rw;
          if (rw > maxRowW) maxRowW = rw;
        }
      }
      const lumSpan = maxL - minL;
      const widthStep = maxRowW - minRowW;
      const facetVolumeScore = regionStd >= 0.028 ? Math.min(0.75, (regionStd - 0.02) * 8.0) : 0;
      flankCatchiness[i] = Math.min(
        1.0,
        (lumSpan > 0.025 ? Math.min(1.0, (lumSpan - 0.02) * 8.5) : 0) +
          (widthStep >= 2 ? Math.min(0.85, (widthStep - 1) * 0.25) : 0) +
          facetVolumeScore,
      );
    }
  }

  // Pass 4: Component-Local Cel Quantiles & 3x3 Smoothed Luminance
  const compCelRank = new Float32Array(count).fill(0.5);
  const rowCelRank = new Float32Array(count).fill(0.5);
  const smoothLum = new Float32Array(count);
  const compMeanLum = new Float32Array(nextCid);
  const compStdLum = new Float32Array(nextCid).fill(0.05);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      let sum = 0;
      let cnt = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          if (foreground[ni] && compMap[ni] === cid && !thinOutline[ni]) {
            sum += luminance[ni];
            cnt++;
          }
        }
      }
      smoothLum[i] = cnt > 0 ? sum / cnt : luminance[i];
    }
  }

  for (let cid = 0; cid < nextCid; cid++) {
    const cMinY = compMinY[cid];
    const cMaxY = compMaxY[cid];
    const cSpanY = Math.max(1, cMaxY - cMinY + 1);
    const list = compPixels[cid].filter((idx) => !thinOutline[idx] || !compHasInterior[cid]);
    if (list.length >= 4) {
      let sumCel = 0;
      let minCel = Infinity;
      let maxCel = -Infinity;
      let lSum = 0;
      let lSum2 = 0;
      const rowMinCel = new Float32Array(cSpanY).fill(Infinity);
      const rowMaxCel = new Float32Array(cSpanY).fill(-Infinity);
      const rowSumCel = new Float64Array(cSpanY);
      const rowCntCel = new Int32Array(cSpanY);
      for (const idx of list) {
        const s = celScore[idx];
        sumCel += s;
        if (s < minCel) minCel = s;
        if (s > maxCel) maxCel = s;
        const sl = smoothLum[idx];
        lSum += sl;
        lSum2 += sl * sl;
        const ry = ((idx / width) | 0) - cMinY;
        if (s < rowMinCel[ry]) rowMinCel[ry] = s;
        if (s > rowMaxCel[ry]) rowMaxCel[ry] = s;
        rowSumCel[ry] += s;
        rowCntCel[ry]++;
      }
      const meanL = lSum / list.length;
      compMeanLum[cid] = meanL;
      compStdLum[cid] = Math.sqrt(Math.max(1e-4, lSum2 / list.length - meanL * meanL));

      const meanCel = sumCel / list.length;
      const spanCel = Math.max(0.04, maxCel - minCel);
      const bandMean = new Float32Array(cSpanY);
      const bandSpan = new Float32Array(cSpanY);
      for (let ry = 0; ry < cSpanY; ry++) {
        let bSum = 0;
        let bCnt = 0;
        let bMin = Infinity;
        let bMax = -Infinity;
        for (let k = Math.max(0, ry - 5); k <= Math.min(cSpanY - 1, ry + 5); k++) {
          if (rowCntCel[k] === 0) continue;
          bSum += rowSumCel[k];
          bCnt += rowCntCel[k];
          if (rowMinCel[k] < bMin) bMin = rowMinCel[k];
          if (rowMaxCel[k] > bMax) bMax = rowMaxCel[k];
        }
        bandMean[ry] = bCnt > 0 ? bSum / bCnt : meanCel;
        bandSpan[ry] = bCnt > 0 ? Math.max(0.04, bMax - bMin) : spanCel;
      }
      for (const idx of compPixels[cid]) {
        const s = celScore[idx];
        compCelRank[idx] = Math.max(0, Math.min(1, 0.5 + ((s - meanCel) / spanCel) * 1.15));
        const ry = ((idx / width) | 0) - cMinY;
        rowCelRank[idx] = Math.max(
          0,
          Math.min(1, 0.5 + ((s - bandMean[ry]) / bandSpan[ry]) * 1.15),
        );
      }
    }
  }

  return {
    rawSumL,
    rawStdLum,
    compCelRank,
    rowCelRank,
    topRun,
    botRun,
    smoothSpanY,
    compLedgeRows,
    localRowRunW,
    localRowMidX,
    smoothNx,
    smoothNy,
    localRelief,
    silNormalX,
    silNormalY,
    flankCatchiness,
    smoothLum,
    compMeanLum,
    compStdLum,
  };
}
