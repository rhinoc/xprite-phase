import type { LayerGBuffer25D } from "../base/types.js";

const W_TRI = [1, 2, 3, 4, 5, 4, 3, 2, 1];
const W_GAUSS5 = [1, 2, 3, 2, 1];

/**
 * Region Adjacency Graph (RAG) built over `@xprite/lighter`'s native 4-connected pixel-art clusters
 * (`layer.labels` / `layer.clusters`). Provides O(W * H) per-cluster photometry, continuous geometric
 * normals, open-sky exposure, outline-seamed vertical adjacency, and enclosed-inset topology.
 */
export interface PropClusterRAG {
  readonly clusterCount: number;
  readonly clusterCompId: Int32Array;
  readonly clusterRawId: Int32Array;
  readonly clusterArea: Int32Array;
  readonly clusterIsOutline: Uint8Array;
  readonly clusterMinX: Uint16Array;
  readonly clusterMaxX: Uint16Array;
  readonly clusterMinY: Uint16Array;
  readonly clusterMaxY: Uint16Array;
  readonly clusterMeanL: Float32Array;
  readonly clusterMeanA: Float32Array;
  readonly clusterMeanB: Float32Array;
  readonly clusterMeanLum: Float32Array;
  readonly clusterMeanGeomNx: Float32Array;
  readonly clusterMeanGeomNy: Float32Array;
  /** Fraction of cluster's horizontal columns directly exposed to open sky (or via 1px outline). */
  readonly clusterTopSkyFrac: Float32Array;
  /** Fraction of cluster's horizontal columns bordered ABOVE by an outline seam under same-comp solid. */
  readonly clusterAboveSeamFrac: Float32Array;
  /** Fraction of cluster's horizontal columns bordered BELOW by an outline seam over same-comp solid. */
  readonly clusterBelowSeamFrac: Float32Array;
  /** Column-weighted mean luminance of same-component non-outline clusters directly above / below (`-1` if none). */
  readonly clusterAboveMeanLum: Float32Array;
  readonly clusterBelowMeanLum: Float32Array;
  /** 1 if this non-outline interior cluster is enclosed left & right by darker flatter wall clusters (e.g. window/plaque). */
  readonly clusterEnclosedInset: Uint8Array;
  /** Undirected intra-component adjacency lists for non-outline clusters (each entry encodes neighbor id & seam flag). */
  readonly neighbors: ReadonlyArray<
    ReadonlyArray<{ readonly to: number; readonly shared: number; readonly seamed: number; readonly vertical: boolean }>
  >;
}

/**
 * Low-level topological, photometric (Oklab), run-length, differential-geometry,
 * and `@xprite/lighter` cluster RAG precomputation for a `Prop`, `Canopy`, or `WaterProp` layer.
 */
export interface PropTopologyIntrinsic {
  readonly pixL: Float32Array;
  readonly pixA: Float32Array;
  readonly pixB: Float32Array;
  readonly rawComp: Int32Array;
  readonly numRaw: number;
  readonly rawArea: number[];
  readonly rawMinX: number[];
  readonly rawMaxX: number[];
  readonly rawMinY: number[];
  readonly rawMaxY: number[];
  readonly rawSumL: Float64Array;
  readonly rawStdLum: Float32Array;
  readonly rawOwnerCid: Int32Array;
  readonly compMap: Int32Array;
  readonly nextCid: number;
  readonly compMinX: number[];
  readonly compMaxX: number[];
  readonly compMinY: number[];
  readonly compMaxY: number[];
  readonly compPixels: number[][];
  readonly compHasInterior: Uint8Array;
  readonly compCelRank: Float32Array;
  readonly rowCelRank: Float32Array;
  readonly topRun: Uint16Array;
  readonly botRun: Uint16Array;
  readonly smoothSpanY: Float32Array;
  readonly compLedgeRows: Float32Array;
  readonly localRowRunW: Uint16Array;
  readonly localRowMidX: Uint16Array;
  readonly topBorderFullBleed: boolean;
  readonly croppedTopCol: Uint8Array;
  readonly smoothNx: Float32Array;
  readonly smoothNy: Float32Array;
  readonly localRelief: Float32Array;
  readonly silNormalX: Float32Array;
  readonly silNormalY: Float32Array;
  readonly flankCatchiness: Float32Array;
  readonly smoothLum: Float32Array;
  readonly compMeanLum: Float32Array;
  readonly compStdLum: Float32Array;
  readonly clusterRag: PropClusterRAG;
}

export function analyzePropTopology(layer: LayerGBuffer25D): PropTopologyIntrinsic {
  const {
    width,
    height,
    foreground,
    luminance,
    minLuminance,
    luminanceRange,
    pixL,
    pixA,
    pixB,
    thinOutline,
    paintedLightSignal,
    normalX,
    normalY,
    normalZ,
    geomNormalX,
    geomNormalY,
    curvature,
    ledgeRows,
    collisionLedge,
    labels,
    clusters,
  } = layer;
  const count = width * height;
  const celScore = new Float32Array(count);

  let topRowFg = 0;
  for (let x = 0; x < width; x++) {
    if (foreground[x]) topRowFg++;
  }
  const topBorderFullBleed = topRowFg >= width * 0.85;
  // Detect cropped top-border runs ONLY for genuine viewport-spanning background/canopy crops (>= 45% canvas width),
  // NEVER mistaking a tightly framed sprite/sphere/roof apex touching y=0 for a cropped border!
  const minCroppedRun = Math.max(16, Math.round(width * 0.45));
  const croppedTopCol = new Uint8Array(width);
  for (let x = 0; x < width; ) {
    if (!foreground[x]) {
      x++;
      continue;
    }
    const start = x;
    while (x < width && foreground[x]) x++;
    if (x - start >= minCroppedRun) {
      for (let rx = start; rx < x; rx++) croppedTopCol[rx] = 1;
    }
  }

  for (let i = 0; i < count; i++) {
    if (!foreground[i]) continue;
    const relL = Math.max(0, Math.min(1, (luminance[i] - minLuminance) / luminanceRange));
    const lit = Math.max(0, Math.min(1, 0.5 + paintedLightSignal[i] * 3.2));
    celScore[i] = 0.62 * relL + 0.38 * lit;
  }

  // ---------------------------------------------------------------------------
  // 1. Topological Interior-First Connected Components
  // ---------------------------------------------------------------------------
  const rawComp = new Int32Array(count).fill(-1);
  const rawArea: number[] = [];
  const rawMinX: number[] = [];
  const rawMaxX: number[] = [];
  const rawMinY: number[] = [];
  const rawMaxY: number[] = [];
  const queue = new Int32Array(count);

  for (let i = 0; i < count; i++) {
    if (!foreground[i] || thinOutline[i] || rawComp[i] >= 0) continue;
    const rid = rawArea.length;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = i;
    rawComp[i] = rid;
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
          if (foreground[ni] && !thinOutline[ni] && rawComp[ni] < 0) {
            rawComp[ni] = rid;
            queue[qTail++] = ni;
          }
        }
      }
    }
    rawArea.push(qTail);
    rawMinX.push(minX);
    rawMaxX.push(maxX);
    rawMinY.push(minY);
    rawMaxY.push(maxY);
  }

  const numRaw = rawArea.length;
  const parent = new Int32Array(numRaw);
  for (let k = 0; k < numRaw; k++) parent[k] = k;
  const findRoot = (a: number): number => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    let cur = a;
    while (cur !== r) {
      const nxt = parent[cur];
      parent[cur] = r;
      cur = nxt;
    }
    return r;
  };
  const unionRaw = (a: number, b: number): void => {
    const ra = findRoot(a);
    const rb = findRoot(b);
    if (ra !== rb) parent[rb] = ra;
  };

  // Merge interior regions sharing a wide horizontal structural seam (1-2px outline)
  const vertSeamCols = new Map<string, Set<number>>();
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i] || !thinOutline[i]) continue;
      let up = rawComp[i - width];
      if (up < 0 && y >= 2 && thinOutline[i - width]) up = rawComp[i - width * 2];
      let dn = rawComp[i + width];
      if (dn < 0 && y + 2 < height && thinOutline[i + width]) dn = rawComp[i + width * 2];
      if (up >= 0 && dn >= 0 && up !== dn) {
        const key = up < dn ? `${up}:${dn}` : `${dn}:${up}`;
        let set = vertSeamCols.get(key);
        if (!set) {
          set = new Set<number>();
          vertSeamCols.set(key, set);
        }
        set.add(x);
      }
    }
  }
  const bestSmallNeighbor = new Map<number, { neighbor: number; cols: number }>();
  for (const [key, cols] of vertSeamCols) {
    const sep = key.indexOf(":");
    const a = Number(key.slice(0, sep));
    const b = Number(key.slice(sep + 1));
    const wA = rawMaxX[a] - rawMinX[a] + 1;
    const wB = rawMaxX[b] - rawMinX[b] + 1;
    const maxW = Math.max(1, wA, wB);
    const minArea = Math.min(rawArea[a], rawArea[b]);
    if (cols.size >= maxW * 0.35) {
      unionRaw(a, b);
    } else if (minArea <= 120 && Math.max(rawArea[a], rawArea[b]) > 120) {
      const small = rawArea[a] <= 120 ? a : b;
      const large = small === a ? b : a;
      const prev = bestSmallNeighbor.get(small);
      if (!prev || cols.size > prev.cols) {
        bestSmallNeighbor.set(small, { neighbor: large, cols: cols.size });
      }
    }
  }
  for (const [small, best] of bestSmallNeighbor) {
    unionRaw(small, best.neighbor);
  }

  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const i = row + x;
      if (!foreground[i] || !thinOutline[i]) continue;
      const left = rawComp[i - 1];
      const right = rawComp[i + 1];
      if (left >= 0 && right >= 0 && left !== right) {
        const minA = Math.min(rawArea[left], rawArea[right]);
        const maxA = Math.max(rawArea[left], rawArea[right]);
        if (minA <= 64 && maxA >= minA * 2) {
          unionRaw(left, right);
        }
      }
    }
  }

  // Spatial bucket index over larger raw components so nested small regions find their
  // enclosing box in O(1) expected time instead of O(numRaw^2) on fragmented sprite sheets!
  if (numRaw > 0) {
    const CELL = 16;
    const gridW = Math.max(1, Math.ceil(width / CELL));
    const gridH = Math.max(1, Math.ceil(height / CELL));
    const buckets: number[][] = Array.from({ length: gridW * gridH }, () => []);
    for (let b = 0; b < numRaw; b++) {
      if (rawArea[b] <= 1) continue;
      const gx0 = Math.max(0, (rawMinX[b] - 1) >> 4);
      const gx1 = Math.min(gridW - 1, (rawMaxX[b] + 1) >> 4);
      const gy0 = Math.max(0, (rawMinY[b] - 1) >> 4);
      const gy1 = Math.min(gridH - 1, (rawMaxY[b] + 1) >> 4);
      for (let gy = gy0; gy <= gy1; gy++) {
        const gRow = gy * gridW;
        for (let gx = gx0; gx <= gx1; gx++) {
          buckets[gRow + gx].push(b);
        }
      }
    }
    for (let a = 0; a < numRaw; a++) {
      if (rawArea[a] > 280) continue;
      const gx = Math.min(gridW - 1, Math.max(0, rawMinX[a] >> 4));
      const gy = Math.min(gridH - 1, Math.max(0, rawMinY[a] >> 4));
      const cands = buckets[gy * gridW + gx];
      for (let k = 0; k < cands.length; k++) {
        const b = cands[k];
        if (a === b || rawArea[b] <= rawArea[a]) continue;
        if (
          rawMinX[a] >= rawMinX[b] - 1 &&
          rawMaxX[a] <= rawMaxX[b] + 1 &&
          rawMinY[a] >= rawMinY[b] - 1 &&
          rawMaxY[a] <= rawMaxY[b] + 1
        ) {
          unionRaw(b, a);
          break;
        }
      }
    }
  }

  const rootToCid = new Map<number, number>();
  const rawOwnerCid = new Int32Array(numRaw).fill(-1);
  const compMap = new Int32Array(count).fill(-1);
  for (let i = 0; i < count; i++) {
    const r = rawComp[i];
    if (r < 0) continue;
    const root = findRoot(r);
    let cid = rootToCid.get(root);
    if (cid === undefined) {
      cid = rootToCid.size;
      rootToCid.set(root, cid);
    }
    rawOwnerCid[r] = cid;
    compMap[i] = cid;
  }

  // Assign thinOutline pixels to neighboring components
  for (let pass = 0; pass < 2; pass++) {
    const assignBuf = new Int32Array(compMap);
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i] || compMap[i] >= 0) continue;
        let chosen = -1;
        if (y + 1 < height && compMap[i + width] >= 0) chosen = compMap[i + width];
        else if (x > 0 && compMap[i - 1] >= 0) chosen = compMap[i - 1];
        else if (x < width - 1 && compMap[i + 1] >= 0) chosen = compMap[i + 1];
        else if (y > 0 && compMap[i - width] >= 0) chosen = compMap[i - width];
        else {
          for (let dy = -1; dy <= 1 && chosen < 0; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= height) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx;
              if (nx < 0 || nx >= width) continue;
              const nbCid = compMap[ny * width + nx];
              if (nbCid >= 0) {
                chosen = nbCid;
                break;
              }
            }
          }
        }
        if (chosen >= 0) assignBuf[i] = chosen;
      }
    }
    compMap.set(assignBuf);
  }

  let nextCid = rootToCid.size;
  for (let i = 0; i < count; i++) {
    if (!foreground[i] || compMap[i] >= 0) continue;
    const cid = nextCid++;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = i;
    compMap[i] = cid;
    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cx = cur % width;
      const cy = (cur / width) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          if (foreground[ni] && compMap[ni] < 0) {
            compMap[ni] = cid;
            queue[qTail++] = ni;
          }
        }
      }
    }
  }

  const compMinX: number[] = new Array(nextCid).fill(width);
  const compMaxX: number[] = new Array(nextCid).fill(0);
  const compMinY: number[] = new Array(nextCid).fill(height);
  const compMaxY: number[] = new Array(nextCid).fill(0);
  const compPixels: number[][] = Array.from({ length: nextCid }, () => []);
  const compHasInterior = new Uint8Array(nextCid);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const cid = compMap[i];
      if (cid < 0) continue;
      if (x < compMinX[cid]) compMinX[cid] = x;
      if (x > compMaxX[cid]) compMaxX[cid] = x;
      if (y < compMinY[cid]) compMinY[cid] = y;
      if (y > compMaxY[cid]) compMaxY[cid] = y;
      compPixels[cid].push(i);
      if (!thinOutline[i]) compHasInterior[cid] = 1;
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Column Vertical Runs (`topRun`, `botRun`, `compLedgeRows`) & Local Horizontal Span
  // ---------------------------------------------------------------------------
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

  // ---------------------------------------------------------------------------
  // 3. Edge-Preserving Intra-Component Smoothed Normals & Local Relief
  // ---------------------------------------------------------------------------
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
  const silDist = layer.silhouetteDistance;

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

  // ---------------------------------------------------------------------------
  // 4. Component-Local Cel Quantiles & 3x3 Smoothed Luminance
  // ---------------------------------------------------------------------------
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

  // ---------------------------------------------------------------------------
  // 5. `@xprite/lighter` Cluster Region Adjacency Graph (RAG)
  //    Single O(W * H) pass computing per-cluster photometry, continuous geometric
  //    normals, sky exposure, outline-seamed vertical/horizontal adjacency, and
  //    enclosed bright inset topology directly from `layer.labels` / `layer.clusters`.
  // ---------------------------------------------------------------------------
  const clusterCount = clusters.length;
  const clusterCompId = new Int32Array(clusterCount).fill(-1);
  const clusterRawId = new Int32Array(clusterCount).fill(-1);
  const clusterArea = new Int32Array(clusterCount);
  const clusterIsOutline = new Uint8Array(clusterCount);
  const clusterMinX = new Uint16Array(clusterCount).fill(width);
  const clusterMaxX = new Uint16Array(clusterCount);
  const clusterMinY = new Uint16Array(clusterCount).fill(height);
  const clusterMaxY = new Uint16Array(clusterCount);
  const clusterMeanL = new Float32Array(clusterCount);
  const clusterMeanA = new Float32Array(clusterCount);
  const clusterMeanB = new Float32Array(clusterCount);
  const clusterMeanLum = new Float32Array(clusterCount);
  const clusterMeanGeomNx = new Float32Array(clusterCount);
  const clusterMeanGeomNy = new Float32Array(clusterCount);
  const clusterTopSkyFrac = new Float32Array(clusterCount);
  const clusterAboveSeamFrac = new Float32Array(clusterCount);
  const clusterBelowSeamFrac = new Float32Array(clusterCount);
  const clusterAboveMeanLum = new Float32Array(clusterCount).fill(-1);
  const clusterBelowMeanLum = new Float32Array(clusterCount).fill(-1);
  const clusterEnclosedInset = new Uint8Array(clusterCount);
  const neighbors: Array<
    Array<{ readonly to: number; readonly shared: number; readonly seamed: number; readonly vertical: boolean }>
  > = Array.from({ length: clusterCount }, () => []);

  if (clusterCount > 0) {
    const cNonOutArea = new Int32Array(clusterCount);
    const cSumL = new Float64Array(clusterCount);
    const cSumA = new Float64Array(clusterCount);
    const cSumB = new Float64Array(clusterCount);
    const cSumLum = new Float64Array(clusterCount);
    const cSumGnx = new Float64Array(clusterCount);
    const cSumGny = new Float64Array(clusterCount);

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        const c = labels[i];
        if (c < 0 || c >= clusterCount) continue;
        clusterArea[c]++;
        if (x < clusterMinX[c]) clusterMinX[c] = x;
        if (x > clusterMaxX[c]) clusterMaxX[c] = x;
        if (y < clusterMinY[c]) clusterMinY[c] = y;
        if (y > clusterMaxY[c]) clusterMaxY[c] = y;
        cSumL[c] += pixL[i];
        cSumA[c] += pixA[i];
        cSumB[c] += pixB[i];
        cSumLum[c] += luminance[i];
        cSumGnx[c] += geomNormalX[i];
        cSumGny[c] += geomNormalY[i];
        if (!thinOutline[i]) {
          cNonOutArea[c]++;
          if (clusterCompId[c] < 0) clusterCompId[c] = compMap[i];
          if (clusterRawId[c] < 0) clusterRawId[c] = rawComp[i];
        } else if (clusterCompId[c] < 0) {
          clusterCompId[c] = compMap[i];
        }
      }
    }

    for (let c = 0; c < clusterCount; c++) {
      const area = Math.max(1, clusterArea[c]);
      clusterMeanL[c] = cSumL[c] / area;
      clusterMeanA[c] = cSumA[c] / area;
      clusterMeanB[c] = cSumB[c] / area;
      clusterMeanLum[c] = cSumLum[c] / area;
      clusterMeanGeomNx[c] = cSumGnx[c] / area;
      clusterMeanGeomNy[c] = cSumGny[c] / area;
      if (cNonOutArea[c] * 4 < clusterArea[c]) {
        clusterIsOutline[c] = 1;
      }
    }

    const skyCols = new Int32Array(clusterCount);
    const aboveSeamCols = new Int32Array(clusterCount);
    const belowSeamCols = new Int32Array(clusterCount);
    const aboveLumSum = new Float64Array(clusterCount);
    const aboveLSum = new Float64Array(clusterCount);
    const aboveASum = new Float64Array(clusterCount);
    const aboveBSum = new Float64Array(clusterCount);
    const aboveLumWeight = new Int32Array(clusterCount);
    const belowLumSum = new Float64Array(clusterCount);
    const belowLSum = new Float64Array(clusterCount);
    const belowASum = new Float64Array(clusterCount);
    const belowBSum = new Float64Array(clusterCount);
    const belowLumWeight = new Int32Array(clusterCount);
    const hasDarkerLeft = new Uint8Array(clusterCount);
    const hasDarkerRight = new Uint8Array(clusterCount);
    const vertEdgeMap = new Map<number, { shared: number; seamed: number }>();
    const horizEdgeMap = new Map<number, { shared: number; seamed: number }>();
    const stride = clusterCount;

    const addEdge = (
      map: Map<number, { shared: number; seamed: number }>,
      a: number,
      b: number,
      seamed: boolean,
    ): void => {
      const key = a * stride + b;
      let rec = map.get(key);
      if (!rec) {
        rec = { shared: 0, seamed: 0 };
        map.set(key, rec);
      }
      rec.shared++;
      if (seamed) rec.seamed++;
    };

    // Vertical column transitions & true open-sky / seam exposure per cluster:
    // Use each column's first foreground pixel `colFirstFgY[x]` so interior holes or under-overhang
    // gaps are NEVER mistaken for open sky, while 1-2px exterior outlines above roofs stay exposed!
    const colFirstFgY = new Int32Array(width).fill(-1);
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) {
        if (foreground[y * width + x]) {
          colFirstFgY[x] = y;
          break;
        }
      }
    }

    const lastSkyCol = new Int32Array(clusterCount).fill(-1);
    const lastAboveSeamCol = new Int32Array(clusterCount).fill(-1);
    const lastBelowSeamCol = new Int32Array(clusterCount).fill(-1);

    for (let x = 0; x < width; x++) {
      const firstFgY = colFirstFgY[x];
      const colCroppedAtTop = firstFgY === 0 && (croppedTopCol[x] === 1 || topBorderFullBleed);
      for (let y = 0; y < height; y++) {
        const i = y * width + x;
        if (!foreground[i] || thinOutline[i]) continue;
        const c = labels[i];
        if (c < 0 || c >= clusterCount || clusterIsOutline[c]) continue;
        const cid = compMap[i];

        // Check upward boundary of cluster `c` at `(x, y)`
        const sameAbove = y > 0 && foreground[i - width] && !thinOutline[i - width] && labels[i - width] === c;
        if (!sameAbove) {
          let isTrueOpenSky = false;
          if (!colCroppedAtTop && firstFgY >= 0 && y >= firstFgY && y - firstFgY <= 2) {
            isTrueOpenSky = true;
            for (let sy = firstFgY; sy < y; sy++) {
              if (!thinOutline[sy * width + x]) {
                isTrueOpenSky = false;
                break;
              }
            }
          }
          if (isTrueOpenSky) {
            if (lastSkyCol[c] !== x) {
              lastSkyCol[c] = x;
              skyCols[c]++;
            }
          } else if (y > 0 && foreground[i - width]) {
            let crossedOutline = false;
            let uy = y - 1;
            let steps = 0;
            while (uy >= 0 && steps < 2 && foreground[uy * width + x] && thinOutline[uy * width + x]) {
              crossedOutline = true;
              uy--;
              steps++;
            }
            if (uy >= 0) {
              const ui = uy * width + x;
              if (foreground[ui] && !thinOutline[ui] && compMap[ui] === cid) {
                const uc = labels[ui];
                if (uc >= 0 && uc < clusterCount && uc !== c && !clusterIsOutline[uc]) {
                  if (crossedOutline && lastAboveSeamCol[c] !== x) {
                    lastAboveSeamCol[c] = x;
                    aboveSeamCols[c]++;
                  }
                  aboveLumSum[c] += clusterMeanLum[uc];
                  aboveLSum[c] += clusterMeanL[uc];
                  aboveASum[c] += clusterMeanA[uc];
                  aboveBSum[c] += clusterMeanB[uc];
                  aboveLumWeight[c]++;
                }
              }
            }
          }
        }

        // Check downward boundary of cluster `c` at `(x, y)`
        const sameBelow =
          y + 1 < height && foreground[i + width] && !thinOutline[i + width] && labels[i + width] === c;
        if (!sameBelow && y + 1 < height && foreground[i + width]) {
          let crossedOutline = false;
          let dy = y + 1;
          let steps = 0;
          while (dy < height && steps < 2 && foreground[dy * width + x] && thinOutline[dy * width + x]) {
            crossedOutline = true;
            dy++;
            steps++;
          }
          if (dy < height) {
            const di = dy * width + x;
            if (foreground[di] && !thinOutline[di] && compMap[di] === cid) {
              const dc = labels[di];
              if (dc >= 0 && dc < clusterCount && dc !== c && !clusterIsOutline[dc]) {
                if (crossedOutline && lastBelowSeamCol[c] !== x) {
                  lastBelowSeamCol[c] = x;
                  belowSeamCols[c]++;
                }
                belowLumSum[c] += clusterMeanLum[dc];
                belowLSum[c] += clusterMeanL[dc];
                belowASum[c] += clusterMeanA[dc];
                belowBSum[c] += clusterMeanB[dc];
                belowLumWeight[c]++;
                const lo = c < dc ? c : dc;
                const hi = c < dc ? dc : c;
                addEdge(vertEdgeMap, lo, hi, crossedOutline);
              }
            }
          }
        }

        // Check rightward boundary of cluster `c` at `(x, y)` (symmetric left/right adjacency)
        if (x + 1 < width && foreground[i + 1]) {
          const sameRight = !thinOutline[i + 1] && labels[i + 1] === c;
          if (!sameRight) {
            let crossedOutline = false;
            let rx = x + 1;
            let steps = 0;
            while (rx < width && steps < 2 && foreground[y * width + rx] && thinOutline[y * width + rx]) {
              crossedOutline = true;
              rx++;
              steps++;
            }
            if (rx < width) {
              const ri = y * width + rx;
              if (foreground[ri] && !thinOutline[ri] && compMap[ri] === cid) {
                const rc = labels[ri];
                if (rc >= 0 && rc < clusterCount && rc !== c && !clusterIsOutline[rc]) {
                  const lo = c < rc ? c : rc;
                  const hi = c < rc ? rc : c;
                  addEdge(horizEdgeMap, lo, hi, crossedOutline);
                  // Symmetric darker-flanking wall check for enclosed inset detection
                  if (
                    clusterMeanLum[rc] < clusterMeanLum[c] - 0.10 &&
                    Math.abs(clusterMeanGeomNy[rc]) < 0.22
                  ) {
                    hasDarkerRight[c] = 1;
                  }
                  if (
                    clusterMeanLum[c] < clusterMeanLum[rc] - 0.10 &&
                    Math.abs(clusterMeanGeomNy[c]) < 0.22
                  ) {
                    hasDarkerLeft[rc] = 1;
                  }
                }
              }
            }
          }
        }
      }
    }

    for (const [key, rec] of vertEdgeMap) {
      const a = Math.floor(key / stride);
      const b = key - a * stride;
      neighbors[a].push({ to: b, shared: rec.shared, seamed: rec.seamed, vertical: true });
      neighbors[b].push({ to: a, shared: rec.shared, seamed: rec.seamed, vertical: true });
    }
    for (const [key, rec] of horizEdgeMap) {
      const a = Math.floor(key / stride);
      const b = key - a * stride;
      neighbors[a].push({ to: b, shared: rec.shared, seamed: rec.seamed, vertical: false });
      neighbors[b].push({ to: a, shared: rec.shared, seamed: rec.seamed, vertical: false });
    }

    for (let c = 0; c < clusterCount; c++) {
      if (clusterArea[c] === 0 || clusterIsOutline[c]) continue;
      const spanX = Math.max(1, clusterMaxX[c] - clusterMinX[c] + 1);
      clusterTopSkyFrac[c] = Math.min(1, skyCols[c] / spanX);
      clusterAboveSeamFrac[c] = Math.min(1, aboveSeamCols[c] / spanX);
      clusterBelowSeamFrac[c] = Math.min(1, belowSeamCols[c] / spanX);
      if (aboveLumWeight[c] > 0) clusterAboveMeanLum[c] = aboveLumSum[c] / aboveLumWeight[c];
      if (belowLumWeight[c] > 0) clusterBelowMeanLum[c] = belowLumSum[c] / belowLumWeight[c];
      const cid = clusterCompId[c];
      const compW = cid >= 0 ? Math.max(1, compMaxX[cid] - compMinX[cid] + 1) : width;
      // An interior cluster is a flat wall inset (window/plaque) ONLY when surrounded on left & right
      // by darker flatter wall AND the regions above and below share the SAME surrounding wall material
      // (so protruding doorway arch caps & flared palisade collars separating two different materials
      // above vs below are NEVER suppressed!).
      let sameWallAboveAndBelow = true;
      if (aboveLumWeight[c] > 0 && belowLumWeight[c] > 0) {
        const aL = aboveLSum[c] / aboveLumWeight[c];
        const aA = aboveASum[c] / aboveLumWeight[c];
        const aB = aboveBSum[c] / aboveLumWeight[c];
        const bL = belowLSum[c] / belowLumWeight[c];
        const bA = belowASum[c] / belowLumWeight[c];
        const bB = belowBSum[c] / belowLumWeight[c];
        const abOklabDist = Math.sqrt(0.35 * (aL - bL) ** 2 + (aA - bA) ** 2 + (aB - bB) ** 2);
        if (abOklabDist >= 0.055) {
          sameWallAboveAndBelow = false;
        }
      }
      if (
        clusterTopSkyFrac[c] === 0 &&
        hasDarkerLeft[c] === 1 &&
        hasDarkerRight[c] === 1 &&
        sameWallAboveAndBelow &&
        spanX < compW * 0.58
      ) {
        clusterEnclosedInset[c] = 1;
      }
    }
  }

  const clusterRag: PropClusterRAG = {
    clusterCount,
    clusterCompId,
    clusterRawId,
    clusterArea,
    clusterIsOutline,
    clusterMinX,
    clusterMaxX,
    clusterMinY,
    clusterMaxY,
    clusterMeanL,
    clusterMeanA,
    clusterMeanB,
    clusterMeanLum,
    clusterMeanGeomNx,
    clusterMeanGeomNy,
    clusterTopSkyFrac,
    clusterAboveSeamFrac,
    clusterBelowSeamFrac,
    clusterAboveMeanLum,
    clusterBelowMeanLum,
    clusterEnclosedInset,
    neighbors,
  };

  return {
    pixL,
    pixA,
    pixB,
    rawComp,
    numRaw,
    rawArea,
    rawMinX,
    rawMaxX,
    rawMinY,
    rawMaxY,
    rawSumL,
    rawStdLum,
    rawOwnerCid,
    compMap,
    nextCid,
    compMinX,
    compMaxX,
    compMinY,
    compMaxY,
    compPixels,
    compHasInterior,
    compCelRank,
    rowCelRank,
    topRun,
    botRun,
    smoothSpanY,
    compLedgeRows,
    localRowRunW,
    localRowMidX,
    topBorderFullBleed,
    croppedTopCol,
    smoothNx,
    smoothNy,
    localRelief,
    silNormalX,
    silNormalY,
    flankCatchiness,
    smoothLum,
    compMeanLum,
    compStdLum,
    clusterRag,
  };
}
