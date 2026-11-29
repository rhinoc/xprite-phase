import type { LayerGBuffer25D } from "../../../base/types/index.js";

export interface PropComponentsResult {
  readonly rawComp: Int32Array;
  readonly numRaw: number;
  readonly rawArea: number[];
  readonly rawMinX: number[];
  readonly rawMaxX: number[];
  readonly rawMinY: number[];
  readonly rawMaxY: number[];
  readonly rawOwnerCid: Int32Array;
  readonly compMap: Int32Array;
  readonly nextCid: number;
  readonly compMinX: number[];
  readonly compMaxX: number[];
  readonly compMinY: number[];
  readonly compMaxY: number[];
  readonly compPixels: number[][];
  readonly compHasInterior: Uint8Array;
}

/**
 * Pass 1: Topological interior-first connected components with wide horizontal seam merging,
 * spatial-bucket nested region unioning, and thin-outline attachment.
 */
export function computeInteriorComponents(layer: LayerGBuffer25D): PropComponentsResult {
  const { width, height, foreground, thinOutline } = layer;
  const count = width * height;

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

  // Assign all connected thinOutline pixels (including multi-pixel dark appendages like boots,
  // legs, handles, or shadows) to their nearest interior component via multi-source BFS so
  // thick dark limbs never detach into isolated floating components.
  {
    let qHead = 0;
    let qTail = 0;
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
        if (chosen >= 0) {
          assignBuf[i] = chosen;
          queue[qTail++] = i;
        }
      }
    }
    compMap.set(assignBuf);
    while (qHead < qTail) {
      const cur = queue[qHead++];
      const curCid = compMap[cur];
      const cx = cur % width;
      const cy = (cur / width) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          if (foreground[ni] && compMap[ni] < 0) {
            compMap[ni] = curCid;
            queue[qTail++] = ni;
          }
        }
      }
    }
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

  return {
    rawComp,
    numRaw,
    rawArea,
    rawMinX,
    rawMaxX,
    rawMinY,
    rawMaxY,
    rawOwnerCid,
    compMap,
    nextCid,
    compMinX,
    compMaxX,
    compMinY,
    compMaxY,
    compPixels,
    compHasInterior,
  };
}
