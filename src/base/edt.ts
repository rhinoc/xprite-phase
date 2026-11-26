import { hashU, positiveMod } from "./hash.js";

/**
 * O(N) Meijster / Felzenszwalb-Huttenlocher Exact Euclidean Distance Transform (EDT)
 * and bounded anisotropic seed cluster distance field.
 */

const EDT_INF = 1e9;
const DEFAULT_SEED_DISTANCE = 99.0;

/**
 * 1D squared distance transform along a line of length `n` using lower envelope of parabolas.
 * Complexity: strictly O(n).
 */
function edt1D(f: Float32Array, d: Float32Array, v: Int32Array, z: Float32Array, n: number): void {
  let k = 0;
  v[0] = 0;
  z[0] = -EDT_INF;
  z[1] = EDT_INF;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = EDT_INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    d[q] = dx * dx + f[v[k]];
  }
}

/**
 * Compute exact Euclidean distance from every pixel to the nearest pixel where `isSeed(index)` is true.
 * Runs in strictly linear O(W * H) time via separable 1D parabola envelope scans.
 */
export function exactEuclideanDistanceTransform(
  width: number,
  height: number,
  isSeed: (index: number) => boolean,
): Float32Array {
  const count = width * height;
  const grid = new Float32Array(count);
  let hasAnySeed = false;

  for (let i = 0; i < count; i++) {
    if (isSeed(i)) {
      grid[i] = 0;
      hasAnySeed = true;
    } else {
      grid[i] = EDT_INF;
    }
  }
  if (!hasAnySeed) {
    grid.fill(DEFAULT_SEED_DISTANCE);
    return grid;
  }

  const maxDim = Math.max(width, height);
  const f = new Float32Array(maxDim);
  const d = new Float32Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float32Array(maxDim + 1);

  // Pass 1: Transform along columns (Y)
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      f[y] = grid[y * width + x];
    }
    edt1D(f, d, v, z, height);
    for (let y = 0; y < height; y++) {
      grid[y * width + x] = d[y];
    }
  }

  // Pass 2: Transform along rows (X) and take square root
  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      f[x] = grid[rowOffset + x];
    }
    edt1D(f, d, v, z, width);
    for (let x = 0; x < width; x++) {
      grid[rowOffset + x] = Math.sqrt(d[x]);
    }
  }

  return grid;
}

/**
 * Compute normalized anisotropic distance to the nearest seed in units of each seed's own radius.
 * Every seed gets its own deterministic radius in [rMin, rMax] and 3/4-perspective stretch (sx, sy).
 * Supports toroidal periodic boundary wrapping for seamless tilemaps.
 */
export function anisotropicSeedDistanceField(
  seeds: readonly [number, number][],
  width: number,
  height: number,
  rMin: number,
  rMax: number,
  salt: number,
  reach: number,
  toroidal = false,
): Float32Array {
  const out = new Float32Array(width * height).fill(DEFAULT_SEED_DISTANCE);
  for (let i = 0; i < seeds.length; i++) {
    const sx0 = seeds[i][0];
    const sy0 = seeds[i][1];
    const r = rMin + (rMax - rMin) * hashU(i, 0, salt);
    const sx = 0.55 + 0.45 * hashU(i, 1, salt);
    const sy = 0.85 + 0.40 * hashU(i, 2, salt);
    const extent = Math.ceil((reach * r) / Math.min(sx, sy)) + 1;

    const yStart = toroidal ? sy0 - extent : Math.max(0, sy0 - extent);
    const yEnd = toroidal ? sy0 + extent : Math.min(height - 1, sy0 + extent);
    const xStart = toroidal ? sx0 - extent : Math.max(0, sx0 - extent);
    const xEnd = toroidal ? sx0 + extent : Math.min(width - 1, sx0 + extent);

    for (let y = yStart; y <= yEnd; y++) {
      const yy = toroidal ? positiveMod(y, height) : y;
      const dy = (y - sy0) * sy;
      const rowOffset = yy * width;
      for (let x = xStart; x <= xEnd; x++) {
        const xx = toroidal ? positiveMod(x, width) : x;
        const dx = (x - sx0) * sx;
        const dist = Math.sqrt(dx * dx + dy * dy) / r;
        const idx = rowOffset + xx;
        if (dist < out[idx]) {
          out[idx] = dist;
        }
      }
    }
  }
  return out;
}
