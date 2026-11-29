/**
 * O(N) Meijster / Felzenszwalb-Huttenlocher Exact Euclidean Distance Transform (EDT).
 */

const EDT_INF = 1e15;
const DEFAULT_SEED_DISTANCE = 99.0;

/**
 * 1D squared distance transform along a line of length `n` using lower envelope of parabolas.
 * Uses Float64 precision so large dimensions (up to 32768+) stay exact without sentinel capping.
 * Complexity: strictly O(n).
 */
function edt1D(f: Float64Array, d: Float64Array, v: Int32Array, z: Float64Array, n: number): void {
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
 * Runs in strictly linear O(W * H) time via separable 1D parabola envelope scans, with optional
 * periodic toroidal boundary wrapping for seamless tilemaps.
 */
export function exactEuclideanDistanceTransform(
  width: number,
  height: number,
  isSeed: (index: number) => boolean,
  toroidal = false,
): Float32Array {
  const count = width * height;
  const gridSq = new Float64Array(count);
  let hasAnySeed = false;

  for (let i = 0; i < count; i++) {
    if (isSeed(i)) {
      gridSq[i] = 0;
      hasAnySeed = true;
    } else {
      gridSq[i] = EDT_INF;
    }
  }
  const out = new Float32Array(count);
  if (!hasAnySeed) {
    out.fill(DEFAULT_SEED_DISTANCE);
    return out;
  }

  const maxDim = Math.max(width, height);
  const bufLen = toroidal ? maxDim * 3 : maxDim;
  const f = new Float64Array(bufLen);
  const d = new Float64Array(bufLen);
  const v = new Int32Array(bufLen);
  const z = new Float64Array(bufLen + 1);

  // Pass 1: Transform along columns (Y)
  for (let x = 0; x < width; x++) {
    if (toroidal) {
      for (let y = 0; y < height; y++) {
        const val = gridSq[y * width + x];
        f[y] = val;
        f[y + height] = val;
        f[y + height * 2] = val;
      }
      edt1D(f, d, v, z, height * 3);
      for (let y = 0; y < height; y++) {
        gridSq[y * width + x] = d[y + height];
      }
    } else {
      for (let y = 0; y < height; y++) {
        f[y] = gridSq[y * width + x];
      }
      edt1D(f, d, v, z, height);
      for (let y = 0; y < height; y++) {
        gridSq[y * width + x] = d[y];
      }
    }
  }

  // Pass 2: Transform along rows (X) and take square root
  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    if (toroidal) {
      for (let x = 0; x < width; x++) {
        const val = gridSq[rowOffset + x];
        f[x] = val;
        f[x + width] = val;
        f[x + width * 2] = val;
      }
      edt1D(f, d, v, z, width * 3);
      for (let x = 0; x < width; x++) {
        out[rowOffset + x] = Math.sqrt(d[x + width]);
      }
    } else {
      for (let x = 0; x < width; x++) {
        f[x] = gridSq[rowOffset + x];
      }
      edt1D(f, d, v, z, width);
      for (let x = 0; x < width; x++) {
        out[rowOffset + x] = Math.sqrt(d[x]);
      }
    }
  }

  return out;
}
