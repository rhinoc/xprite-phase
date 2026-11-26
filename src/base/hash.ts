/**
 * Stateless spatial integer hashing and Efraimidis-Spirakis weighted reservoir sampling.
 * Every random value is a pure function of (x, y, salt) so CPU and GPU bakes match pixel-for-pixel.
 */

const PRIME_X = 73_856_093;
const PRIME_Y = 19_349_663;
const PRIME_SALT = 83_492_791;
const AVALANCHE_MUL = 0x45d9f3b;
const UINT32_SCALE = 4_294_967_296.0;
const HALF_BIAS = 0.5;

/** Deterministic uniform hash in (0, 1) for integer coordinates (x, y) and salt. */
export function hashU(x: number, y: number, salt: number): number {
  let n = (Math.imul(x | 0, PRIME_X) ^ Math.imul(y | 0, PRIME_Y) ^ Math.imul(salt | 0, PRIME_SALT)) >>> 0;
  n = Math.imul(n ^ (n >>> 16), AVALANCHE_MUL) >>> 0;
  n = Math.imul(n ^ (n >>> 16), AVALANCHE_MUL) >>> 0;
  n = (n ^ (n >>> 16)) >>> 0;
  return (n + HALF_BIAS) / UINT32_SCALE;
}

/** Positive modulo for periodic / toroidal tilemap wrapping. */
export function positiveMod(value: number, period: number): number {
  const m = value % period;
  return m < 0 ? m + period : m;
}

/** Deterministic spatial hash that wraps seamlessly across a periodic (periodX x periodY) tilemap. */
export function hashToroidal(
  x: number,
  y: number,
  periodX: number,
  periodY: number,
  salt: number,
): number {
  return hashU(positiveMod(x, periodX), positiveMod(y, periodY), salt);
}

/** Fill a w x h Float32Array grid with deterministic uniform hash values in (0, 1). */
export function hashGrid(
  width: number,
  height: number,
  salt: number,
  toroidal = false,
): Float32Array {
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      out[row + x] = toroidal
        ? hashToroidal(x, y, width, height, salt)
        : hashU(x, y, salt);
    }
  }
  return out;
}

/**
 * Sample up to `count` pixel coordinates without replacement, weighted by `weights[i]`.
 * Uses the Efraimidis-Spirakis exponential key log(u) / weight[i].
 */
export function pickWeightedSeeds(
  weights: Float32Array,
  width: number,
  count: number,
  salt: number,
): [number, number][] {
  if (count <= 0) return [];
  const keys: { key: number; index: number }[] = [];
  for (let i = 0; i < weights.length; i++) {
    const w = weights[i];
    if (w > 0) {
      const x = i % width;
      const y = (i / width) | 0;
      const u = hashU(x, y, salt);
      keys.push({ key: Math.log(u) / w, index: i });
    }
  }
  keys.sort((a, b) => (b.key !== a.key ? b.key - a.key : a.index - b.index));
  const limit = Math.min(count, keys.length);
  const out: [number, number][] = new Array(limit);
  for (let k = 0; k < limit; k++) {
    const idx = keys[k].index;
    out[k] = [idx % width, (idx / width) | 0];
  }
  return out;
}
