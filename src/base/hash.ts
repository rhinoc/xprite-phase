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

/** C^2-continuous quintic-interpolated 2D value noise in [0, 1] with zero grid-seam discontinuities. */
export function smoothValueNoise2D(x: number, y: number, salt: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * xf * (xf * (xf * 6 - 15) + 10);
  const v = yf * yf * yf * (yf * (yf * 6 - 15) + 10);
  const n00 = hashU(xi, yi, salt);
  const n10 = hashU(xi + 1, yi, salt);
  const n01 = hashU(xi, yi + 1, salt);
  const n11 = hashU(xi + 1, yi + 1, salt);
  const nx0 = n00 + (n10 - n00) * u;
  const nx1 = n01 + (n11 - n01) * u;
  return nx0 + (nx1 - nx0) * v;
}

/**
 * Isotropic 2-octave rotated C^2 value-noise field (zero axis-aligned horizontal/vertical plaid artifacts!),
 * normalized to approximate mean 0 and standard deviation 1.
 */
export function isotropicDriftGrid(
  width: number,
  height: number,
  wavelength: number,
  salt: number,
  toroidal = false,
): Float32Array {
  const out = new Float32Array(width * height);
  const invW = 1.0 / Math.max(2, wavelength);
  const invW2 = invW * 2.05;
  // 37-degree rotation matrix for octave 2 breaks all axis-aligned H/V plaid symmetry
  const cR = 0.7986355;
  const sR = 0.601815;
  const periodX = Math.max(2, Math.round(width * invW));
  const periodY = Math.max(2, Math.round(height * invW));
  const samplePeriodic = (u: number, v: number, px: number, py: number, s: number): number => {
    const xi = Math.floor(u);
    const yi = Math.floor(v);
    const xf = u - xi;
    const yf = v - yi;
    const fu = xf * xf * xf * (xf * (xf * 6 - 15) + 10);
    const fv = yf * yf * yf * (yf * (yf * 6 - 15) + 10);
    const x0 = positiveMod(xi, px);
    const x1 = positiveMod(xi + 1, px);
    const y0 = positiveMod(yi, py);
    const y1 = positiveMod(yi + 1, py);
    const n00 = hashU(x0, y0, s);
    const n10 = hashU(x1, y0, s);
    const n01 = hashU(x0, y1, s);
    const n11 = hashU(x1, y1, s);
    return n00 + (n10 - n00) * fu + (n01 + (n11 - n01) * fu - (n00 + (n10 - n00) * fu)) * fv;
  };

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let val: number;
      if (toroidal) {
        const o1 = samplePeriodic((x / width) * periodX, (y / height) * periodY, periodX, periodY, salt);
        const o2 = samplePeriodic(
          (x / width) * periodX * 2,
          (y / height) * periodY * 2,
          periodX * 2,
          periodY * 2,
          salt + 17,
        );
        val = 0.68 * o1 + 0.32 * o2;
      } else {
        const o1 = smoothValueNoise2D(x * invW, y * invW, salt);
        const rx = (x * cR - y * sR) * invW2;
        const ry = (x * sR + y * cR) * invW2;
        const o2 = smoothValueNoise2D(rx, ry, salt + 17);
        val = 0.68 * o1 + 0.32 * o2;
      }
      // Map [0, 1] (SD ~ 0.17) to zero-mean unit-variance-like [-2.2, +2.2]
      out[row + x] = (val - 0.5) * 5.2;
    }
  }
  return out;
}
