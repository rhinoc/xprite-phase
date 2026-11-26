import { hashGrid, positiveMod } from "./hash.js";

/**
 * O(N) Summed-Area Table (Integral Image) box filtering and analytical zero-mean unit-variance jitter.
 * Execution time is strictly O(W * H) and independent of kernel radius r.
 */

const UNIFORM_VARIANCE = 1 / 12;
const JITTER_3X3_WEIGHT = 0.28;
const JITTER_5X5_WEIGHT = 0.12;

/**
 * Compute the sum over a (2r + 1) x (2r + 1) square window around each pixel in O(W * H) time
 * using two 1D sliding-window passes (separable integral scan).
 * Supports both clamped boundaries and toroidal periodic tilemap boundaries.
 */
export function boxSumSeparable(
  source: Float32Array | Int32Array,
  width: number,
  height: number,
  radius: number,
  toroidal = false,
): Float32Array {
  const count = width * height;
  const horiz = new Float32Array(count);
  const out = new Float32Array(count);
  const r = Math.max(0, radius | 0);
  if (r === 0) {
    for (let i = 0; i < count; i++) out[i] = source[i];
    return out;
  }

  const sampleX = (rowOffset: number, x: number): number => {
    const xx = toroidal ? positiveMod(x, width) : Math.max(0, Math.min(width - 1, x));
    return source[rowOffset + xx];
  };

  // Pass 1: Horizontal sliding window sum
  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    let sum = 0;
    for (let dx = -r; dx <= r; dx++) {
      sum += sampleX(rowOffset, dx);
    }
    horiz[rowOffset] = sum;
    for (let x = 1; x < width; x++) {
      sum += sampleX(rowOffset, x + r) - sampleX(rowOffset, x - r - 1);
      horiz[rowOffset + x] = sum;
    }
  }

  const sampleY = (x: number, y: number): number => {
    const yy = toroidal ? positiveMod(y, height) : Math.max(0, Math.min(height - 1, y));
    return horiz[yy * width + x];
  };

  // Pass 2: Vertical sliding window sum
  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (let dy = -r; dy <= r; dy++) {
      sum += sampleY(x, dy);
    }
    out[x] = sum;
    for (let y = 1; y < height; y++) {
      sum += sampleY(x, y + r) - sampleY(x, y - r - 1);
      out[y * width + x] = sum;
    }
  }

  return out;
}

/** O(N) box mean filter over a (2r + 1) x (2r + 1) neighborhood. */
export function boxMeanSeparable(
  source: Float32Array | Int32Array,
  width: number,
  height: number,
  radius: number,
  toroidal = false,
): Float32Array {
  const sum = boxSumSeparable(source, width, height, radius, toroidal);
  const side = 2 * Math.max(0, radius | 0) + 1;
  const invArea = 1.0 / (side * side);
  for (let i = 0; i < sum.length; i++) {
    sum[i] *= invArea;
  }
  return sum;
}

/**
 * Smooth spatial noise with exact analytical mean 0 and standard deviation 1.
 * A box average of N = (2r+1)^2 independent Uniform(0,1) variables has mean 0.5 and SD = sqrt(1 / (12 * N)).
 */
export function smoothJitter(
  width: number,
  height: number,
  salt: number,
  radius: number,
  toroidal = false,
): Float32Array {
  const side = 2 * Math.max(0, radius | 0) + 1;
  const n = side * side;
  const stdDev = Math.sqrt(UNIFORM_VARIANCE / n);
  const raw = hashGrid(width, height, salt, toroidal);
  const sum = boxSumSeparable(raw, width, height, radius, toroidal);
  const invN = 1.0 / n;
  const invSd = 1.0 / stdDev;
  for (let i = 0; i < sum.length; i++) {
    sum[i] = (sum[i] * invN - 0.5) * invSd;
  }
  return sum;
}

/** Multi-scale organic pixel jitter combining 3x3 and 5x5 smooth noise bands. */
export function multiScaleJitter(
  width: number,
  height: number,
  saltBase: number,
  toroidal = false,
): Float32Array {
  const j3 = smoothJitter(width, height, saltBase, 1, toroidal);
  const j5 = smoothJitter(width, height, saltBase + 1, 2, toroidal);
  const out = new Float32Array(width * height);
  for (let i = 0; i < out.length; i++) {
    out[i] = JITTER_3X3_WEIGHT * j3[i] + JITTER_5X5_WEIGHT * j5[i];
  }
  return out;
}
