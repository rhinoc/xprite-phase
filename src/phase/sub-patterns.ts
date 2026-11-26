import { hashU, positiveMod } from "../base/hash.js";

const GLARE_PERIOD = 44.0;
const GLARE_SLOPE = 1.4;
const GLARE_PRIMARY_WIDTH = 1.5;
const GLARE_SECONDARY_OFFSET = 5.0;
const GLARE_SECONDARY_WIDTH = 0.85;
const PERSPECTIVE_Y_SCALE = 0.5;

/**
 * Compute periodic anisotropic directional glare bands on water/ice pixels away from the immediate bank.
 */
export function computeAnisotropicGlare(
  foreground: Uint8Array,
  shoreDistance: Float32Array,
  width: number,
  height: number,
): Uint8Array {
  const glare = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i] || shoreDistance[i] <= 2.5) continue;
      const sl = positiveMod(x - y * GLARE_SLOPE, GLARE_PERIOD);
      const sl2 = positiveMod(sl + GLARE_SECONDARY_OFFSET, GLARE_PERIOD);
      if (sl < GLARE_PRIMARY_WIDTH || sl2 < GLARE_SECONDARY_WIDTH) {
        glare[i] = 1;
      }
    }
  }
  return glare;
}

/**
 * Generate perspective-compressed branching random-walk fracture filaments (ice cracks, stone veins).
 * Returns a Uint8Array where 0 = no crack and 1..250 = normalized progression along the fracture line.
 */
export function computeBranchingFilaments(
  foreground: Uint8Array,
  shoreDistance: Float32Array,
  width: number,
  height: number,
  filamentCount = 6,
  salt = 74,
): Uint8Array {
  const count = width * height;
  const progress = new Float32Array(count).fill(0);
  const candidates: { key: number; index: number }[] = [];

  for (let i = 0; i < count; i++) {
    if (foreground[i] && shoreDistance[i] > 4.0) {
      candidates.push({ key: hashU(i % width, (i / width) | 0, salt), index: i });
    }
  }
  candidates.sort((a, b) => (b.key !== a.key ? b.key - a.key : a.index - b.index));

  const limit = Math.min(filamentCount, candidates.length);
  for (let c = 0; c < limit; c++) {
    let fx = candidates[c].index % width;
    let fy = (candidates[c].index / width) | 0;
    let angle =
      hashU(c, 0, salt + 1) - 0.5 + (hashU(c, 1, salt + 1) < 0.5 ? 0 : Math.PI);
    const steps = 12 + Math.floor(hashU(c, 2, salt + 1) * 14);
    const path: [number, number][] = [];
    let j = 3;

    for (let s = 0; s < steps; s++) {
      path.push([Math.round(fx), Math.round(fy)]);
      angle += (hashU(c, j++, salt + 1) - 0.5) * 1.15;
      fx += Math.cos(angle);
      fy += PERSPECTIVE_Y_SCALE * Math.sin(angle);

      if (hashU(c, j++, salt + 1) < 0.15) {
        let bx = fx;
        let by = fy;
        const branchAngle = angle + (hashU(c, j++, salt + 1) < 0.5 ? -1.1 : 1.1);
        const branchSteps = 3 + Math.floor(hashU(c, j++, salt + 1) * 4);
        for (let b = 0; b < branchSteps; b++) {
          bx += Math.cos(branchAngle);
          by += PERSPECTIVE_Y_SCALE * Math.sin(branchAngle);
          path.push([Math.round(bx), Math.round(by)]);
        }
      }
    }

    for (let k = 0; k < path.length; k++) {
      const px = path[k][0];
      const py = path[k][1];
      if (px >= 0 && px < width && py >= 0 && py < height) {
        const idx = py * width + px;
        if (foreground[idx]) {
          const u = (k + 1) / path.length;
          if (progress[idx] === 0 || u < progress[idx]) {
            progress[idx] = u;
          }
        }
      }
    }
  }

  const out = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    if (progress[i] > 0) {
      out[i] = Math.max(1, Math.min(250, Math.round(progress[i] * 250)));
    }
  }
  return out;
}
