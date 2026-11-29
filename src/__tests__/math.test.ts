import { describe, expect, it } from "vitest";
import {
  boxMeanSeparable,
  boxSumSeparable,
  exactEuclideanDistanceTransform,
  hashToroidal,
  hashU,
  smoothJitter,
} from "../index.js";

describe("@xprite/phase O(N) mathematical primitives", () => {
  it("computes O(N) separable integral box sums matching naive 2D window summation", () => {
    const w = 16,
      h = 12,
      r = 2;
    const src = new Float32Array(w * h);
    for (let i = 0; i < src.length; i++) src[i] = hashU(i % w, (i / w) | 0, 7);

    const fast = boxSumSeparable(src, w, h, r, false);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let naive = 0;
        for (let dy = -r; dy <= r; dy++) {
          const yy = Math.max(0, Math.min(h - 1, y + dy));
          for (let dx = -r; dx <= r; dx++) {
            const xx = Math.max(0, Math.min(w - 1, x + dx));
            naive += src[yy * w + xx];
          }
        }
        expect(fast[y * w + x]).toBeCloseTo(naive, 4);
      }
    }

    const jitter = smoothJitter(32, 32, 19, 2, true);
    const mean = jitter.reduce((a, b) => a + b, 0) / jitter.length;
    expect(Math.abs(mean)).toBeLessThan(0.15);
    expect(hashToroidal(35, -2, 32, 32, 5)).toBe(hashToroidal(3, 30, 32, 32, 5));
  });

  it("computes O(N) Meijster exact Euclidean distance transform matching analytical distances", () => {
    const w = 20,
      h = 20;
    const seeds = [
      [4, 5],
      [15, 14],
    ];
    const edt = exactEuclideanDistanceTransform(w, h, (i) => {
      const x = i % w,
        y = (i / w) | 0;
      return seeds.some(([sx, sy]) => sx === x && sy === y);
    });

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const expected = Math.min(
          Math.hypot(x - 4, y - 5),
          Math.hypot(x - 15, y - 14),
        );
        expect(edt[y * w + x]).toBeCloseTo(expected, 4);
      }
    }
  });
});
