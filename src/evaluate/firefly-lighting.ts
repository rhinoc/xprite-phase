import { UINT8_MAX } from "@xprite/lighter";
import type { EvaluatedParticle } from "../dynamics/colliding-particles.js";
import type { createOklabPaletteLut } from "../palette/oklab.js";

/** Apply quantized 2.5D point lighting from firefly particles. */
export function applyFireflyLightingPass(
  width: number,
  height: number,
  fireflyLights: readonly EvaluatedParticle[],
  lut: ReturnType<typeof createOklabPaletteLut>,
  compPackedRgb: Int32Array,
  compNx: Float32Array,
  compNy: Float32Array,
  compNz: Float32Array,
  outData: Uint8ClampedArray,
): void {
  if (fireflyLights.length === 0) return;

  const count = width * height;
  const lightSignalAt = new Float32Array(count);
  const radius = 4;
  const radiusSq = radius * radius;
  const attenuation = (radius * 0.5) ** 2;
  const lightHeight = 4;
  const lightHeightSq = lightHeight * lightHeight;

  for (const firefly of fireflyLights) {
    const x0 = Math.max(0, firefly.x - radius);
    const x1 = Math.min(width - 1, firefly.x + radius);
    const y0 = Math.max(0, firefly.y - radius);
    const y1 = Math.min(height - 1, firefly.y + radius);
    for (let y = y0; y <= y1; y++) {
      const row = y * width;
      const ly = y - firefly.y;
      for (let x = x0; x <= x1; x++) {
        const lx = firefly.x - x;
        const distSq = lx * lx + ly * ly;
        if (distSq >= radiusSq) continue;
        const i = row + x;
        if (compPackedRgb[i] < 0) continue;
        const len = Math.sqrt(distSq + lightHeightSq);
        const ndotl = Math.max(
          0,
          (compNx[i] * lx + compNy[i] * ly + compNz[i] * lightHeight) / len,
        );
        const sig = (ndotl / (1.0 + distSq / attenuation)) * 0.36;
        if (sig > lightSignalAt[i]) lightSignalAt[i] = sig;
      }
    }
  }

  for (let i = 0; i < count; i++) {
    const sig = lightSignalAt[i];
    if (sig <= 0.14) continue;
    const band: 1 | 2 | 3 = sig > 0.58 ? 3 : sig > 0.32 ? 2 : 1;
    const lit = lut.gradeLit(compPackedRgb[i], band);
    const at = i * 4;
    outData[at] = (lit >>> 16) & UINT8_MAX;
    outData[at + 1] = (lit >>> 8) & UINT8_MAX;
    outData[at + 2] = lit & UINT8_MAX;
  }
}
