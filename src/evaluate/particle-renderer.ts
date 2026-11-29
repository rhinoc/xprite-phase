import { ParticleKind, type Rgba, type ScenePhaseBake } from "../base/types/index.js";
import type { EvaluatedParticle } from "../dynamics/colliding-particles.js";

function packRgb(c: Rgba): number {
  return (c[0] << 16) | (c[1] << 8) | c[2];
}

function blendParticleStraightAlpha(
  outData: Uint8ClampedArray,
  compPackedRgb: Int32Array,
  pIdx: number,
  color: Rgba,
  alpha: number,
): void {
  const pAt = pIdx * 4;
  const da = outData[pAt + 3] / 255;
  const outA = alpha + da * (1 - alpha);
  if (outA <= 0) return;
  const inv = 1 / outA;
  const r = Math.round((color[0] * alpha + outData[pAt] * da * (1 - alpha)) * inv);
  const g = Math.round((color[1] * alpha + outData[pAt + 1] * da * (1 - alpha)) * inv);
  const b = Math.round((color[2] * alpha + outData[pAt + 2] * da * (1 - alpha)) * inv);
  outData[pAt] = r;
  outData[pAt + 1] = g;
  outData[pAt + 2] = b;
  outData[pAt + 3] = Math.round(outA * 255);
  compPackedRgb[pIdx] = (r << 16) | (g << 8) | b;
}

/**
 * Rasterize a single evaluated 2.5D particle (wind-angled rain streak/splash, tumbling leaf/petal
 * doublet, or crisp pixel flake/ember/firefly) into the composited frame buffer.
 */
export function drawEvaluatedParticle(
  scene: ScenePhaseBake,
  pt: EvaluatedParticle,
  time: number,
  outData: Uint8ClampedArray,
  compPackedRgb: Int32Array,
): void {
  const { width, height, preset } = scene;

  if (preset.particleKind === ParticleKind.Rain) {
    if (pt.size === 2) {
      const effWind = scene.windStrength <= 1e-4 ? 0 : Math.min(1, scene.windStrength / 0.35);
      const rainTiltX =
        effWind <= 1e-4 ? 0 : Math.cos((scene.windAngle * Math.PI) / 180) * 0.65 * effWind;
      for (let s = 0; s < 5; s++) {
        const px = Math.round(pt.x + rainTiltX * s);
        const py = pt.y - s;
        if (px >= 0 && px < width && py >= 0 && py < height) {
          blendParticleStraightAlpha(
            outData,
            compPackedRgb,
            py * width + px,
            pt.color,
            0.52 - s * 0.08,
          );
        }
      }
    } else {
      const splashOffsets = [
        [0, 0],
        [-1, -1],
        [1, -1],
      ] as const;
      for (const [ox, oy] of splashOffsets) {
        const px = pt.x + ox;
        const py = pt.y + oy;
        if (px >= 0 && px < width && py >= 0 && py < height) {
          blendParticleStraightAlpha(
            outData,
            compPackedRgb,
            py * width + px,
            pt.color,
            oy === 0 ? 0.65 : 0.45,
          );
        }
      }
    }
    return;
  }

  if (preset.particleKind === ParticleKind.AutumnLeaf && pt.size === 2) {
    const orient = (pt.x + pt.y + Math.floor(time * 5.0)) % 3;
    const leafDx = orient === 0 ? 1 : orient === 1 ? -1 : 1;
    const leafDy = orient === 2 ? 0 : -1;
    const tipPixels: readonly [number, number, Rgba][] = [
      [pt.x, pt.y, pt.color],
      [
        pt.x + leafDx,
        pt.y + leafDy,
        [
          Math.round(pt.color[0] * 0.84),
          Math.round(pt.color[1] * 0.84),
          Math.round(pt.color[2] * 0.84),
          pt.color[3],
        ],
      ],
    ];
    for (const [px, py, lc] of tipPixels) {
      if (px >= 0 && px < width && py >= 0 && py < height) {
        const pIdx = py * width + px;
        const pAt = pIdx * 4;
        outData[pAt] = lc[0];
        outData[pAt + 1] = lc[1];
        outData[pAt + 2] = lc[2];
        outData[pAt + 3] = lc[3];
        compPackedRgb[pIdx] = packRgb(lc);
      }
    }
    return;
  }

  for (let dy = 0; dy < pt.size; dy++) {
    for (let dx = 0; dx < pt.size; dx++) {
      const px = pt.x + dx;
      const py = pt.y + dy;
      if (px >= 0 && px < width && py >= 0 && py < height) {
        const pIdx = py * width + px;
        const pAt = pIdx * 4;
        outData[pAt] = pt.color[0];
        outData[pAt + 1] = pt.color[1];
        outData[pAt + 2] = pt.color[2];
        outData[pAt + 3] = pt.color[3];
        compPackedRgb[pIdx] = packRgb(pt.color);
      }
    }
  }
}
