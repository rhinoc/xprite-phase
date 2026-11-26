import { hashU, positiveMod } from "../base/hash.js";
import {
  ParticleKind,
  type Rgba,
  type ScenePhaseBake,
} from "../base/types.js";

export interface ParticleSeed {
  readonly id: number;
  readonly x0: number;
  readonly startTime: number;
  readonly stopTime: number;
  readonly speed: number;
  readonly sway: number;
  readonly frequency: number;
  readonly phase: number;
  readonly zLayer: number;
  readonly size: 1 | 2;
  readonly defaultLandY: number;
}

export interface EvaluatedParticle {
  readonly x: number;
  readonly y: number;
  readonly zLayer: number;
  readonly size: 1 | 2;
  readonly color: Rgba;
  readonly isLightSource: boolean;
  readonly intensity: number;
}

const DEFAULT_PARTICLE_COUNT = 160;
const REST_SECONDS = 0.6;
const RAD_PER_DEGREE = Math.PI / 180;

/**
 * Create a deterministic stateless particle seed pool distributed across the scene's Z-depth layers.
 */
export function createParticlePool(
  width: number,
  height: number,
  layerCount = 6,
  count = DEFAULT_PARTICLE_COUNT,
  salt = 81,
): ParticleSeed[] {
  const pool: ParticleSeed[] = new Array(count);
  const maxZ = Math.max(1, layerCount - 1);
  for (let i = 0; i < count; i++) {
    const r = (j: number) => hashU(i, j, salt);
    const speed = 20 + r(2) * 28;
    const crossTime = (height + 4) / speed;
    const zSlot = Math.max(1, Math.min(maxZ, 2 + (i % Math.max(1, maxZ - 1))));
    pool[i] = {
      id: i,
      x0: r(0) * width,
      startTime: r(1) * crossTime * 1.1,
      stopTime: 14.5 + r(7) * 2.2,
      speed,
      sway: 1.5 + r(3) * 3.2,
      frequency: 0.32 + r(4) * 0.42,
      phase: r(5) * Math.PI * 2,
      zLayer: zSlot + 0.5,
      size: i % 7 === 0 ? 2 : 1,
      defaultLandY: 16 + r(6) * Math.max(1, height - 18),
    };
  }
  return pool;
}

/**
 * Stateless analytical evaluation of 2.5D surface-colliding and depth-sorted particles at timestamp `time`.
 * - At `time === 0`, no falling flakes have entered the screen yet.
 * - When `loopDuration` is set, no particle starts a fall that wouldn't finish before `loopDuration`.
 * - Particles check reconstructed 2.5D upward collision ledges (`layer.collisionLedge`) on layers at or below
 *   their Z-depth, flattening from 2x2 to 1x1 pixel upon landing!
 */
export function evaluateCollidingParticles(
  pool: readonly ParticleSeed[],
  scene: ScenePhaseBake,
  time: number,
  loopDuration = Infinity,
): EvaluatedParticle[] {
  const { width, height, preset, windAngle, layers, layeredCoupling } = scene;
  const kind = preset.particleKind;
  if (kind === ParticleKind.None || time <= 0) return [];

  const out: EvaluatedParticle[] = [];
  const windDrift = Math.cos(windAngle * RAD_PER_DEGREE) * -4.5;

  for (let i = 0; i < pool.length; i++) {
    const p = pool[i];

    if (kind === ParticleKind.Firefly) {
      if (i >= 12) continue;
      const fx = positiveMod(p.x0 + Math.sin(time * 0.9 + p.phase) * 18 + time * 5.5, width) | 0;
      const fy = positiveMod(p.defaultLandY + Math.cos(time * 1.2 + p.phase) * 12, height) | 0;
      const pulse = 0.55 + 0.45 * Math.sin(time * 3.5 + p.phase);
      out.push({
        x: fx,
        y: fy,
        zLayer: p.zLayer,
        size: 1,
        color: [224, 255, 142, 255],
        isLightSource: true,
        intensity: pulse,
      });
      continue;
    }

    if (kind === ParticleKind.Sand) {
      // Fast wind-driven horizontal/diagonal sand grains
      if (i >= 76 || time < p.startTime) continue;
      const period = 1.8;
      const k = Math.floor((time - p.startTime) / period);
      const t0 = p.startTime + k * period;
      if (t0 + period > loopDuration) continue;
      const a = time - t0;
      const wRad = windAngle * RAD_PER_DEGREE;
      const wx = Math.cos(wRad);
      const wy = Math.sin(wRad);
      const gustSpeed = p.speed * 2.8;
      const sx = positiveMod(
        p.x0 + 41 * k + wx * gustSpeed * a + Math.sin(a * 5 + p.phase) * 2.2,
        width,
      ) | 0;
      const sy = positiveMod(
        p.defaultLandY + 19 * k + wy * gustSpeed * 0.45 * a + Math.cos(a * 4 + p.phase) * 1.5,
        height,
      ) | 0;
      out.push({
        x: sx,
        y: sy,
        zLayer: p.zLayer,
        size: i % 5 === 0 ? 2 : 1,
        color: i % 2 === 0 ? [246, 218, 164, 255] : [214, 176, 118, 255],
        isLightSource: false,
        intensity: 0,
      });
      continue;
    }

    if (kind === ParticleKind.Ember) {
      if (i >= 76 || time < p.startTime) continue;
      const period = 2.6;
      const k = Math.floor((time - p.startTime) / period);
      const t0 = p.startTime + k * period;
      if (t0 + period > loopDuration) continue;
      const a = time - t0;
      const ey = (p.defaultLandY - a * p.speed * 0.65) | 0;
      const ex =
        positiveMod(p.x0 + 23 * k + Math.sin(a * 3 + p.phase) * p.sway, width) | 0;
      if (ey >= 0 && ey < height) {
        out.push({
          x: ex,
          y: ey,
          zLayer: p.zLayer,
          size: 1,
          color: i % 2 === 0 ? [255, 162, 52, 255] : [255, 96, 32, 255],
          isLightSource: false,
          intensity: 0,
        });
      }
      continue;
    }

    if (kind === ParticleKind.Rain) {
      // Fast diagonal raindrop streaks with brief impact splash upon hitting collision ledges or ground
      if (i >= 110 || time < p.startTime * 0.45) continue;
      const rainSpeed = p.speed * 3.6;
      const fallDuration = (p.defaultLandY + 6.0) / rainSpeed;
      const splashHold = 0.14;
      const period = fallDuration + splashHold;
      const k = Math.floor((time - p.startTime * 0.45) / period);
      const t0 = p.startTime * 0.45 + k * period;
      if (t0 + period > loopDuration) continue;

      const a = time - t0;
      const activeFallT = Math.min(a, fallDuration);
      const fx = positiveMod(
        p.x0 + 53.0 * k + windDrift * 3.2 * activeFallT,
        width,
      );
      const fy = -4.0 + rainSpeed * activeFallT;
      const ix = fx | 0;
      const iy = fy | 0;
      if (iy < 0 || iy >= height) continue;

      let hitLedge = false;
      if (layeredCoupling && iy >= 3) {
        for (let li = layers.length - 1; li >= 0; li--) {
          const layer = layers[li];
          if (!layer.visible || layer.zIndex > p.zLayer) continue;
          if (layer.collisionLedge[iy * width + ix]) {
            hitLedge = true;
            break;
          }
        }
      }
      const landed = a > fallDuration || hitLedge;
      out.push({
        x: ix,
        y: iy,
        zLayer: p.zLayer,
        // size=1 marks landed splash crown; size=2 marks falling diagonal rain streak!
        size: landed ? 1 : 2,
        color: landed ? [204, 240, 255, 255] : [142, 198, 242, 255],
        isLightSource: false,
        intensity: 0,
      });
      continue;
    }

    // Snow, Sakura, or Rain
    if (time < p.startTime) continue;
    const fallDuration = (p.defaultLandY + 3.0) / p.speed;
    const period = fallDuration + REST_SECONDS;
    const k = Math.floor((time - p.startTime) / period);
    const t0 = p.startTime + k * period;
    if (t0 > p.stopTime || t0 + period > loopDuration) continue;

    const a = time - t0;
    const activeFallT = Math.min(a, fallDuration);
    const fx = positiveMod(
      p.x0 +
        37.0 * k +
        p.sway * Math.sin(2.0 * Math.PI * p.frequency * activeFallT + p.phase) +
        windDrift * activeFallT,
      width,
    );
    const fy = -3.0 + p.speed * activeFallT;
    const ix = fx | 0;
    const iy = fy | 0;
    if (iy < 0 || iy >= height) continue;

    // Check 2.5D ledge collision on layers at or below this particle's Z-plane
    let hitLedge = false;
    if (layeredCoupling && iy >= 3) {
      for (let li = layers.length - 1; li >= 0; li--) {
        const layer = layers[li];
        if (!layer.visible || layer.zIndex > p.zLayer) continue;
        if (layer.collisionLedge[iy * width + ix]) {
          hitLedge = true;
          break;
        }
      }
    }

    const landed = a > fallDuration || hitLedge;
    if (landed && k % 3 === 2) continue;

    const size: 1 | 2 =
      landed
        ? 1
        : kind === ParticleKind.Sakura || kind === ParticleKind.AutumnLeaf
          ? 2
          : p.size;
    const color: Rgba =
      kind === ParticleKind.Sakura
        ? i % 2 === 0
          ? [255, 184, 210, 255]
          : [244, 138, 176, 255]
        : kind === ParticleKind.AutumnLeaf
          ? i % 3 === 0
            ? [248, 174, 52, 255]
            : i % 3 === 1
              ? [226, 108, 34, 255]
              : [194, 58, 28, 255]
          : i % 3 === 0
            ? [206, 216, 236, 255]
            : [250, 252, 255, 255];

    out.push({
      x: ix,
      y: iy,
      zLayer: p.zLayer,
      size,
      color,
      isLightSource: false,
      intensity: 0,
    });
  }

  return out;
}
