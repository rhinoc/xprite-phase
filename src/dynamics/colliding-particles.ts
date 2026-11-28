import { hashU, positiveMod } from "../base/hash.js";
import {
  ParticleKind,
  type Rgba,
  type ScenePhaseBake,
} from "../base/types.js";
import {
  DEFAULT_WIND_STRENGTH,
  resolveIncidentSnowSlope,
} from "../coupling/cross-layer.js";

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
 * Accepts either a layer count (legacy `0..N-1` integer zIndex scale) or the scene's actual sorted
 * `zIndex` array (supporting arbitrary sparse, negative, fractional, or large zIndex values).
 */
export function createParticlePool(
  width: number,
  height: number,
  layerCountOrZValues: number | readonly number[] = 6,
  count?: number,
  salt = 81,
): ParticleSeed[] {
  const areaScale = (width * height) / (352 * 256);
  const resolvedCount =
    count ?? Math.max(48, Math.min(360, Math.round(DEFAULT_PARTICLE_COUNT * areaScale)));
  const pool: ParticleSeed[] = new Array(resolvedCount);

  const sortedZ = Array.isArray(layerCountOrZValues)
    ? [...layerCountOrZValues].sort((a, b) => a - b)
    : null;
  const layerCount = sortedZ ? sortedZ.length : Math.max(1, layerCountOrZValues as number);
  const maxZ = Math.max(0, layerCount - 1);

  const zForSlot = (slot: number): number => {
    if (!sortedZ || sortedZ.length === 0) return slot + 0.5;
    const clamped = Math.max(0, Math.min(sortedZ.length - 1, slot));
    if (clamped >= sortedZ.length - 1) return sortedZ[sortedZ.length - 1] + 0.5;
    const zCur = sortedZ[clamped];
    const zNext = sortedZ[clamped + 1];
    return zNext > zCur ? zCur + (zNext - zCur) * 0.5 : zCur;
  };

  for (let i = 0; i < resolvedCount; i++) {
    const r = (j: number) => hashU(i, j, salt);
    const speed = 20 + r(2) * 28;
    const crossTime = (height + 4) / speed;
    const zSlot =
      maxZ === 0
        ? 0
        : maxZ === 1
          ? 1
          : Math.min(maxZ, 1 + (i % maxZ));
    pool[i] = {
      id: i,
      x0: r(0) * width,
      startTime: r(1) * crossTime * 1.1,
      stopTime: Infinity,
      speed,
      sway: 1.5 + r(3) * 3.2,
      frequency: 0.32 + r(4) * 0.42,
      phase: r(5) * Math.PI * 2,
      zLayer: zForSlot(zSlot),
      size: i % 7 === 0 ? 2 : 1,
      defaultLandY: Math.max(4, Math.round(height * 0.06)) + r(6) * Math.max(1, height - Math.round(height * 0.08)),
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
  const { width, height, preset, windAngle, layers, layeredCoupling, coupling } = scene;
  const kind = preset.particleKind;
  if (kind === ParticleKind.None || time <= 0) return [];

  // Reuse precomputed Float64 SideView solid-occluder depth map from `coupling` (zero per-frame allocation,
  // exact for negative/fractional/sparse/large zIndex values!).
  const maxOccluderZ =
    layeredCoupling &&
    (kind === ParticleKind.Snow ||
      kind === ParticleKind.Rain ||
      kind === ParticleKind.Sakura ||
      kind === ParticleKind.AutumnLeaf)
      ? coupling.sideViewMaxOccluderZ
      : null;

  const out: EvaluatedParticle[] = [];
  const effWindStrength = Math.max(
    0,
    Math.min(1, Number.isFinite(scene.windStrength) ? scene.windStrength : DEFAULT_WIND_STRENGTH),
  );
  const incidentSlopeX = resolveIncidentSnowSlope(windAngle, effWindStrength);
  const windDrift = -incidentSlopeX * 9.5;

  const fireflyLimit = Math.max(6, Math.round(pool.length * 0.08));
  const sandEmberLimit = Math.max(24, Math.round(pool.length * 0.48));
  const rainLimit = Math.max(36, Math.round(pool.length * 0.68));

  for (let i = 0; i < pool.length; i++) {
    const p = pool[i];

    if (kind === ParticleKind.Firefly) {
      if (i >= fireflyLimit) continue;
      if (Number.isFinite(loopDuration) && time > loopDuration) continue;
      const fx = positiveMod(p.x0 + Math.sin(time * 0.9 + p.phase) * 18 + time * 5.5, width) | 0;
      const fy = positiveMod(p.defaultLandY + Math.cos(time * 1.2 + p.phase) * 12, height) | 0;
      const pulse = 0.55 + 0.45 * Math.sin(time * 3.5 + p.phase);
      out.push({
        x: fx,
        y: fy,
        zLayer: p.zLayer,
        size: 1,
        color: preset.torchColor,
        isLightSource: true,
        intensity: pulse,
      });
      continue;
    }

    if (kind === ParticleKind.Sand) {
      // Fast wind-driven horizontal/diagonal sand grains colored declaratively from preset.overlayRamp
      if (i >= sandEmberLimit || time < p.startTime) continue;
      const period = 1.8;
      const k = Math.floor((time - p.startTime) / period);
      const t0 = p.startTime + k * period;
      if (t0 + period > loopDuration) continue;
      const a = time - t0;
      const isCalm = effWindStrength <= 1e-4;
      const wRad = isCalm ? Math.PI * 0.5 : windAngle * RAD_PER_DEGREE;
      const wx = isCalm ? 0 : Math.cos(wRad);
      const wy = isCalm ? 1 : Math.sin(wRad);
      const gustSpeed = p.speed * (isCalm ? 0.6 : 1.4 + 1.8 * effWindStrength);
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
        color: i % 2 === 0 ? preset.overlayRamp[4] : preset.overlayRamp[3],
        isLightSource: false,
        intensity: 0,
      });
      continue;
    }

    if (kind === ParticleKind.Ember) {
      if (i >= sandEmberLimit || time < p.startTime) continue;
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
          color: i % 2 === 0 ? preset.overlayRamp[4] : preset.torchColor,
          isLightSource: false,
          intensity: 0,
        });
      }
      continue;
    }

    if (kind === ParticleKind.Rain) {
      // Fast wind-angled raindrop streaks with brief impact splash upon hitting collision ledges or ground
      if (i >= rainLimit || time < p.startTime * 0.45) continue;
      const rainSpeed = p.speed * 3.6;
      const fallDuration = (p.defaultLandY + 6.0) / rainSpeed;
      const splashHold = 0.14;
      const period = fallDuration + splashHold;
      const k = Math.floor((time - p.startTime * 0.45) / period);
      const t0 = p.startTime * 0.45 + k * period;
      if (t0 + period > loopDuration) continue;

      const a = time - t0;
      const activeFallT = Math.min(a, fallDuration);
      const rainXAt = (t: number) =>
        positiveMod(p.x0 + 53.0 * k + windDrift * 3.2 * t, width) | 0;
      const curY = (-4.0 + rainSpeed * activeFallT) | 0;
      if (curY < 0) continue;
      const maxCheckY = Math.min(height - 1, curY);

      // Scan fall trajectory from top down to find the FIRST eligible ledge hit and hold splash there
      // (prevents a particle from splashing on row N and then continuing through the roof on row N+1!).
      let ix = rainXAt(activeFallT);
      let iy = curY;
      let hitLedge = false;
      if (layeredCoupling) {
        for (let cy = 0; cy <= maxCheckY; cy++) {
          const hitT = (cy + 4.0) / rainSpeed;
          const hx = rainXAt(hitT);
          const pIdx = cy * width + hx;
          if (maxOccluderZ && maxOccluderZ[pIdx] > p.zLayer) continue;
          for (let li = layers.length - 1; li >= 0; li--) {
            const layer = layers[li];
            if (!layer.visible || layer.zIndex > p.zLayer) continue;
            if (layer.collisionLedge[pIdx] && coupling.layerIncidentOcclusion[li][pIdx] < 0.5) {
              hitLedge = true;
              ix = hx;
              iy = cy;
              if (a > hitT + splashHold) {
                iy = -1; // splash finished for this cycle
              }
              break;
            }
          }
          if (hitLedge) break;
        }
      }
      if (iy < 0 || iy >= height) continue;
      if (maxOccluderZ && maxOccluderZ[iy * width + ix] > p.zLayer) continue;

      const landed = a > fallDuration || hitLedge;
      out.push({
        x: ix,
        y: iy,
        zLayer: p.zLayer,
        // size=1 marks landed splash crown; size=2 marks falling wind-tilted rain streak!
        size: landed ? 1 : 2,
        color: landed ? preset.waterRamp[4] : preset.overhangColor,
        isLightSource: false,
        intensity: 0,
      });
      continue;
    }

    // Snow, Sakura, or AutumnLeaf — colors derived declaratively from `preset.overlayRamp`
    if (time < p.startTime) continue;
    const fallDuration = (p.defaultLandY + 3.0) / p.speed;
    const period = fallDuration + REST_SECONDS;
    const k = Math.floor((time - p.startTime) / period);
    const t0 = p.startTime + k * period;
    const loopCutoff = Number.isFinite(loopDuration) ? loopDuration - 0.25 : Infinity;
    if (t0 > p.stopTime || t0 + period > loopCutoff) continue;

    const a = time - t0;
    const activeFallT = Math.min(a, fallDuration);
    const snowXAt = (t: number) =>
      positiveMod(
        p.x0 +
          37.0 * k +
          p.sway * Math.sin(2.0 * Math.PI * p.frequency * t + p.phase) +
          windDrift * t,
        width,
      ) | 0;
    const curY = (-3.0 + p.speed * activeFallT) | 0;
    if (curY < 0) continue;
    const maxCheckY = Math.min(height - 1, curY);

    // Find the FIRST eligible 2.5D ledge hit along the fall trajectory and rest there through REST_SECONDS
    let ix = snowXAt(activeFallT);
    let iy = curY;
    let hitLedge = false;
    if (layeredCoupling) {
      for (let cy = 0; cy <= maxCheckY; cy++) {
        const hitT = (cy + 3.0) / p.speed;
        const hx = snowXAt(hitT);
        const pIdx = cy * width + hx;
        if (maxOccluderZ && maxOccluderZ[pIdx] > p.zLayer) continue;
        for (let li = layers.length - 1; li >= 0; li--) {
          const layer = layers[li];
          if (!layer.visible || layer.zIndex > p.zLayer) continue;
          if (layer.collisionLedge[pIdx] && coupling.layerIncidentOcclusion[li][pIdx] < 0.5) {
            hitLedge = true;
            ix = hx;
            iy = cy;
            if (a > hitT + REST_SECONDS) {
              iy = -1; // rest finished for this cycle
            }
            break;
          }
        }
        if (hitLedge) break;
      }
    }
    if (iy < 0 || iy >= height) continue;
    if (maxOccluderZ && maxOccluderZ[iy * width + ix] > p.zLayer) continue;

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
          ? preset.overlayRamp[3]
          : preset.overlayRamp[2]
        : kind === ParticleKind.AutumnLeaf
          ? i % 3 === 0
            ? preset.overlayRamp[3]
            : i % 3 === 1
              ? preset.overlayRamp[2]
              : preset.overlayRamp[1]
          : i % 3 === 0
            ? preset.overlayRamp[2]
            : preset.overlayRamp[4];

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
