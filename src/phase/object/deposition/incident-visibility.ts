import { smoothValueNoise2D } from "../../../base/hash.js";
import { symRound } from "../../../base/oklab-math.js";
import type { LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropCanopySurfaceIntrinsic } from "../surface/index.js";

export function macroWave(x: number, y: number, salt: number): number {
  const n1 = smoothValueNoise2D(x / 18, y / 16, 173 + salt);
  const n2 = smoothValueNoise2D(x / 9.5, y / 9.0, 211 + salt);
  return (0.72 * n1 + 0.28 * n2) * 2.0 - 1.0;
}

export interface IncidentVisibilityField {
  /** 1 where a same-component overhang blocks incoming precipitation along the parallel fall ray. */
  readonly selfOcc: Uint8Array;
  /** Component ID casting a shadow onto an air pixel (-1 if unobstructed air). */
  readonly airShadowComp: Int32Array;
  /** Continuous [0, 1] incoming visibility combining cross-layer `incidentOcclusion` and `selfOcc`. */
  readonly visibility: Float32Array;
  /** Ray steps inside solid foreground to open air along the incoming ray (0 at open-sky boundary). */
  readonly depthToAir: Uint8Array;
  /** 1 where the incoming ray exited the cropped top viewport border rather than open air. */
  readonly hitCameraTop: Uint8Array;
  /** Number of internal structural barriers (interior outlines, underside normals, Oklab jumps) crossed to air. */
  readonly barriers: Uint8Array;
}

export function writeDirectArrival(
  i: number,
  tau: number,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
): void {
  const clamped = Math.max(0.04, Math.min(0.97, tau));
  continuousRank[i] = Math.max(1, Math.min(254, Math.round(clamped * 254)));
  stageMap[i] = clamped <= 0.25 ? 1 : clamped <= 0.50 ? 2 : clamped <= 0.75 ? 3 : 4;
}

interface RayDomain {
  readonly objects?: Pick<PropCanopySurfaceIntrinsic, "compMap" | "compMaxY">;
  readonly topDown?: boolean;
}

/** Sweep along the major axis so even a grazing ray advances at most one pixel on the other axis.
 * A second intersection beyond air receives no direct flux. */
function accumulateSky(
  layer: LayerGBuffer25D,
  slope: number,
  weight: number,
  flux: Float32Array,
  domain: RayDomain,
): void {
  const { width, height, foreground } = layer;
  const horizontal = Math.abs(slope) > 1;
  const lines = horizontal ? width : height;
  const length = horizontal ? height : width;
  const increment = horizontal ? width : 1;
  const drift = horizontal ? -1 / Math.abs(slope) : slope;
  const shifts = new Int8Array(lines + 1);
  for (let k = 1; k < lines; k++) shifts[k] = symRound(drift * k) - symRound(drift * (k - 1));
  const majorStep = horizontal ? (slope > 0 ? -1 : 1) : width;
  const objects = domain.objects;
  const owners = objects?.compMaxY.length ?? 1;
  const rayAt = new Uint32Array(owners);
  const lastHit = new Uint32Array(owners);
  const lengthOfRun = new Uint32Array(owners);
  const blocked = new Uint8Array(owners);
  let ray = 0;

  const trace = (start: number, initial: number) => {
    ray++;
    let q = initial;
    let previous = -1;
    for (let k = start; k < lines; k++) {
      const base = horizontal ? (slope > 0 ? width - 1 - k : k) : k * width;
      const i = base + q * increment;
      if (foreground[i]) {
        const owner = objects?.compMap[i] ?? 0;
        const gap = rayAt[owner] === ray ? k - lastHit[owner] - 1 : -1;
        if (gap !== 0) {
          blocked[owner] = Number(gap > 0 && (!domain.topDown || gap <= lengthOfRun[owner]));
          lengthOfRun[owner] = 0;
        }
        rayAt[owner] = ray;
        lastHit[owner] = k;
        lengthOfRun[owner]++;
        if (!blocked[owner]) flux[i] += weight;
      } else if (previous >= 0 && shifts[k] && !foreground[previous]) {
        const a = i - majorStep;
        const b = previous + majorStep;
        if (foreground[a] && foreground[b]) {
          const owner = objects?.compMap[a] ?? 0;
          rayAt[owner] = ray;
          lastHit[owner] = k - 1;
          lengthOfRun[owner] = 1;
        }
      }
      previous = i;
      q -= shifts[k + 1];
      if (q < 0 || q >= length) break;
    }
  };
  for (let q = 0; q < length; q++) trace(0, q);
  for (let k = 1; k < lines; k++) {
    if (shifts[k]) trace(k, shifts[k] > 0 ? length - 1 : 0);
  }
}

/** Angular quadrature of the visible sky. Scatter redistributes incident flux
 * between the direct ray and symmetric samples of the diffuse hemisphere. */
export function computeSkyVisibility(
  layer: LayerGBuffer25D,
  occlusion: Float32Array,
  slope: number,
  scatter: number,
  domain: RayDomain = {},
): Float32Array {
  const flux = new Float32Array(layer.foreground.length);
  accumulateSky(layer, slope, 1 - scatter, flux, domain);
  if (scatter > 0) {
    for (const sign of [-1, 1]) {
      accumulateSky(layer, slope * 0.4 + sign * 0.4, scatter * 0.3, flux, domain);
      accumulateSky(layer, slope * 0.4 + sign * 1.15, scatter * 0.16, flux, domain);
      accumulateSky(layer, slope * 0.4 + sign * 2.8, scatter * 0.04, flux, domain);
    }
  }
  for (let i = 0; i < flux.length; i++) flux[i] *= 1 - occlusion[i];
  return flux;
}

/**
 * Unified O(W * H) Bresenham parallel-ray incident transport shared across ALL 2.5D prop/canopy modes
 * (`TopBlanket`, `AeolianDrift`, `FresnelWetSheen`, `FoliarSenescence`, `EpiphyticMoss`).
 */
export function computeIncidentVisibilityField(
  layer: LayerGBuffer25D,
  intrinsic: PropCanopySurfaceIntrinsic,
  incidentOcclusion: Float32Array,
  slopeX: number,
  includeDepthAndBarriers = true,
): IncidentVisibilityField {
  const { width, height, foreground, thinOutline, normalY } = layer;
  const { compMap, pixL, pixA, pixB, topBorderFullBleed, croppedTopCol } = intrinsic;
  const count = width * height;

  const selfOcc = new Uint8Array(count);
  const airShadowComp = new Int32Array(count).fill(-1);
  const visibility = new Float32Array(count);
  const depthToAir = new Uint8Array(count);
  const hitCameraTop = new Uint8Array(count);
  const barriers = new Uint8Array(count);

  let prevComp = new Int32Array(width).fill(-1);
  let prevAir = new Uint8Array(width);
  let prevBlocked = new Uint8Array(width);
  let prevDepth = new Uint8Array(width);
  let prevHitTop = new Uint8Array(width);
  let prevBarriers = new Uint8Array(width);
  let prevNonOutIdx = new Int32Array(width).fill(-1);

  let curComp = new Int32Array(width).fill(-1);
  let curAir = new Uint8Array(width);
  let curBlocked = new Uint8Array(width);
  let curDepth = new Uint8Array(width);
  let curHitTop = new Uint8Array(width);
  let curBarriers = new Uint8Array(width);
  let curNonOutIdx = new Int32Array(width).fill(-1);

  for (let y = 0; y < height; y++) {
    const shift = y === 0 ? 0 : symRound(slopeX * y) - symRound(slopeX * (y - 1));
    const row = y * width;
    const prevRow = (y - 1) * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const upX = x + shift;
      const hasPrev = y > 0 && upX >= 0 && upX < width;
      const pComp = hasPrev ? prevComp[upX] : -1;
      const pAir = hasPrev ? prevAir[upX] : 0;
      const pBlocked = hasPrev ? prevBlocked[upX] : 0;

      if (!foreground[i]) {
        curComp[x] = pComp;
        curAir[x] = pComp >= 0 ? 1 : 0;
        curBlocked[x] = 0;
        if (pComp >= 0) airShadowComp[i] = pComp;
        if (includeDepthAndBarriers) {
          curDepth[x] = 0;
          curHitTop[x] = 0;
          curBarriers[x] = 0;
          curNonOutIdx[x] = -1;
        }
        continue;
      }

      const cid = compMap[i];
      const nextBlocked =
        pComp === cid && pAir === 1
          ? 4
          : pComp === cid && pBlocked > 1
            ? pBlocked - 1
            : 0;
      const isSelfBlocked = nextBlocked > 0 ? 1 : 0;
      if (isSelfBlocked) selfOcc[i] = 1;
      curComp[x] = cid;
      curAir[x] = 0;
      curBlocked[x] = nextBlocked;

      const crossOcc = incidentOcclusion[i];
      visibility[i] = isSelfBlocked ? 0 : Math.max(0, 1.0 - crossOcc);

      if (!includeDepthAndBarriers) continue;

      const prevIdx = hasPrev ? prevRow + upX : -1;
      if (!hasPrev) {
        const isCropped =
          y === 0 && (topBorderFullBleed || croppedTopCol[x] === 1) ? 1 : 0;
        curDepth[x] = 0;
        curHitTop[x] = isCropped;
        curBarriers[x] = 0;
        curNonOutIdx[x] = thinOutline[i] ? -1 : i;
      } else if (!foreground[prevIdx]) {
        curDepth[x] = 0;
        curHitTop[x] = 0;
        curBarriers[x] = 0;
        curNonOutIdx[x] = thinOutline[i] ? -1 : i;
      } else {
        curDepth[x] = Math.min(255, prevDepth[upX] + 1);
        curHitTop[x] = prevHitTop[upX];
        let b = prevBarriers[upX];
        const pNonOut = prevNonOutIdx[upX];
        if (thinOutline[prevIdx] && pNonOut >= 0) {
          b = Math.min(255, b + 1);
        } else if (!thinOutline[prevIdx] && normalY[prevIdx] < -0.20) {
          b = Math.min(255, b + 1);
        }
        if (!thinOutline[i] && pNonOut >= 0) {
          const dL = pixL[i] - pixL[pNonOut];
          const dA = pixA[i] - pixA[pNonOut];
          const dB = pixB[i] - pixB[pNonOut];
          if (Math.sqrt(0.18 * dL * dL + dA * dA + dB * dB) > 0.095) {
            b = Math.min(255, b + 1);
          }
        }
        curBarriers[x] = b;
        curNonOutIdx[x] = thinOutline[i] ? pNonOut : i;
      }

      depthToAir[i] = curDepth[x];
      hitCameraTop[i] = curHitTop[x];
      barriers[i] = curBarriers[x];
    }

    let tmpI = prevComp;
    prevComp = curComp;
    curComp = tmpI;
    let tmpU = prevAir;
    prevAir = curAir;
    curAir = tmpU;
    tmpU = prevBlocked;
    prevBlocked = curBlocked;
    curBlocked = tmpU;
    if (includeDepthAndBarriers) {
      tmpU = prevDepth;
      prevDepth = curDepth;
      curDepth = tmpU;
      tmpU = prevHitTop;
      prevHitTop = curHitTop;
      curHitTop = tmpU;
      tmpU = prevBarriers;
      prevBarriers = curBarriers;
      curBarriers = tmpU;
      tmpI = prevNonOutIdx;
      prevNonOutIdx = curNonOutIdx;
      curNonOutIdx = tmpI;
    }
  }

  return { selfOcc, airShadowComp, visibility, depthToAir, hitCameraTop, barriers };
}
