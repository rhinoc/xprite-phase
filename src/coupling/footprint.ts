import { positiveMod } from "../base/hash.js";
import { boxMeanSeparable } from "../base/integral-image.js";
import { symRound } from "../base/oklab-math.js";
import { LayerRole, type LayerGBuffer25D } from "../base/types/index.js";
import { DEFAULT_WIND_STRENGTH } from "./wind.js";

const RAD_PER_DEGREE = Math.PI / 180;

interface ComponentBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly area: number;
}

interface ConnectedComponents {
  readonly compMap: Int32Array;
  readonly bounds: readonly ComponentBounds[];
}

function labelConnectedComponents(
  width: number,
  height: number,
  foreground: Uint8Array,
): ConnectedComponents {
  const count = width * height;
  const compMap = new Int32Array(count).fill(-1);
  const bounds: ComponentBounds[] = [];
  const queue = new Int32Array(count);

  for (let i = 0; i < count; i++) {
    if (!foreground[i] || compMap[i] >= 0) continue;
    const cid = bounds.length;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = i;
    compMap[i] = cid;
    let minX = i % width;
    let maxX = minX;
    let minY = (i / width) | 0;
    let maxY = minY;
    let area = 0;

    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cx = cur % width;
      const cy = (cur / width) | 0;
      area++;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const ni = ny * width + nx;
          if (foreground[ni] && compMap[ni] < 0) {
            compMap[ni] = cid;
            queue[qTail++] = ni;
          }
        }
      }
    }
    bounds.push({ minX, maxX, minY, maxY, area });
  }

  return { compMap, bounds };
}

interface CanopyTrunkAnchor {
  readonly drop: number;
  readonly trunkCenterX: number;
  readonly trunkMaxY: number;
}

/**
 * Resolve the vertical drop (`trunk.maxY - canopy.maxY`) and trunk anchor from each elevated
 * `Canopy` component to its supporting lower-Z `Prop` trunk base when trees are split across
 * `Prop` (trunk) and `Canopy` (crown) layers — common in 2.5D top-down RPG tilemaps.
 *
 * Purely geometric support matching rejects large background walls/buildings and leaves grounded
 * bushes or unsplit trees at `null`.
 */
function resolveCanopyTrunkAnchors(
  width: number,
  height: number,
  canopy: ConnectedComponents,
  lowerPropLayers: readonly LayerGBuffer25D[],
): (CanopyTrunkAnchor | null)[] {
  const anchors: (CanopyTrunkAnchor | null)[] = new Array(canopy.bounds.length).fill(null);
  if (lowerPropLayers.length === 0 || canopy.bounds.length === 0) {
    return anchors;
  }

  const propComps = lowerPropLayers.map((pl) =>
    labelConnectedComponents(width, height, pl.foreground),
  );

  for (let ci = 0; ci < canopy.bounds.length; ci++) {
    const c = canopy.bounds[ci];
    const cW = c.maxX - c.minX + 1;
    const cH = c.maxY - c.minY + 1;
    if (c.area < 40 || cH < 12) continue;

    const cCenterX = (c.minX + c.maxX) * 0.5;
    const maxAllowedDrop = Math.max(12, Math.round(cH * 0.65));
    const minTrunkTopY = c.minY + Math.round(cH * 0.45);
    const maxTrunkArea = c.area * 0.55;

    let bestScore = 0;
    let bestAnchor: CanopyTrunkAnchor | null = null;

    for (const pc of propComps) {
      for (let pi = 0; pi < pc.bounds.length; pi++) {
        const p = pc.bounds[pi];
        if (p.area < 15 || p.area > maxTrunkArea) continue;
        const drop = p.maxY - c.maxY;
        if (drop < 1 || drop > maxAllowedDrop) continue;
        if (p.minY < minTrunkTopY) continue;
        if (p.minX < c.minX - 2 || p.maxX > c.maxX + 2) continue;
        const pW = p.maxX - p.minX + 1;
        if (pW > cW) continue;

        // Verify direct overlap or tight vertical contact (<= 2px) with this canopy component
        let contactPx = 0;
        const y0 = Math.max(c.minY, p.minY - 2);
        const y1 = Math.min(c.maxY, p.maxY);
        const x0 = Math.max(c.minX, p.minX);
        const x1 = Math.min(c.maxX, p.maxX);
        for (let y = y0; y <= y1; y++) {
          const row = y * width;
          const rowBelow = Math.min(height - 1, y + 2) * width;
          for (let x = x0; x <= x1; x++) {
            if (
              canopy.compMap[row + x] === ci &&
              (pc.compMap[row + x] === pi || pc.compMap[rowBelow + x] === pi)
            ) {
              contactPx++;
            }
          }
        }
        if (contactPx < 4) continue;

        const pCenterX = (p.minX + p.maxX) * 0.5;
        const centerDistNorm = Math.min(1, Math.abs(pCenterX - cCenterX) / Math.max(1, cW * 0.5));
        const score = contactPx * (1.0 - 0.55 * centerDistNorm);
        if (score > bestScore) {
          bestScore = score;
          bestAnchor = { drop, trunkCenterX: pCenterX, trunkMaxY: p.maxY };
        }
      }
    }

    anchors[ci] = bestAnchor;
  }

  return anchors;
}

/**
 * Project each 8-connected object's 2.5D vertical sprite silhouette onto the 2D ground plane (Z = 0).
 *
 * In 2.5D top-down oblique pixel art, `y_screen = Y_world - Z_world`:
 * the upper crown of a tree or roof of a tower is drawn at small `y_screen` because of its height `Z_world`,
 * NOT because it touches the ground behind the object.
 * Projecting each pixel `(x, y)` of component `c` (with ground anchor `groundBaseY = baseY + crownDropY`) down to:
 *   `y_ground = round(groundBaseY - footprintRatio * (baseY - y))`
 * anchors all wind shelter and contact AO strictly to the object's ground footprint around its base!
 */
export function accumulateGroundFootprint(
  layer: LayerGBuffer25D,
  footprintStrength: Float32Array,
  contactAo: Float32Array,
  lowerPropLayers: readonly LayerGBuffer25D[] = [],
): void {
  const { width, height, foreground } = layer;
  const count = width * height;
  const { compMap, bounds } = labelConnectedComponents(width, height, foreground);

  // Also compute column-local bottom base `localBaseY` for wide tiled forest strips (> 110px tall)
  const localBaseY = new Int16Array(count);
  for (let x = 0; x < width; x++) {
    let curBase = height - 1;
    for (let y = height - 1; y >= 0; y--) {
      const i = y * width + x;
      if (!foreground[i]) {
        curBase = Math.max(0, y - 1);
      } else {
        if (y === height - 1 || !foreground[(y + 1) * width + x]) {
          curBase = y;
        }
        localBaseY[i] = curBase;
      }
    }
  }

  const isCanopy = layer.role === LayerRole.Canopy;
  const canopyAnchors = isCanopy
    ? resolveCanopyTrunkAnchors(width, height, { compMap, bounds }, lowerPropLayers)
    : null;
  // Ground depth of the footprint relative to sprite height:
  // A tall 2.5D tree/tower extends mostly in +Z; its ground-plane depth is ~24% of its vertical sprite height.
  const footprintDepthRatio = isCanopy ? 0.24 : 0.18;
  const baseWeight = isCanopy ? 0.92 : 0.78;

  // Smooth transition between component-global base and column-local base across tall multi-tree groves
  // (eliminates any sudden shadow-anchor jump at a hardcoded height cutoff!)
  const mergedGroveMinH = Math.max(52, Math.round(height * 0.28));
  const mergedGroveMaxH = Math.max(84, Math.round(height * 0.45));
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;
      const cid = compMap[i];
      const cb = bounds[cid];
      const cSpanX = cb.maxX - cb.minX + 1;
      const cSpanY = cb.maxY - cb.minY + 1;
      const anchor = canopyAnchors ? canopyAnchors[cid] : null;
      const crownDrop = anchor ? anchor.drop : 0;
      const groveBlend = Math.max(
        0,
        Math.min(1, (cSpanY - mergedGroveMinH) / Math.max(12, mergedGroveMaxH - mergedGroveMinH)),
      );
      const baseY = cb.maxY * (1 - groveBlend) + localBaseY[i] * groveBlend;
      const elevPx = Math.max(0, baseY - y);

      // Ignore the very top narrow spire/sword-tip pixels so thin tips don't widen the ground footprint
      const topCutoff = crownDrop > 0 ? 0.85 : 0.75;
      if (cSpanY > 24 && elevPx > cSpanY * topCutoff) continue;

      let groundY: number;
      let strength: number;
      if (anchor) {
        // Elevated split canopy: project an elliptical umbrella centered around the trunk base,
        // tapering smoothly toward the sparse outer foliage rim so wind-driven precipitation can
        // drift beneath the outer skirt without overshooting past the trunk foot.
        const projectedDrop = Math.max(1, crownDrop * 0.84);
        const groundBaseY = baseY + projectedDrop;
        const effectiveDepthRatio = Math.min(
          0.50,
          Math.max(footprintDepthRatio, (projectedDrop + 2) / Math.max(1, cSpanY * topCutoff)),
        );
        groundY = Math.min(
          height - 1,
          Math.max(0, Math.round(groundBaseY - effectiveDepthRatio * elevPx)),
        );
        const footTop = cb.maxY - 2;
        const footBot = cb.maxY + projectedDrop;
        const footCenterY = (footTop + footBot) * 0.5;
        const footHalfH = Math.max(4, (footBot - footTop) * 0.58);
        const footHalfW = Math.max(6, cSpanX * 0.38);
        const dxNorm = (x - anchor.trunkCenterX) / footHalfW;
        const dyNorm = (groundY - footCenterY) / footHalfH;
        const r2 = dxNorm * dxNorm + dyNorm * dyNorm;
        if (r2 >= 1.0) continue;
        const radialCore = Math.pow(1.0 - r2, 0.75);
        strength = baseWeight * (0.28 + 0.72 * radialCore);
      } else {
        groundY = Math.min(
          height - 1,
          Math.max(0, Math.round(baseY - footprintDepthRatio * elevPx)),
        );
        // Pixels closer to the lower boughs / base contribute strongest to ground shelter
        const elevAtten = 1.0 - Math.min(0.65, (elevPx / Math.max(12, cSpanY)) * 0.65);
        strength = baseWeight * elevAtten;
      }

      const gIdx = groundY * width + x;
      if (strength > footprintStrength[gIdx]) {
        footprintStrength[gIdx] = strength;
      }

      // Ground contact AO right around every grounded object's actual local base contact
      // (skip airborne/floating layers where `grounded === false` AND elevated split canopies
      // whose lower-Z trunk already anchors ground contact AO at the real root!)
      if (layer.grounded !== false && crownDrop === 0) {
        const localElev = Math.max(0, localBaseY[i] - y);
        if (localElev <= 4) {
          const aoBase = isCanopy ? 0.34 : 0.32;
          const aoY = Math.min(height - 1, localBaseY[i]);
          const a0 = aoY * width + x;
          if (aoBase > contactAo[a0]) contactAo[a0] = aoBase;
          if (aoY + 1 < height) {
            const a1 = (aoY + 1) * width + x;
            if (aoBase * 0.85 > contactAo[a1]) contactAo[a1] = aoBase * 0.85;
          }
          if (aoY + 2 < height) {
            const a2 = (aoY + 2) * width + x;
            if (aoBase * 0.55 > contactAo[a2]) contactAo[a2] = aoBase * 0.55;
          }
        }
      }
    }
  }
}

/**
 * Raymarch wind/light shelter from ground-plane footprints and apply O(N) separable box smoothing
 * to both `shelter` and `contactAo`.
 */
export function computeWindShelterAndAo(
  width: number,
  height: number,
  footprintStrength: Float32Array,
  rawContactAo: Float32Array,
  windAngleDeg: number,
  windStrength: number,
  toroidal: boolean,
): {
  readonly shelter: Float32Array;
  readonly contactAo: Float32Array;
} {
  const count = width * height;
  const rawShelter = new Float32Array(count);

  // Smoothly blend calm vertical overhead shelter (`windScale = 0`) into full windward shelter
  // (`windScale = 1` at default `0.35`, extending gently up to `1.0` without any direction flip
  // at 270 deg or discrete step-count jump!).
  const effW = Math.max(
    0,
    Math.min(1, Number.isFinite(windStrength) ? windStrength : DEFAULT_WIND_STRENGTH),
  );
  const windScale = Math.min(1, effW / DEFAULT_WIND_STRENGTH);
  const rad = windAngleDeg * RAD_PER_DEGREE;
  const wx = Math.cos(rad);
  const wy = -Math.sin(rad);
  const minDim = Math.min(width, height);
  const baseSteps = Math.max(6, Math.min(24, Math.round(minDim * 0.047)));
  const calmSteps = Math.max(4, Math.round(baseSteps * 0.45));
  const windSteps = baseSteps;
  const shelterSmoothRadius = Math.max(2, Math.min(6, Math.round(minDim * 0.012)));

  const traceDirShelter = (
    x: number,
    y: number,
    dx: number,
    dy: number,
    steps: number,
    baseSh: number,
  ): number => {
    let sh = baseSh;
    for (let step = 1; step <= steps; step++) {
      let sx = symRound(x + dx * step);
      let sy = symRound(y + dy * step);
      if (toroidal) {
        sx = positiveMod(sx, width);
        sy = positiveMod(sy, height);
      } else if (sx < 0 || sx >= width || sy < 0 || sy >= height) {
        break;
      }
      const fs = footprintStrength[sy * width + sx];
      if (fs > 0.15) {
        const atten = 1.0 - step / (steps + 1);
        sh = Math.max(sh, fs * atten * 0.9);
      }
    }
    return sh;
  };

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const baseSh = footprintStrength[i] * 0.85;
      if (windScale <= 1e-4) {
        rawShelter[i] = traceDirShelter(x, y, 0, -1, calmSteps, baseSh);
      } else if (windScale >= 1 - 1e-4) {
        rawShelter[i] = traceDirShelter(x, y, wx, wy, windSteps, baseSh);
      } else {
        const calmSh = traceDirShelter(x, y, 0, -1, calmSteps, baseSh);
        const windSh = traceDirShelter(x, y, wx, wy, windSteps, baseSh);
        rawShelter[i] = calmSh * (1 - windScale) + windSh * windScale;
      }
    }
  }

  // O(N) separable integral box mean filter for soft penumbra on both shelter and contactAo
  const shelter = boxMeanSeparable(rawShelter, width, height, shelterSmoothRadius, toroidal);
  const contactAo = boxMeanSeparable(
    rawContactAo,
    width,
    height,
    Math.max(1, shelterSmoothRadius - 1),
    toroidal,
  );
  return { shelter, contactAo };
}
