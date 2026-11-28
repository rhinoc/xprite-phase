import { hashU } from "../base/hash.js";
import {
  ExtrudeKind,
  LayerRole,
  type LayerGBuffer25D,
} from "../base/types.js";

/**
 * 1. Discrete Cellular Sandpile Repose Sliding:
 *    Active pixels on overly steep lateral slopes (N_y < 0.15 and |N_x| > 0.55) slide 1px down-gradient
 *    into adjacent concave valleys (curvature < -0.1) or upward ledges.
 * 2. Morphological Valley Bridging (1D/2D Closing):
 *    Fills 1px horizontal V-notches between active pixels at Stage 3 to form cohesive "pillow caps".
 */
export function applySandpileAndValleyBridging(
  layer: LayerGBuffer25D,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  enableSlide: boolean,
): void {
  const { width, height, foreground, thinOutline, normalX, normalY, curvature, collisionLedge, phaseMask } =
    layer;

  if (enableSlide) {
    for (let y = 1; y < height - 2; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        const st = stageMap[i];
        if (!foreground[i] || st === 0) continue;

        // Steep lateral slope check (Angle of Repose violation)
        if (normalY[i] < 0.14 && Math.abs(normalX[i]) > 0.52) {
          const slideDx = normalX[i] > 0 ? 1 : -1;
          const targetIdx = (y + 1) * width + (x + slideDx);
          if (
            foreground[targetIdx] &&
            (!phaseMask || phaseMask[targetIdx]) &&
            !thinOutline[targetIdx] &&
            stageMap[targetIdx] === 0 &&
            (curvature[targetIdx] < -0.05 || collisionLedge[targetIdx] || normalY[targetIdx] > 0.25)
          ) {
            stageMap[targetIdx] = Math.min(3, st + 1);
            continuousRank[targetIdx] = Math.min(254, continuousRank[i] + 24);
          }
        }
      }
    }
  }

  // Morphological Valley Bridging (1px horizontal gap closing at Stage 3)
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const i = row + x;
      if (foreground[i] && (!phaseMask || phaseMask[i]) && stageMap[i] === 0 && !thinOutline[i]) {
        const left = stageMap[i - 1];
        const right = stageMap[i + 1];
        if (left > 0 && right > 0) {
          stageMap[i] = 3;
          continuousRank[i] = Math.max(continuousRank[i - 1], continuousRank[i + 1], 185);
        }
      }
    }
  }
}

/**
 * Compute Exterior Morphological Extrusion (including Pixel Composer `MK_Drip` & `MK_Grass` micro-operators):
 * 1. Upward Cap Extrusion & Closed 4/8-Neighbor Dark Outline Re-Wrapping (`enableOutlineLift`):
 *    Lifts top thin dark outlines into the active cap at Stage 3 and closes a 1px dark outline ring
 *    around newly exposed cap pixels so outlined pixel art never suffers from broken side outlines.
 * 2. Downward Overhang Filaments & Tapered Drips (`enableOverhangs` + `enableTaperedDrips`, inspired by `sh_mk_drip.fsh`):
 *    Sprouts 1-3px pixel icicles, moss tendrils, or rain beads below downward-facing overhangs (`N_y < -0.25`),
 *    with optional 2px-to-1px root tapering and glistening droplet tips (`extrudeTone = 4`).
 * 3. Upward Pixel Surface Tufts (`enableSurfaceTufts`, inspired by `sh_mk_grass_grow.fsh`):
 *    Sprouts 1-2px pixel-art moss/foliage micro-tufts (`Line` / `V` clusters) upward from colonized horizontal ledges.
 */
export function computeExteriorMorphology(
  layer: LayerGBuffer25D,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  enableOverhangs: boolean,
  salt: number,
  options: {
    readonly enableOutlineLift?: boolean;
    readonly enableTaperedDrips?: boolean;
    readonly enableSurfaceTufts?: boolean;
    /** Optional per-pixel mask for elevated `Path` structures (no underlying Ground) eligible for 3D cap lift & icicles. */
    readonly elevatedPathMask?: Uint8Array;
    /** Optional per-pixel incident occlusion field so outline lift does not activate shadowed pixels. */
    readonly incidentOcclusion?: Float32Array;
  } = {},
): {
  extrudeKind: Uint8Array;
  extrudeStage: Uint8Array;
  extrudeRank: Uint8Array;
  extrudeTone: Uint8Array;
} {
  const { width, height, foreground, thinOutline, normalY, role, phaseMask } = layer;
  const count = width * height;
  const extrudeKind = new Uint8Array(count);
  const extrudeStage = new Uint8Array(count);
  const extrudeRank = new Uint8Array(count);
  const extrudeTone = new Uint8Array(count);

  const elevatedPathMask = options.elevatedPathMask;
  const isElevatedPathRole = role === LayerRole.Path && Boolean(elevatedPathMask);

  if (
    role === LayerRole.Backdrop ||
    role === LayerRole.Ground ||
    role === LayerRole.Water ||
    (role === LayerRole.Path && !isElevatedPathRole)
  ) {
    return { extrudeKind, extrudeStage, extrudeRank, extrudeTone };
  }

  const enableOutlineLift = options.enableOutlineLift ?? true;
  const enableTaperedDrips = options.enableTaperedDrips ?? false;
  const enableSurfaceTufts = options.enableSurfaceTufts ?? false;
  const incidentOcclusion = options.incidentOcclusion;
  const allowDest = (destIdx: number): boolean => !phaseMask || phaseMask[destIdx] !== 0;
  const rankToStage = (rank: number): number =>
    rank <= 64 ? 1 : rank <= 128 ? 2 : rank <= 192 ? 3 : 4;

  if (enableOutlineLift) {
    // Pass 1:
    // - Outlined pixel art (`thinOutline[i] === 1`, populated upstream on both 3D roles and Path):
    //   lift the dark outline 1px upward into air and turn the former top outline into bright snow (`toneMap = 4`),
    //   inheriting the supporting cap's continuous rank so lifted outlines emerge smoothly with the advancing front!
    // - Lineless pixel art: emit a smooth, rounded 1px upward `ExtrudedCap` snow crown over wide continuous top runs.
    for (let y = 1; y < height - 2; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        if (isElevatedPathRole && !elevatedPathMask![i]) continue;

        const isTopBoundary = !foreground[i - width];
        if (!isTopBoundary) continue;

        const aboveIdx = i - width;
        if (foreground[aboveIdx] || !allowDest(aboveIdx)) continue;
        if (incidentOcclusion && incidentOcclusion[i] >= 0.5) continue;

        if (thinOutline[i] === 1) {
          const belowIdx = i + width;
          const capBelow = foreground[belowIdx] && stageMap[belowIdx] > 0;
          const capBelowLeft = x > 1 && foreground[belowIdx - 1] && stageMap[belowIdx - 1] > 0;
          const capBelowRight = x < width - 2 && foreground[belowIdx + 1] && stageMap[belowIdx + 1] > 0;
          if (!capBelow || (!capBelowLeft && !capBelowRight)) continue;

          const baseRank = continuousRank[belowIdx] > 0 ? continuousRank[belowIdx] : 140;
          const liftedRank = Math.max(24, Math.min(252, Math.max(baseRank, baseRank + 18)));
          const liftedStage = rankToStage(liftedRank);
          stageMap[i] = liftedStage;
          toneMap[i] = 4;
          continuousRank[i] = liftedRank;
          extrudeKind[aboveIdx] = ExtrudeKind.LiftedOutline;
          extrudeStage[aboveIdx] = liftedStage;
          extrudeRank[aboveIdx] = Math.min(254, Math.max(liftedRank, liftedRank + 6));
        } else if (stageMap[i] > 0 && (normalY[i] >= 0.24 || isElevatedPathRole)) {
          const leftActive =
            x > 1 &&
            foreground[i - 1] &&
            !foreground[i - 1 - width] &&
            stageMap[i - 1] > 0 &&
            (!phaseMask || phaseMask[i - 1]);
          const rightActive =
            x < width - 2 &&
            foreground[i + 1] &&
            !foreground[i + 1 - width] &&
            stageMap[i + 1] > 0 &&
            (!phaseMask || phaseMask[i + 1]);
          const belowSnow = foreground[i + width] && stageMap[i + width] > 0;
          if (leftActive && rightActive && belowSnow) {
            const supportRank = continuousRank[i] || 120;
            const capRank = Math.min(254, Math.max(supportRank, Math.max(48, supportRank + 14)));
            extrudeKind[aboveIdx] = ExtrudeKind.ExtrudedCap;
            extrudeStage[aboveIdx] = rankToStage(capRank);
            extrudeRank[aboveIdx] = capRank;
            extrudeTone[aboveIdx] = 4;
          }
        }
      }
    }

    // Pass 2: Close 1px lateral dark outlines strictly around lifted TOP outline cap pixels
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (!foreground[i] || foreground[i - width] || stageMap[i] === 0 || thinOutline[i] !== 1) continue;
        if (isElevatedPathRole && !elevatedPathMask![i]) continue;
        const baseLifted = continuousRank[i] || 165;
        const sideRank = Math.min(254, Math.max(baseLifted, baseLifted + 8));
        for (const nb of [i - 1, i + 1, i - width]) {
          if (!foreground[nb] && allowDest(nb) && extrudeKind[nb] === ExtrudeKind.None) {
            extrudeKind[nb] = ExtrudeKind.LiftedOutline;
            extrudeStage[nb] = stageMap[i];
            extrudeRank[nb] = sideRank;
          }
        }
      }
    }
  }

  // Pass 3: Downward Overhang Filaments & Tapered Drips (`MK_Drip` micro-operator)
  if (enableOverhangs) {
    const prob = role === LayerRole.Prop ? 0.16 : isElevatedPathRole ? 0.22 : 0.09;
    for (let y = 2; y < height - 4; y++) {
      const row = y * width;
      for (let x = 1; x < width - 2; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        if (isElevatedPathRole && !elevatedPathMask![i]) continue;
        if (stageMap[i] > 0 && thinOutline[i] && foreground[i - width]) continue;
        const isBottomOverhang =
          !foreground[i + width] && (normalY[i] < -0.25 || isElevatedPathRole);
        if (!isBottomOverhang) continue;
        let hasDepositAbove = stageMap[i] > 0;
        let supportRank = stageMap[i] > 0 ? continuousRank[i] : 0;
        for (let up = 1; up <= 8 && !hasDepositAbove && y - up >= 0; up++) {
          const ui = (y - up) * width + x;
          if (!foreground[ui]) break;
          if (stageMap[ui] > 0) {
            hasDepositAbove = true;
            supportRank = continuousRank[ui];
          }
        }
        if (hasDepositAbove && x % 3 === 0 && hashU(x, y, salt + 107) < prob) {
          const baseRank = Math.max(supportRank, Math.max(72, Math.min(220, supportRank || 110)));
          const length = 1 + Math.floor(hashU(x, y, salt + 109) * 3);
          let rootEmitted = false;
          for (let dy = 1; dy <= length; dy++) {
            const ty = y + dy;
            if (ty >= height || foreground[ty * width + x]) break;
            const ti = ty * width + x;
            if (!allowDest(ti)) break;
            if (extrudeKind[ti] === ExtrudeKind.None) {
              const dripRank = Math.min(254, Math.max(baseRank, baseRank + dy * 18));
              extrudeKind[ti] = ExtrudeKind.OverhangFilament;
              extrudeStage[ti] = rankToStage(dripRank);
              extrudeRank[ti] = dripRank;
              extrudeTone[ti] = dy === length ? 4 : 3;
              if (dy === 1) rootEmitted = true;
            }
          }
          if (
            rootEmitted &&
            enableTaperedDrips &&
            length >= 2 &&
            foreground[i + 1] &&
            !foreground[i + 1 + width]
          ) {
            const rootSideIdx = (y + 1) * width + (x + 1);
            if (allowDest(rootSideIdx) && extrudeKind[rootSideIdx] === ExtrudeKind.None) {
              const sideRank = Math.min(254, Math.max(baseRank, baseRank + 28));
              extrudeKind[rootSideIdx] = ExtrudeKind.OverhangFilament;
              extrudeStage[rootSideIdx] = rankToStage(sideRank);
              extrudeRank[rootSideIdx] = sideRank;
              extrudeTone[rootSideIdx] = 2;
            }
          }
        }
      }
    }
  }

  // Pass 4: Upward Pixel Surface Tufts (`MK_Grass` micro-operator for lush moss / overgrowth tufts)
  if (enableSurfaceTufts) {
    for (let y = 2; y < height - 2; y++) {
      const row = y * width;
      for (let x = 2; x < width - 2; x++) {
        const i = row + x;
        if (!foreground[i] || foreground[i - width]) continue;
        if (phaseMask && !phaseMask[i]) continue;
        const hasSelf = stageMap[i] > 0;
        const hasBelow = !hasSelf && y + 1 < height && foreground[i + width] && stageMap[i + width] > 0;
        if ((!hasSelf && !hasBelow) || normalY[i] < 0.25) continue;
        const baseRank = hasSelf ? continuousRank[i] : continuousRank[i + width];
        const h = hashU(x, y, salt + 211);
        if (x % 3 === 1 && h < 0.16) {
          const above1 = i - width;
          if (!foreground[above1] && allowDest(above1)) {
            const tuftRank = Math.max(88, Math.min(238, (baseRank || 130) + 16));
            extrudeKind[above1] = ExtrudeKind.SurfaceTuft;
            extrudeStage[above1] = rankToStage(tuftRank);
            extrudeRank[above1] = tuftRank;
            extrudeTone[above1] = 3;
            if (h < 0.065 && y >= 3) {
              const tipDx = (x & 1) === 0 ? 1 : -1;
              const sideBlade = above1 + tipDx;
              if (!foreground[sideBlade] && allowDest(sideBlade) && extrudeKind[sideBlade] === ExtrudeKind.None) {
                const bladeRank = Math.min(248, tuftRank + 18);
                extrudeKind[sideBlade] = ExtrudeKind.SurfaceTuft;
                extrudeStage[sideBlade] = rankToStage(bladeRank);
                extrudeRank[sideBlade] = bladeRank;
                extrudeTone[sideBlade] = 4;
              }
            }
          }
        }
      }
    }
  }

  return { extrudeKind, extrudeStage, extrudeRank, extrudeTone };
}

/**
 * General Algorithmic Anti-Straight-Cut / Organic Frontier Perturbation Pass:
 * Scans interior horizontal and vertical phase-boundary runs on smooth, non-outline artwork regions
 * (where the underlying pixel art has NO real painted seam or outline). Whenever an artificial
 * axis-aligned run reaches `minRunLen` pixels (>= 6px), applies a deterministic 1-2px organic wave
 * displacement along the boundary normal so hard geometric cutoffs never leave ruler-straight edges.
 */
export function perturbArtificialStraightCuts(
  layer: LayerGBuffer25D,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  salt: number,
  minRunLen = 6,
  incidentOcclusion?: Float32Array,
): void {
  const { width, height, foreground, thinOutline, pixels, phaseMask } = layer;
  const data = pixels.data;

  const isSmoothPair = (a: number, b: number): boolean => {
    if (!foreground[a] || !foreground[b] || thinOutline[a] || thinOutline[b]) return false;
    // Never treat an explicit caller-declared `phaseMask` boundary as an artificial straight cut!
    if (phaseMask && (!phaseMask[a] || !phaseMask[b])) return false;
    // Never smudge across a physical incident-occlusion shadow boundary!
    if (incidentOcclusion && (incidentOcclusion[a] >= 0.5) !== (incidentOcclusion[b] >= 0.5)) {
      return false;
    }
    const atA = a * 4;
    const atB = b * 4;
    const diff =
      Math.abs(data[atA] - data[atB]) +
      Math.abs(data[atA + 1] - data[atB + 1]) +
      Math.abs(data[atA + 2] - data[atB + 2]);
    return diff < 48;
  };

  // Perturb artificial axis-aligned iso-contours across ALL progress quantiles (not just one hardcoded rank!)
  // so dragging the progress slider anywhere from 25% to 100% never reveals ruler-straight interior cuts.
  const QUANTILE_THRESHOLDS = [82, 136, 192, 232];
  for (let qi = 0; qi < QUANTILE_THRESHOLDS.length; qi++) {
    const threshold = QUANTILE_THRESHOLDS[qi];
    const origStage = new Uint8Array(stageMap);
    const origRank = new Uint8Array(continuousRank);
    const origTone = new Uint8Array(toneMap);

    const isAct = (idx: number): boolean => origStage[idx] > 0 && origRank[idx] <= threshold;

    const applyShift = (actIdx: number, inactIdx: number, delta: number): void => {
      if (delta > 0) {
        if (phaseMask && !phaseMask[inactIdx]) return;
        if (incidentOcclusion && incidentOcclusion[inactIdx] >= 0.5) return;
        if (
          layer.role !== LayerRole.Ground &&
          layer.role !== LayerRole.Path &&
          layer.normalY[inactIdx] < -0.10
        ) {
          return;
        }
        // Push active phase 1px outward across the smooth interior boundary
        if (origStage[inactIdx] === 0) {
          stageMap[inactIdx] = origStage[actIdx];
          toneMap[inactIdx] = Math.max(2, origTone[actIdx] - 1);
        }
        continuousRank[inactIdx] = Math.min(
          continuousRank[inactIdx] || 255,
          Math.min(threshold, origRank[actIdx] + 6),
        );
      } else if (delta < 0) {
        // Pull active phase 1px inward so the straight line scallops organically at this quantile
        if (origStage[inactIdx] === 0 && threshold >= 220) {
          stageMap[actIdx] = 0;
          continuousRank[actIdx] = 255;
        } else {
          continuousRank[actIdx] = Math.max(origRank[actIdx], Math.min(254, threshold + 10));
        }
      }
    };

    const qSalt = salt + qi * 37;

    // Pass 1: Horizontal interior straight runs (between row y and y + 1)
    for (let y = 1; y < height - 2; y++) {
      let run = 0;
      let runStart = 1;
      let runDir = 0;

      const flushH = (endX: number) => {
        if (run < minRunLen) return;
        for (let rx = runStart; rx <= endX; rx++) {
          const wv =
            Math.sin(rx * 0.52 + y * 0.23 + qSalt * 1.3) * 1.05 +
            (hashU(rx >> 1, y >> 1, 911 + qSalt) - 0.5) * 0.85;
          const delta = wv > 0.42 ? 1 : wv < -0.42 ? -1 : 0;
          if (delta === 0) continue;
          const topIdx = y * width + rx;
          const botIdx = (y + 1) * width + rx;
          if (runDir > 0) {
            applyShift(topIdx, botIdx, delta);
          } else {
            applyShift(botIdx, topIdx, delta);
          }
        }
      };

      for (let x = 1; x < width - 1; x++) {
        const a = y * width + x;
        const b = (y + 1) * width + x;
        const aa = isAct(a);
        const ab = isAct(b);
        const edge = aa !== ab && isSmoothPair(a, b) ? (aa ? 1 : -1) : 0;
        if (edge !== 0 && edge === runDir) {
          run++;
        } else {
          flushH(x - 1);
          runDir = edge;
          run = edge !== 0 ? 1 : 0;
          runStart = x;
        }
      }
      flushH(width - 2);
    }

    // Pass 2: Vertical interior straight runs (between col x and x + 1)
    for (let x = 1; x < width - 2; x++) {
      let run = 0;
      let runStart = 1;
      let runDir = 0;

      const flushV = (endY: number) => {
        if (run < minRunLen) return;
        for (let ry = runStart; ry <= endY; ry++) {
          const wv =
            Math.sin(ry * 0.52 + x * 0.23 + qSalt * 1.7) * 1.05 +
            (hashU(x >> 1, ry >> 1, 929 + qSalt) - 0.5) * 0.85;
          const delta = wv > 0.42 ? 1 : wv < -0.42 ? -1 : 0;
          if (delta === 0) continue;
          const leftIdx = ry * width + x;
          const rightIdx = ry * width + (x + 1);
          if (runDir > 0) {
            applyShift(leftIdx, rightIdx, delta);
          } else {
            applyShift(rightIdx, leftIdx, delta);
          }
        }
      };

      for (let y = 1; y < height - 1; y++) {
        const a = y * width + x;
        const b = y * width + (x + 1);
        const aa = isAct(a);
        const ab = isAct(b);
        const edge = aa !== ab && isSmoothPair(a, b) ? (aa ? 1 : -1) : 0;
        if (edge !== 0 && edge === runDir) {
          run++;
        } else {
          flushV(y - 1);
          runDir = edge;
          run = edge !== 0 ? 1 : 0;
          runStart = y;
        }
      }
      flushV(height - 2);
    }
  }
}
