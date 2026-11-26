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
  const { width, height, foreground, thinOutline, normalX, normalY, curvature, collisionLedge } =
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
      if (foreground[i] && stageMap[i] === 0 && !thinOutline[i]) {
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
  } = {},
): {
  extrudeKind: Uint8Array;
  extrudeStage: Uint8Array;
  extrudeTone: Uint8Array;
} {
  const { width, height, foreground, thinOutline, normalY, role } = layer;
  const count = width * height;
  const extrudeKind = new Uint8Array(count);
  const extrudeStage = new Uint8Array(count);
  const extrudeTone = new Uint8Array(count);

  if (role === LayerRole.Ground || role === LayerRole.Water || role === LayerRole.Path) {
    return { extrudeKind, extrudeStage, extrudeTone };
  }

  const enableOutlineLift = options.enableOutlineLift ?? true;
  const enableTaperedDrips = options.enableTaperedDrips ?? false;
  const enableSurfaceTufts = options.enableSurfaceTufts ?? false;

  if (enableOutlineLift) {
    // Pass 1: Lift top thin outline pixels into the cap and place a lifted outline above them
    for (let y = 1; y < height - 2; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (!foreground[i]) continue;

        const isTopBoundary = !foreground[i - width];
        if (!isTopBoundary) continue;

        const belowIdx = i + width;
        const capBelow = foreground[belowIdx] && stageMap[belowIdx] > 0;
        const capBelowLeft = x > 1 && foreground[belowIdx - 1] && stageMap[belowIdx - 1] > 0;
        const capBelowRight = x < width - 2 && foreground[belowIdx + 1] && stageMap[belowIdx + 1] > 0;
        // Only lift the top thin dark outline into snow at Stage 3 when at least 2 adjacent horizontal pixels
        // below it form a continuous cap (never creating jagged 1px black warts at Stage 1 or Stage 2!)
        if (!capBelow || (!capBelowLeft && !capBelowRight)) continue;

        const liftedStage = 3;
        if (thinOutline[i]) {
          stageMap[i] = liftedStage;
          toneMap[i] = 4;
          continuousRank[i] = 165;
        }
        const aboveIdx = i - width;
        if (!foreground[aboveIdx]) {
          extrudeKind[aboveIdx] = ExtrudeKind.LiftedOutline;
          extrudeStage[aboveIdx] = liftedStage;
        }
      }
    }

    // Pass 2: Close 1px lateral dark outlines around any newly exposed top cap pixels
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        if (!foreground[i] || stageMap[i] === 0 || !thinOutline[i]) continue;
        for (const nb of [i - 1, i + 1, i - width]) {
          if (!foreground[nb] && extrudeKind[nb] === ExtrudeKind.None) {
            extrudeKind[nb] = ExtrudeKind.LiftedOutline;
            extrudeStage[nb] = stageMap[i];
          }
        }
      }
    }
  }

  // Pass 3: Downward Overhang Filaments & Tapered Drips (`MK_Drip` micro-operator)
  if (enableOverhangs) {
    const prob = role === LayerRole.Prop ? 0.16 : 0.09;
    for (let y = 2; y < height - 4; y++) {
      const row = y * width;
      for (let x = 1; x < width - 2; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        const isBottomOverhang = !foreground[i + width] && normalY[i] < -0.25;
        if (isBottomOverhang && x % 3 === 0 && hashU(x, y, salt + 107) < prob) {
          const length = 1 + Math.floor(hashU(x, y, salt + 109) * 3);
          for (let dy = 1; dy <= length; dy++) {
            const ty = y + dy;
            if (ty >= height || foreground[ty * width + x]) break;
            const ti = ty * width + x;
            if (extrudeKind[ti] === ExtrudeKind.None) {
              extrudeKind[ti] = ExtrudeKind.OverhangFilament;
              extrudeStage[ti] = dy === 1 ? 2 : 3;
              extrudeTone[ti] = dy === length ? 4 : 3;
            }
          }
          // `MK_Drip` 2px-to-1px root taper on longer icicles / moss tendrils
          if (
            enableTaperedDrips &&
            length >= 2 &&
            foreground[i + 1] &&
            !foreground[i + 1 + width]
          ) {
            const rootSideIdx = (y + 1) * width + (x + 1);
            if (extrudeKind[rootSideIdx] === ExtrudeKind.None) {
              extrudeKind[rootSideIdx] = ExtrudeKind.OverhangFilament;
              extrudeStage[rootSideIdx] = 3;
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
        const hasColonizedBase =
          stageMap[i] > 0 || (y + 1 < height && foreground[i + width] && stageMap[i + width] > 0);
        if (!hasColonizedBase || normalY[i] < 0.25) continue;
        const h = hashU(x, y, salt + 211);
        if (x % 3 === 1 && h < 0.16) {
          const above1 = i - width;
          if (!foreground[above1]) {
            extrudeKind[above1] = ExtrudeKind.SurfaceTuft;
            extrudeStage[above1] = 3;
            extrudeTone[above1] = 3;
            // Occasional 2px V-tuft or blade tip (`sh_mk_grass_grow.fsh`)
            if (h < 0.065 && y >= 3) {
              const tipDx = (x & 1) === 0 ? 1 : -1;
              const sideBlade = above1 + tipDx;
              if (!foreground[sideBlade] && extrudeKind[sideBlade] === ExtrudeKind.None) {
                extrudeKind[sideBlade] = ExtrudeKind.SurfaceTuft;
                extrudeStage[sideBlade] = 4;
                extrudeTone[sideBlade] = 4;
              }
            }
          }
        }
      }
    }
  }

  return { extrudeKind, extrudeStage, extrudeTone };
}
