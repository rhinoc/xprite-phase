import { clamp, UINT8_MAX } from "@xprite/lighter";
import { hashU, smoothValueNoise2D } from "../base/hash.js";
import { oklabToRgb, rgbToOklab } from "../base/oklab-math.js";
import {
  ExtrudeKind,
  GroundPhaseMode,
  LayerRole,
  ParticleKind,
  PropPhaseMode,
  WaterPhaseMode,
  type LayerGBuffer25D,
  type LayerPhaseBake,
  type PhaseEvaluateOptions,
  type PixelBuffer,
  type Rgba,
  type ScenePhaseBake,
} from "../base/types.js";
import {
  createParticlePool,
  evaluateCollidingParticles,
  type EvaluatedParticle,
} from "../dynamics/colliding-particles.js";
import { createOklabPaletteLut } from "./oklab.js";

interface CachedFrameResources {
  readonly pool: ReturnType<typeof createParticlePool>;
  lutKey: string;
  lut: ReturnType<typeof createOklabPaletteLut> | null;
  gradedLayers: Int32Array[] | null;
}

const sceneEvalCache = new WeakMap<ScenePhaseBake, CachedFrameResources>();

function getOrCreateFrameResources(
  scene: ScenePhaseBake,
  coolAmount: number,
  preservePalette: boolean,
  hasAnyPhase: boolean,
): CachedFrameResources {
  const { width, height, layers, preset, coupling, layeredCoupling } = scene;
  const count = width * height;
  let res = sceneEvalCache.get(scene);
  if (!res) {
    res = {
      pool: createParticlePool(
        width,
        height,
        layers.map((l) => l.zIndex),
      ),
      lutKey: "",
      lut: null,
      gradedLayers: null,
    };
    sceneEvalCache.set(scene, res);
  }

  const quantCoolInt = Math.round(coolAmount * 200);
  const quantCool = quantCoolInt / 200;
  const key = `${preset.id}|${quantCoolInt}|${preservePalette ? 1 : 0}|${hasAnyPhase ? 1 : 0}|${layeredCoupling ? 1 : 0}`;
  if (res.lutKey !== key || !res.lut || !res.gradedLayers) {
    const lut = createOklabPaletteLut(
      layers,
      preset.baseOklabShift,
      quantCool,
      preset.torchColor,
    );
    // In foliar-senescence presets (e.g. AutumnGolden), `baseOklabShift` drives strong seasonal
    // vegetation/grass yellowing on Ground/Canopy; non-foliar Prop layers (buildings, props,
    // characters) should only receive subtle ambient daylight warmth rather than turning golden.
    const isFoliarSenescence =
      preset.operators?.propMode === PropPhaseMode.FoliarSenescence;
    const propAmbientLut = isFoliarSenescence
      ? createOklabPaletteLut(
          layers,
          preset.baseOklabShift,
          quantCool * 0.16,
          preset.torchColor,
        )
      : lut;
    const gradedLayers = layers.map((layer) => {
      const arr = new Int32Array(count);
      const d = layer.pixels.data;
      const fg = layer.foreground;
      const pm = layer.phaseMask;
      const applyAo =
        layeredCoupling && layer.role === LayerRole.Ground && hasAnyPhase && quantCool > 0;
      // Declaratively preserve liquid turquoise water color on Water layers when `preserveWaterBaseHue` is enabled
      const skipBaseHueShift =
        layer.role === LayerRole.Water &&
        Boolean(preset.operators?.preserveWaterBaseHue);
      const layerLut =
        isFoliarSenescence && layer.role === LayerRole.Prop ? propAmbientLut : lut;
      const contactAo = coupling.contactAo;
      for (let i = 0; i < count; i++) {
        if (!fg[i]) continue;
        const at = i * 4;
        const r = d[at];
        const g = d[at + 1];
        const b = d[at + 2];
        const maskedOut = pm !== undefined && pm[i] === 0;
        let packed =
          !hasAnyPhase || !preservePalette || skipBaseHueShift || maskedOut
            ? (r << 16) | (g << 8) | b
            : layerLut.gradeBase(r, g, b);
        if (applyAo && !maskedOut && contactAo[i] > 0) {
          const ao = 1.0 - contactAo[i] * 0.55 * quantCool;
          const ar = Math.round(((packed >>> 16) & UINT8_MAX) * ao);
          const ag = Math.round(((packed >>> 8) & UINT8_MAX) * ao);
          const ab = Math.round((packed & UINT8_MAX) * ao);
          packed = (ar << 16) | (ag << 8) | ab;
        }
        arr[i] = packed;
      }
      return arr;
    });
    res.lutKey = key;
    res.lut = lut;
    res.gradedLayers = gradedLayers;
  }
  return res;
}

/**
 * Evaluate a baked 2.5D layered phase scene at any discrete stage, front progress, timestamp,
 * and interactive thermal point-light configuration, returning a straight-alpha RGBA PixelBuffer.
 */
export function evaluateSceneFrame(
  scene: ScenePhaseBake,
  options: PhaseEvaluateOptions = {},
): PixelBuffer {
  const { width, height, preset, layers, coupling, bakes } = scene;
  const count = width * height;
  const rawStage = clamp(options.stage ?? 3, 0, 4);
  const stage = Math.round(rawStage);
  const accumProgress = rawStage / 4.0;
  const frontProgress = clamp(options.frontProgress ?? 0.78, 0, 1);
  const time = options.time ?? 0;
  const preservePalette = options.preservePalette ?? true;
  const enableParticles = options.particles ?? true;
  const thermalSources = options.thermalSources ?? [];

  const outData = new Uint8ClampedArray(count * 4);
  const compNx = new Float32Array(count);
  const compNy = new Float32Array(count);
  const compNz = new Float32Array(count).fill(1);
  const compPackedRgb = new Int32Array(count).fill(-1);

  const hasAnyPhase = rawStage > 0 || frontProgress > 0;
  const frameRes = getOrCreateFrameResources(
    scene,
    accumProgress,
    preservePalette,
    hasAnyPhase,
  );
  const lut = frameRes.lut!;
  const gradedLayers = frameRes.gradedLayers!;

  const particles: EvaluatedParticle[] =
    enableParticles && preset.particleKind !== ParticleKind.None
      ? evaluateCollidingParticles(
          frameRes.pool,
          scene,
          time,
          options.loopDuration,
        )
      : [];

  const packRgb = (c: Rgba) => (c[0] << 16) | (c[1] << 8) | c[2];

  // Precompute localized thermal suppression only within each thermal source's bounding box!
  const meltStagesAt = new Uint8Array(count);
  const meltFreezeAt = new Float32Array(count);
  for (const src of thermalSources) {
    const mRad = src.meltRadius ?? 0;
    if (mRad <= 0) continue;
    const ext = Math.ceil(mRad + 2);
    const x0 = Math.max(0, Math.floor(src.x - ext));
    const x1 = Math.min(width - 1, Math.ceil(src.x + ext));
    const y0 = Math.max(0, Math.floor(src.y - ext));
    const y1 = Math.min(height - 1, Math.ceil(src.y + ext));
    for (let y = y0; y <= y1; y++) {
      const row = y * width;
      const dy = y - src.y;
      for (let x = x0; x <= x1; x++) {
        const dx = x - src.x;
        const dist = Math.sqrt(dx * dx + dy * dy) + (hashU(x, y, 123) - 0.5) * 3.2;
        if (dist < mRad) {
          const idx = row + x;
          const ratio = 1.0 - dist / mRad;
          const ms = Math.ceil(ratio * 4.0);
          if (ms > meltStagesAt[idx]) meltStagesAt[idx] = ms;
          const mf = ratio * 0.8;
          if (mf > meltFreezeAt[idx]) meltFreezeAt[idx] = mf;
        }
      }
    }
  }

  const ops = preset.operators ?? {};
  const groundMode = ops.groundMode ?? GroundPhaseMode.CryoBlanket;
  const propMode = ops.propMode ?? PropPhaseMode.TopBlanket;
  const waterMode = ops.waterMode ?? WaterPhaseMode.StefanFreeze;

  function writeExtrudePixel(
    layer: LayerGBuffer25D,
    bake: LayerPhaseBake,
    idx: number,
  ): void {
    const meltRatio = meltFreezeAt[idx];
    const effectiveStage = Math.max(0, stage - meltStagesAt[idx]);
    const effectiveAccum = Math.max(0, accumProgress - meltRatio * 1.15);
    const extKind = bake.extrudeKind[idx];
    const extRank = bake.extrudeRank[idx];
    const activeByRank =
      extRank > 0
        ? effectiveAccum >= extRank / 254.0 && effectiveAccum > 0.001
        : bake.extrudeStage[idx] <= effectiveStage;
    if (!scene.layeredCoupling || extKind === ExtrudeKind.None || !activeByRank) {
      return;
    }
    let col: Rgba;
    if (extKind === ExtrudeKind.LiftedOutline) {
      col = layer.dominantOutlineColor;
    } else if (extKind === ExtrudeKind.OverhangFilament) {
      // Pixel Composer `MK_Drip` (`sh_mk_drip_round.fsh`): glistening droplet highlight at tip (`extrudeTone === 4`)
      if (ops.enableTaperedDrips && bake.extrudeTone[idx] === 4) {
        const oc = preset.overhangColor;
        const rc = preset.rimColor;
        col = [
          Math.round(oc[0] * 0.72 + rc[0] * 0.28),
          Math.round(oc[1] * 0.72 + rc[1] * 0.28),
          Math.round(oc[2] * 0.72 + rc[2] * 0.28),
          255,
        ];
      } else {
        col = preset.overhangColor;
      }
    } else {
      col = preset.overlayRamp[bake.extrudeTone[idx]];
    }
    const at = idx * 4;
    outData[at] = col[0];
    outData[at + 1] = col[1];
    outData[at + 2] = col[2];
    outData[at + 3] = UINT8_MAX;
    compPackedRgb[idx] = packRgb(col);
    compNx[idx] = 0;
    compNy[idx] = extKind === ExtrudeKind.OverhangFilament ? -0.3 : 0.65;
    compNz[idx] = 0.75;
  }

  function writeForegroundPixel(
    layer: LayerGBuffer25D,
    gradedBase: Int32Array,
    bake: LayerPhaseBake,
    idx: number,
  ): void {
    const meltRatio = meltFreezeAt[idx]; // 0..0.8 inside thermal source radius
    const effectiveStage = Math.max(0, stage - meltStagesAt[idx]);
    const effectiveAccum = Math.max(0, accumProgress - meltRatio * 1.15);
    const effectiveFront = Math.max(0, frontProgress - meltRatio);

    const st = bake.stageMap[idx];
    const rankNorm = bake.continuousRank[idx] / 254.0;
    const isGroundOrPath =
      layer.role === LayerRole.Ground || layer.role === LayerRole.Path;

    // Peripheral Silhouette Ash-Crumble Erosion on 2.5D Objects (Prop, Canopy, WaterProp) AND Over-Water Wooden Bridges!
    // (Pirk et al. 2017 SIGGRAPH Asia + Pixel Composer `sh_erode.fsh` Diamond Kernel & `sh_mk_fracture.fsh` Staggered Brick Cells):
    // As the pyrolysis flame front sweeps through a tree, bridge, or structure, it progressively fractures and
    // dissolves inward into glowing detached ember sparks and drifting ash so 100% progress truly consumes objects!
    const isElevatedPath =
      Boolean(ops.erodeElevatedPaths) &&
      layer.role === LayerRole.Path &&
      (bake.elevatedPathMask ? bake.elevatedPathMask[idx] === 1 : coupling.groundMask[idx] === 0);
    const isDissolvableLayer =
      (!isGroundOrPath && layer.role !== LayerRole.Water && layer.role !== LayerRole.Backdrop) ||
      isElevatedPath;
    const inPhaseMask = !layer.phaseMask || layer.phaseMask[idx] !== 0;
    if (
      inPhaseMask &&
      preset.erodeOnFinalStage &&
      isDissolvableLayer &&
      st > 0 &&
      bake.continuousRank[idx] < UINT8_MAX &&
      effectiveAccum > 0.05
    ) {
      const delta = effectiveAccum - rankNorm;
      const silDist = layer.silhouetteDistance[idx];
      const maxErodeDist = 1.5 + Math.max(0, delta - 0.05) * 44.0;
      if (delta > 0.055 && silDist <= maxErodeDist) {
        const x = idx % width;
        const y = (idx / width) | 0;
        // Pixel Composer `sh_mk_fracture.fsh` staggered brick cell + `sh_erode.fsh` diamond parity kernel
        const rowCell = y >> 1;
        const brickX = (x + (rowCell & 1) * 2) >> 1;
        const diamondParity = ((x + y) & 1) * 0.012;
        const cellH = hashU(brickX, rowCell, 709);
        const erodeThreshold = 0.055 + silDist * 0.015 + cellH * 0.055 + diamondParity;
        if (delta >= erodeThreshold) {
          // Leave glowing detached ember sparks along the crumbling ash frontier (`MK_Fracture` detach)
          if (delta < erodeThreshold + 0.030 && cellH < 0.34 && ((x + y) & 1) === 0) {
            const sparkCol = delta < erodeThreshold + 0.014 ? preset.rimColor : preset.overlayRamp[4];
            const dstAt = idx * 4;
            outData[dstAt] = sparkCol[0];
            outData[dstAt + 1] = sparkCol[1];
            outData[dstAt + 2] = sparkCol[2];
            outData[dstAt + 3] = UINT8_MAX;
            compPackedRgb[idx] = packRgb(sparkCol);
          }
          return;
        }
      }
    }

    let packed = gradedBase[idx];
    let overlayNormalKind: 0 | 1 | 2 = 0; // 0 = base surface, 1 = pillowed snow/sand/moss, 2 = flat frozen ice
    const isSynchronizedWavefront =
      waterMode === WaterPhaseMode.SynchronizedWavefront;

    if (inPhaseMask && layer.role === LayerRole.Water && !isSynchronizedWavefront) {
      const maxD = Math.max(1.0, coupling.maxShoreDistance);
      // - In DroughtRecession & ShorelineMat, shoreline recession / duckweed mat hugs the outer bank (up to ~40% of pond radius),
      //   keeping the center of the pond/lagoon as open liquid water!
      // - In MagmaCrust, expand frontScale (1.48x) so even wide ocean lagoons solidify into dark obsidian basalt crust + magma cracks!
      const frontScale =
        waterMode === WaterPhaseMode.DroughtRecession
          ? Math.min(18.0, maxD * 0.42)
          : waterMode === WaterPhaseMode.ShorelineMat
            ? Math.min(11.0, maxD * 0.36)
            : waterMode === WaterPhaseMode.MagmaCrust
              ? maxD * 1.48 + 4.0
              : maxD + 2.5;
      // Thermal inertia for `StefanFreeze`: water has much higher heat capacity & latent heat of fusion than
      // land/foliage, so open water stays liquid during early dusting (`0%..22%`) while grass is still green,
      // then nucleates delicate shore ice around `25%..45%` and closes smoothly into a solid lake by `100%`!
      const waterFrontProgress =
        waterMode === WaterPhaseMode.StefanFreeze
          ? Math.pow(Math.max(0, (effectiveFront - 0.22) / 0.78), 1.45)
          : effectiveFront;
      const front = waterFrontProgress * frontScale;
      const d = (bake.continuousRank[idx] / 240.0) * maxD;

      if (waterMode === WaterPhaseMode.RainRipples) {
        // Jensen et al. (1999) + Pixel Composer `Node_MK_Rain` Wet Reflective Night Water with 2.5D Perspective Oval Ripples!
        if (effectiveFront > 0.001) {
          const x = idx % width;
          const y = (idx / width) | 0;
          const curR = (packed >>> 16) & UINT8_MAX;
          const curG = (packed >>> 8) & UINT8_MAX;
          const curB = packed & UINT8_MAX;
          const baseWater = preset.waterRamp[1];
          // Ramp deep rainy night reflection smoothly from 0% at frontProgress=0 to 70% at full rain
          const wetTint = Math.min(1.0, effectiveFront * 2.5) * 0.70;
          let col: Rgba = [
            Math.round(curR * (1 - wetTint) + baseWater[0] * wetTint),
            Math.round(curG * (1 - wetTint) + baseWater[1] * wetTint),
            Math.round(curB * (1 - wetTint) + baseWater[2] * wetTint),
            255,
          ];
          if (effectiveFront > 0.05 && coupling.shoreDistance[idx] >= 2.0) {
            const cellSize = 18;
            const gx = (x / cellSize) | 0;
            const gy = (y / cellSize) | 0;
            const seed = hashU(gx, gy, 503);
            if (seed <= 0.32 + 0.45 * effectiveFront) {
              const rx = gx * cellSize + 5 + Math.floor(hashU(gx, gy, 509) * (cellSize - 10));
              const ry = gy * cellSize + 4 + Math.floor(hashU(gx, gy, 521) * (cellSize - 8));
              const dx = x - rx;
              const dy = y - ry;
              const phase = (time * 1.15 + seed * 3.7) % 1.0;
              // 3-stage 2.5D perspective-foreshortened pixel-art raindrop ripple (no 4x4 hollow cyan squares!)
              if (phase < 0.20) {
                // Stage 1: tiny 3-pixel impact splash crown
                if ((dx === 0 && dy === 0) || (Math.abs(dx) === 1 && dy === -1)) {
                  col = preset.waterRamp[4];
                }
              } else if (phase < 0.52) {
                // Stage 2: compact 5x3 horizontal oval ripple
                if ((Math.abs(dx) <= 1 && Math.abs(dy) === 1) || (Math.abs(dx) === 2 && dy === 0)) {
                  col = preset.waterRamp[3];
                }
              } else if (phase < 0.80) {
                // Stage 3: fading 7x3 outer horizontal water-sheen arcs
                if ((Math.abs(dx) === 3 && dy === 0) || (Math.abs(dx) <= 1 && Math.abs(dy) === 1)) {
                  const arcCol = preset.waterRamp[3];
                  col = [
                    Math.round(col[0] * 0.45 + arcCol[0] * 0.55),
                    Math.round(col[1] * 0.45 + arcCol[1] * 0.55),
                    Math.round(col[2] * 0.45 + arcCol[2] * 0.55),
                    255,
                  ];
                }
              }
            }
          }
          packed = packRgb(col);
        }
      } else if (st > 0 && waterFrontProgress > 0.001 && d < front) {
        const curR = (packed >>> 16) & UINT8_MAX;
        const curG = (packed >>> 8) & UINT8_MAX;
        const curB = packed & UINT8_MAX;
        const toneIdx = bake.toneMap[idx];
        let col: Rgba = preset.waterRamp[toneIdx];
        const upCol = preset.waterRamp[Math.min(4, toneIdx + 1)];

        const hasContinuousFrontRim =
          waterMode !== WaterPhaseMode.FloatingLitter;
        const rimWidth =
          waterMode === WaterPhaseMode.DroughtRecession ||
          waterMode === WaterPhaseMode.ShorelineMat
            ? 0.95
            : 1.15;
        const isFrontRim =
          hasContinuousFrontRim &&
          Math.abs(d - front) < rimWidth &&
          d > 0.9 &&
          waterFrontProgress < 0.97;
        if (isFrontRim) {
          col = preset.rimColor;
        } else if (waterMode === WaterPhaseMode.MagmaCrust) {
          // Solidifying obsidian lava crust broken by 3-tier incandescent magma fissures
          const isCrack =
            bake.crackMap[idx] > 0 &&
            (effectiveFront - 0.18) / 0.82 >= bake.crackMap[idx] / 250.0;
          if (isCrack) {
            col = bake.crackMap[idx] < 92 ? preset.waterRamp[4] : preset.waterRamp[1];
          } else {
            // Preserve original pixel-art water ripple relief inside the basalt crust & shoreline magma!
            const reliefAlpha = toneIdx === 3 ? 0.18 : 0.24;
            col = [
              Math.round(col[0] * (1 - reliefAlpha) + curR * reliefAlpha),
              Math.round(col[1] * (1 - reliefAlpha) + curG * reliefAlpha),
              Math.round(col[2] * (1 - reliefAlpha) + curB * reliefAlpha),
              255,
            ];
          }
        } else if (waterMode === WaterPhaseMode.DroughtRecession) {
          // Receding oasis beach with dark wet-sand capillary shoreline & desiccation cracks
          if (
            bake.crackMap[idx] > 0 &&
            (effectiveFront - 0.35) / 0.65 >= bake.crackMap[idx] / 250.0
          ) {
            col = preset.waterRamp[0];
          } else {
            col = [
              Math.round(col[0] * 0.82 + curR * 0.18),
              Math.round(col[1] * 0.82 + curG * 0.18),
              Math.round(col[2] * 0.82 + curB * 0.18),
              255,
            ];
          }
        } else if (hasContinuousFrontRim) {
          if (waterMode === WaterPhaseMode.StefanFreeze) {
            const isCrack =
              bake.crackMap[idx] > 0 &&
              waterFrontProgress >= 0.36 &&
              (waterFrontProgress - 0.36) / 0.64 >= bake.crackMap[idx] / 250.0;
            if (isCrack && toneIdx <= 2) {
              const crackCol = preset.waterRamp[0];
              col = [
                Math.round(col[0] * 0.42 + crackCol[0] * 0.58),
                Math.round(col[1] * 0.42 + crackCol[1] * 0.58),
                Math.round(col[2] * 0.42 + crackCol[2] * 0.58),
                255,
              ];
            } else if (bake.glareMap[idx] === 1 && toneIdx <= 2 && waterFrontProgress >= 0.22) {
              // Periodic diagonal anisotropic ice-glare sheen bands across open frozen blue ice!
              const glareAlpha = Math.min(0.46, 0.20 + 0.26 * waterFrontProgress);
              const glareCol = preset.waterRamp[4];
              col = [
                Math.round(col[0] * (1 - glareAlpha) + glareCol[0] * glareAlpha),
                Math.round(col[1] * (1 - glareAlpha) + glareCol[1] * glareAlpha),
                Math.round(col[2] * (1 - glareAlpha) + glareCol[2] * glareAlpha),
                255,
              ];
            }
            // Keep painted water ripples subtly visible through blue ice (`18%`), while letting spreading
            // shoreline/rock snow-creep (`toneIdx >= 3`) sit crisp and powdery on top (`8%` base)!
            const reliefAlpha = toneIdx >= 4 ? 0.06 : toneIdx === 3 ? 0.12 : 0.20;
            col = [
              Math.round(col[0] * (1 - reliefAlpha) + curR * reliefAlpha),
              Math.round(col[1] * (1 - reliefAlpha) + curG * reliefAlpha),
              Math.round(col[2] * (1 - reliefAlpha) + curB * reliefAlpha),
              255,
            ];
          } else {
            if (st > 0 && st <= Math.max(0, effectiveStage - 1)) {
              col = upCol;
            }
            // Preserve 20% of the artist's painted shoreline foam and depth ripples inside the water mat!
            col = [
              Math.round(col[0] * 0.80 + curR * 0.20),
              Math.round(col[1] * 0.80 + curG * 0.20),
              Math.round(col[2] * 0.80 + curB * 0.20),
              255,
            ];
          }
        }

        // Soft 2.4px shoreline & advancing-front transition blend so water never disconnects harshly from land or open water!
        const frontMargin = front - d;
        if (hasContinuousFrontRim && frontMargin < 2.2 && waterFrontProgress < 0.96) {
          const blendT = Math.max(0.25, Math.min(1.0, (frontMargin + 0.4) / 2.6));
          col = [
            Math.round(curR * (1 - blendT) + col[0] * blendT),
            Math.round(curG * (1 - blendT) + col[1] * blendT),
            Math.round(curB * (1 - blendT) + col[2] * blendT),
            255,
          ];
        }
        packed = packRgb(col);
        if (waterMode === WaterPhaseMode.StefanFreeze || waterMode === WaterPhaseMode.MagmaCrust) {
          overlayNormalKind = 2;
        }
      } else if (waterMode === WaterPhaseMode.DroughtRecession && effectiveFront > 0.01) {
        // Blown desert silt turns remaining open water progressively murky/turbid ochre-olive,
        // strongest near the receding sandy shoreline while preserving painted water wave highlights!
        const curR = (packed >>> 16) & UINT8_MAX;
        const curG = (packed >>> 8) & UINT8_MAX;
        const curB = packed & UINT8_MAX;
        const x = idx % width;
        const y = (idx / width) | 0;
        const shoreProx = Math.max(0, 1.0 - Math.max(0, d - front) / Math.max(8.0, maxD * 0.45));
        const siltStreak = 0.5 + 0.5 * Math.sin(x * 0.16 + y * 0.10 + time * 0.35);
        const turbidity = Math.min(
          0.86,
          effectiveFront * (0.64 + 0.24 * shoreProx + 0.08 * siltStreak),
        );
        // Turbid ochre-olive water target derived from sand waterRamp[0..1] + warm desert silt suspension
        const siltDark = preset.waterRamp[0];
        const siltMid = preset.waterRamp[1];
        const curLum = (0.299 * curR + 0.587 * curG + 0.114 * curB) / 255;
        const shade = 0.66 + 0.54 * curLum;
        const targetR = Math.min(255, Math.round((siltDark[0] * 0.38 + siltMid[0] * 0.62 + 6) * shade));
        const targetG = Math.min(255, Math.round((siltDark[1] * 0.38 + siltMid[1] * 0.62 + 8) * shade));
        const targetB = Math.min(255, Math.round((siltDark[2] * 0.55 + siltMid[2] * 0.45) * shade));
        packed = packRgb([
          Math.round(curR * (1 - turbidity) + targetR * turbidity),
          Math.round(curG * (1 - turbidity) + targetG * turbidity),
          Math.round(curB * (1 - turbidity) + targetB * turbidity),
          255,
        ]);
      } else if (waterMode === WaterPhaseMode.ShorelineMat && effectiveFront > 0.01) {
        // Stagnant mossy forest-pond tint: remaining open water progressively deepens into murky
        // dark teal-olive algae water, murkier near the moss-lined bank while keeping painted water depth!
        const curR = (packed >>> 16) & UINT8_MAX;
        const curG = (packed >>> 8) & UINT8_MAX;
        const curB = packed & UINT8_MAX;
        const x = idx % width;
        const y = (idx / width) | 0;
        const shoreProx = Math.max(0, 1.0 - Math.max(0, d - front) / Math.max(10.0, maxD * 0.50));
        const algaeDrift =
          0.5 +
          0.5 *
            Math.sin(x * 0.11 - y * 0.08 + Math.cos(x * 0.05 + y * 0.09) * 1.4 + time * 0.18);
        const murk = Math.min(
          0.84,
          effectiveFront * (0.58 + 0.24 * shoreProx + 0.08 * algaeDrift),
        );
        const pondDeep = preset.waterRamp[0];
        const pondMid = preset.waterRamp[1];
        const pondMoss = preset.waterRamp[2];
        const curLum = (0.299 * curR + 0.587 * curG + 0.114 * curB) / 255;
        const shade = 0.72 + 0.56 * curLum;
        const nearMix = 0.35 * shoreProx + 0.25 * algaeDrift;
        const targetR = Math.min(
          255,
          Math.round((pondDeep[0] * 0.45 + pondMid[0] * (0.55 - nearMix) + pondMoss[0] * nearMix) * shade),
        );
        const targetG = Math.min(
          255,
          Math.round((pondDeep[1] * 0.40 + pondMid[1] * (0.60 - nearMix) + pondMoss[1] * nearMix) * shade),
        );
        const targetB = Math.min(
          255,
          Math.round((pondDeep[2] * 0.45 + pondMid[2] * (0.55 - nearMix) + pondMoss[2] * nearMix) * shade),
        );
        packed = packRgb([
          Math.round(curR * (1 - murk) + targetR * murk),
          Math.round(curG * (1 - murk) + targetG * murk),
          Math.round(curB * (1 - murk) + targetB * murk),
          255,
        ]);
      }
    } else if (inPhaseMask && st > 0 && bake.continuousRank[idx] < UINT8_MAX && effectiveAccum > 0.001) {
      const isSyncWater = layer.role === LayerRole.Water && isSynchronizedWavefront;
      const isGroundOrSyncWater = isGroundOrPath || isSyncWater;
      const isPyrolysisMode = isGroundOrSyncWater
        ? groundMode === GroundPhaseMode.PyrolysisWavefront
        : propMode === PropPhaseMode.UpwardPyrolysis;
      const isPetrifyMode = isGroundOrSyncWater
        ? groundMode === GroundPhaseMode.GeodesicWavefront
        : propMode === PropPhaseMode.UpwardPetrify;
      const isCryoMode = isGroundOrPath
        ? groundMode === GroundPhaseMode.CryoBlanket
        : isSyncWater
          ? false
          : propMode === PropPhaseMode.TopBlanket;
      const isWetFilmMode = isGroundOrPath
        ? groundMode === GroundPhaseMode.PorousWetFilm
        : isSyncWater
          ? false
          : propMode === PropPhaseMode.FresnelWetSheen;
      const isMossMode = isGroundOrPath
        ? groundMode === GroundPhaseMode.BryophyteCarpet
        : isSyncWater
          ? false
          : propMode === PropPhaseMode.EpiphyticMoss;

      // Keep crisp hard pixel-art pillow contours on 2.5D Props/Canopies in CryoBlanket (zero 4x4 checkerboard
      // dither noise on small roof edges), while preserving soft powdery hoarfrost transitions on Ground/Path.
      const frostBandWidth =
        isPyrolysisMode
          ? 0.075
          : isGroundOrPath
            ? 0.078
            : 0;
      const delta = effectiveAccum - rankNorm;

      if (delta >= 0) {
        const rimThreshold =
          isPetrifyMode
            ? 0.018
            : isPyrolysisMode
              ? isGroundOrPath
                ? 0.015
                : 0.022
              : 0;
        const isAdvancingRim =
          rimThreshold > 0 &&
          delta < rimThreshold &&
          effectiveAccum < 0.96;

        let toneIdx = bake.toneMap[idx];
        if (
          isCryoMode &&
          isGroundOrPath &&
          delta < 0.13 &&
          toneIdx === 4
        ) {
          toneIdx = 3;
        }

        if (
          isCryoMode &&
          scene.layeredCoupling &&
          isGroundOrPath
        ) {
          // Soft pixel-art snow contact shadow (`Tone 2` cool lavender-blue) around tree trunks & wall bases,
          // avoiding harsh muddy `Tone 1` blotches beside dark roots!
          const ao = coupling.contactAo[idx] + coupling.shelter[idx] * 0.20;
          if (ao > 0.24) {
            toneIdx = Math.max(2, toneIdx - 1);
          }
        }

        let col = isAdvancingRim
          ? preset.rimColor
          : isGroundOrPath &&
              groundMode === GroundPhaseMode.TephraCaldera &&
              toneIdx === 4 &&
              bake.continuousRank[idx] <= 22
            ? preset.rimColor // White-hot yellow magma core inside Tone-4 molten orange fissure!
            : preset.overlayRamp[toneIdx];

        // Thin-to-thick powdery snow buildup on Ground/Path (`delta in [0, 0.085)` during transition):
        // gently blends early snow dusting over the underlying turf/stone so light snowfall reads as
        // natural frost-thickening rather than stark opaque cutouts, converging to 100% pure on-ramp snow at full winter!
        if (
          isCryoMode &&
          isGroundOrPath &&
          !isAdvancingRim &&
          effectiveAccum < 0.96 &&
          delta < 0.085
        ) {
          const curR = (packed >>> 16) & UINT8_MAX;
          const curG = (packed >>> 8) & UINT8_MAX;
          const curB = packed & UINT8_MAX;
          const snowAlpha = 0.66 + 0.34 * (delta / 0.085);
          col = [
            Math.round(curR * (1 - snowAlpha) + col[0] * snowAlpha),
            Math.round(curG * (1 - snowAlpha) + col[1] * snowAlpha),
            Math.round(curB * (1 - snowAlpha) + col[2] * snowAlpha),
            255,
          ];
        }

        // Pyrolysis 4-stage Blackbody Combustion & Charred Ash Gradient behind the advancing flame front:
        // - delta in [0, rimThreshold): White-hot / lemon-gold ignition core (`rimColor`)
        // - delta in [rimThreshold, orangeEnd): Blazing orange flame front (`overlayRamp[4]`)
        // - delta in [orangeEnd, crimsonEnd): Deep crimson-red smoldering embers (`overlayRamp[3]`)
        // - delta >= crimsonEnd: 3D carbonized charcoal & wood-ash relief (`overlayRamp[toneIdx]` blended with 24% base relief!)
        if (isPyrolysisMode && !isAdvancingRim) {
          const curR = (packed >>> 16) & UINT8_MAX;
          const curG = (packed >>> 8) & UINT8_MAX;
          const curB = packed & UINT8_MAX;
          const orangeEnd = isGroundOrPath ? 0.036 : 0.052;
          const crimsonEnd = isGroundOrPath ? 0.064 : 0.092;
          if (delta < orangeEnd) {
            const fc = preset.overlayRamp[4];
            col = [
              Math.round(fc[0] * 0.85 + curR * 0.15),
              Math.round(fc[1] * 0.85 + curG * 0.15),
              Math.round(fc[2] * 0.85 + curB * 0.15),
              255,
            ];
          } else if (delta < crimsonEnd) {
            const cc = preset.overlayRamp[3];
            col = [
              Math.round(cc[0] * 0.82 + curR * 0.18),
              Math.round(cc[1] * 0.82 + curG * 0.18),
              Math.round(cc[2] * 0.82 + curB * 0.18),
              255,
            ];
          } else {
            // Keep glowing crimson/orange smoldering ember coals (`toneIdx === 3`) visibly pulsing in charred
            // crevices & fracture veins behind the flame front (instead of cooling to flat stone-like grey!)
            const baseCol = preset.overlayRamp[toneIdx];
            if (toneIdx === 3) {
              const pulse = 0.72 + 0.28 * Math.sin(time * 3.8 + (idx % 97) * 0.35);
              col = [
                Math.min(255, Math.round(baseCol[0] * pulse + 22)),
                Math.min(255, Math.round(baseCol[1] * pulse * 1.15)),
                Math.min(255, Math.round(baseCol[2] * pulse)),
                255,
              ];
            } else {
              col = [
                Math.round(baseCol[0] * 0.90 + curR * 0.10),
                Math.round(baseCol[1] * 0.90 + curG * 0.10),
                Math.round(baseCol[2] * 0.90 + curB * 0.10),
                255,
              ];
            }
          }
        }

        // Translucent Fresnel micro-relief water film & wet specular gloss (`PorousWetFilm` / `FresnelWetSheen`)!
        if (isWetFilmMode) {
          const curR = (packed >>> 16) & UINT8_MAX;
          const curG = (packed >>> 8) & UINT8_MAX;
          const curB = packed & UINT8_MAX;
          if (isGroundOrPath) {
            if (toneIdx === 0) {
              // Wet darkened cliff base / crevice
              col = [
                Math.round(curR * 0.72),
                Math.round(curG * 0.74),
                Math.round(curB * 0.80),
                255,
              ];
            } else if (toneIdx >= 3) {
              // Translucent cool moonlight Fresnel sheen on raised cobblestone faces & wet grass ridges
              const sheenAlpha = toneIdx === 4 ? 0.38 : 0.24;
              col = [
                Math.round(curR * (1 - sheenAlpha) + col[0] * sheenAlpha),
                Math.round(curG * (1 - sheenAlpha) + col[1] * sheenAlpha),
                Math.round(curB * (1 - sheenAlpha) + col[2] * sheenAlpha),
                255,
              ];
            } else {
              // Borderless micro-relief water film in cobblestone grooves & turf hollows
              const skyWeight = toneIdx === 2 ? 0.42 : 0.26;
              const groundWeight = (1.0 - skyWeight) * 0.88;
              let pr = Math.round(curR * groundWeight + col[0] * skyWeight);
              let pg = Math.round(curG * groundWeight + col[1] * skyWeight);
              let pb = Math.round(curB * groundWeight + col[2] * skyWeight);
              if (st >= 3 && toneIdx === 2) {
                const x = idx % width;
                const y = (idx / width) | 0;
                const cellSize = 22;
                const gx = (x / cellSize) | 0;
                const gy = (y / cellSize) | 0;
                const seed = hashU(gx, gy, 607);
                if (seed < 0.45) {
                  const rx = gx * cellSize + 5 + Math.floor(hashU(gx, gy, 613) * (cellSize - 10));
                  const ry = gy * cellSize + 5 + Math.floor(hashU(gx, gy, 619) * (cellSize - 10));
                  const dx = x - rx;
                  const dy = y - ry;
                  const phase = (time * 0.6 + seed * 4.1) % 1.0;
                  if (
                    (phase < 0.22 && dx === 0 && dy === 0) ||
                    (phase >= 0.22 && phase < 0.56 && Math.abs(dx) <= 2 && Math.abs(dx) >= 1 && dy === 0)
                  ) {
                    const rCol = preset.overlayRamp[4];
                    pr = Math.round(pr * 0.42 + rCol[0] * 0.58);
                    pg = Math.round(pg * 0.42 + rCol[1] * 0.58);
                    pb = Math.round(pb * 0.42 + rCol[2] * 0.58);
                  }
                }
              }
              col = [pr, pg, pb, 255];
            }
          } else {
            // Prop & Canopy: translucent wet Fresnel specular sheen (Tone 3..4) or basal capillary damp (Tone 0)
            if (toneIdx <= 1) {
              col = [
                Math.round(curR * 0.72),
                Math.round(curG * 0.74),
                Math.round(curB * 0.80),
                255,
              ];
            } else {
              const sheenAlpha = toneIdx === 4 ? 0.48 : 0.34;
              col = [
                Math.round(curR * (1 - sheenAlpha) + col[0] * sheenAlpha),
                Math.round(curG * (1 - sheenAlpha) + col[1] * sheenAlpha),
                Math.round(curB * (1 - sheenAlpha) + col[2] * sheenAlpha),
                255,
              ];
            }
          }
        } else if (isMossMode) {
          // Blend velvet moss cushion with 20% of the underlying stone/wood/ground texture for cohesive integration!
          const curR = (packed >>> 16) & UINT8_MAX;
          const curG = (packed >>> 8) & UINT8_MAX;
          const curB = packed & UINT8_MAX;
          const mossWeight = delta < 0.08 ? 0.68 : 0.82;
          col = [
            Math.round(curR * (1 - mossWeight) + col[0] * mossWeight),
            Math.round(curG * (1 - mossWeight) + col[1] * mossWeight),
            Math.round(curB * (1 - mossWeight) + col[2] * mossWeight),
            255,
          ];
        }

        packed = packRgb(col);
        if (
          isCryoMode ||
          isMossMode ||
          (isGroundOrPath && groundMode === GroundPhaseMode.AeolianSand)
        ) {
          overlayNormalKind = 1;
        }
      } else if (
        delta >= -frostBandWidth &&
        (isCryoMode || isPyrolysisMode)
      ) {
        // Micro-Transition:
        // - CryoBlanket: Crystalline hoarfrost dusting band (`overlayRamp[2]`)
        // - PyrolysisWavefront / UpwardPyrolysis: Pre-ignition thermal char/scorch darkening ahead of the flame front!
        const curR = (packed >>> 16) & UINT8_MAX;
        const curG = (packed >>> 8) & UINT8_MAX;
        const curB = packed & UINT8_MAX;
        const bandT = (delta + frostBandWidth) / frostBandWidth; // 0 at outer edge -> 1 right at ignition front
        if (isPyrolysisMode) {
          // Pre-Char / Dehydration & Thermal Scorch Zone derived declaratively from `preset.overlayRamp[0]`
          const charTarget = preset.overlayRamp[0];
          const charStrength = bandT * bandT * 0.78;
          const fr = Math.round(curR * (1 - charStrength * 0.78) + charTarget[0] * charStrength * 0.45);
          const fg = Math.round(curG * (1 - charStrength * 0.86) + charTarget[1] * charStrength * 0.45);
          const fb = Math.round(curB * (1 - charStrength * 0.88) + charTarget[2] * charStrength * 0.45);
          packed = (fr << 16) | (fg << 8) | fb;
        } else {
          // Fine powdery hoarfrost / snow-crystal dusting (smoothly bridges bare turf into thin snow without vitiligo blobs!)
          const x = idx % width;
          const y = (idx / width) | 0;
          const clumpN = smoothValueNoise2D(x / 2.2, y / 2.0, 701);
          const grainN = hashU(x, y, 719);
          const organicThresh = 0.56 * clumpN + 0.44 * grainN;
          if (bandT * 0.96 > organicThresh) {
            const frostCol = preset.overlayRamp[bandT > 0.68 ? 3 : 2];
            const frostAlpha = 0.24 + bandT * 0.34;
            const fr = Math.round(curR * (1 - frostAlpha) + frostCol[0] * frostAlpha);
            const fg = Math.round(curG * (1 - frostAlpha) + frostCol[1] * frostAlpha);
            const fb = Math.round(curB * (1 - frostAlpha) + frostCol[2] * frostAlpha);
            packed = (fr << 16) | (fg << 8) | fb;
          }
        }
      }
    }

    const dstAt = idx * 4;
    const srcR = (packed >>> 16) & UINT8_MAX;
    const srcG = (packed >>> 8) & UINT8_MAX;
    const srcB = packed & UINT8_MAX;
    const srcA = layer.pixels.data[dstAt + 3];
    const dstA = outData[dstAt + 3];

    if (srcA >= UINT8_MAX || dstA === 0) {
      outData[dstAt] = srcR;
      outData[dstAt + 1] = srcG;
      outData[dstAt + 2] = srcB;
      outData[dstAt + 3] = srcA;
      compPackedRgb[idx] = packed;
    } else if (srcA > 0) {
      // Standard straight-alpha Porter-Duff source-over compositing (never punches transparent holes in opaque layers!)
      const sa = srcA / UINT8_MAX;
      const da = dstA / UINT8_MAX;
      const outA = sa + da * (1 - sa);
      const outR =
        dstA >= UINT8_MAX
          ? Math.round(srcR * sa + outData[dstAt] * (1 - sa))
          : Math.round((srcR * sa + outData[dstAt] * da * (1 - sa)) / outA);
      const outG =
        dstA >= UINT8_MAX
          ? Math.round(srcG * sa + outData[dstAt + 1] * (1 - sa))
          : Math.round((srcG * sa + outData[dstAt + 1] * da * (1 - sa)) / outA);
      const outB =
        dstA >= UINT8_MAX
          ? Math.round(srcB * sa + outData[dstAt + 2] * (1 - sa))
          : Math.round((srcB * sa + outData[dstAt + 2] * da * (1 - sa)) / outA);
      outData[dstAt] = outR;
      outData[dstAt + 1] = outG;
      outData[dstAt + 2] = outB;
      outData[dstAt + 3] = dstA >= UINT8_MAX ? UINT8_MAX : Math.round(outA * UINT8_MAX);
      compPackedRgb[idx] = (outR << 16) | (outG << 8) | outB;
    }
    // Update composite 2.5D normals cleanly: skip faint semi-transparent anti-aliased fringes over opaque bases,
    // flatten normals on frozen ice/crust, and softly pillow normals on thick snow/sand/moss deposits!
    if (srcA >= 64 || dstA < 128) {
      if (overlayNormalKind === 2) {
        compNx[idx] = 0;
        compNy[idx] = 0;
        compNz[idx] = 1;
      } else if (overlayNormalKind === 1) {
        const bx = layer.normalX[idx] * 0.55;
        const by = layer.normalY[idx] * 0.55 + 0.16;
        const bz = layer.normalZ[idx] * 0.55 + 0.42;
        const bLen = Math.hypot(bx, by, bz) || 1;
        compNx[idx] = bx / bLen;
        compNy[idx] = by / bLen;
        compNz[idx] = bz / bLen;
      } else {
        compNx[idx] = layer.normalX[idx];
        compNy[idx] = layer.normalY[idx];
        compNz[idx] = layer.normalZ[idx];
      }
    }
  }

  const blendParticleStraightAlpha = (pIdx: number, color: Rgba, alpha: number): void => {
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
  };

  const drawParticle = (pt: EvaluatedParticle): void => {
    if (preset.particleKind === ParticleKind.Rain) {
      if (pt.size === 2) {
        // Falling wind-angled raindrop streak tilted dynamically along `scene.windAngle` & `scene.windStrength`
        // (strictly vertical when calm `windStrength <= 1e-4`!)
        const effWind = scene.windStrength <= 1e-4 ? 0 : Math.min(1, scene.windStrength / 0.35);
        const rainTiltX =
          effWind <= 1e-4 ? 0 : Math.cos((scene.windAngle * Math.PI) / 180) * 0.65 * effWind;
        for (let s = 0; s < 5; s++) {
          const px = Math.round(pt.x + rainTiltX * s);
          const py = pt.y - s;
          if (px >= 0 && px < width && py >= 0 && py < height) {
            blendParticleStraightAlpha(py * width + px, pt.color, 0.52 - s * 0.08);
          }
        }
      } else {
        // Landed raindrop impact micro-splash crown (2 droplets lifted left/right)
        const splashOffsets = [
          [0, 0],
          [-1, -1],
          [1, -1],
        ] as const;
        for (const [ox, oy] of splashOffsets) {
          const px = pt.x + ox;
          const py = pt.y + oy;
          if (px >= 0 && px < width && py >= 0 && py < height) {
            blendParticleStraightAlpha(py * width + px, pt.color, oy === 0 ? 0.65 : 0.45);
          }
        }
      }
      return;
    }

    if (
      (preset.particleKind === ParticleKind.Sakura ||
        preset.particleKind === ParticleKind.AutumnLeaf) &&
      pt.size === 2
    ) {
      // Pixel Composer `Node_MK_Fall` (`node_mk_fall.gml`) tumbling 2px oriented petal/leaf doublet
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
  };

  // Composite layers in true ascending zIndex order and interleave 2.5D particles by exact Z interval
  // (`(-Infinity, firstZ)` before layer 0, `[curZ, nextZ)` between adjacent layers, `[lastZ, +Infinity)` on top).
  const layerOrder = layers
    .map((_, idx) => idx)
    .sort((a, b) => layers[a].zIndex - layers[b].zIndex || a - b);

  if (layerOrder.length === 0) {
    for (const pt of particles) drawParticle(pt);
  } else {
    const firstZ = layers[layerOrder[0]].zIndex;
    for (const pt of particles) {
      if (pt.zLayer < firstZ) drawParticle(pt);
    }

    for (let oi = 0; oi < layerOrder.length; oi++) {
      const li = layerOrder[oi];
      const layer = layers[li];
      const bake = bakes[li];
      const gradedBase = gradedLayers[li];

      if (layer.visible) {
        for (let i = 0; i < count; i++) {
          if (!layer.foreground[i]) {
            if (bake.extrudeKind[i] !== ExtrudeKind.None) {
              writeExtrudePixel(layer, bake, i);
            }
          } else {
            writeForegroundPixel(layer, gradedBase, bake, i);
          }
        }
      }

      const curZ = layer.zIndex;
      const nextZ = oi + 1 < layerOrder.length ? layers[layerOrder[oi + 1]].zIndex : Infinity;
      if (nextZ > curZ) {
        for (const pt of particles) {
          if (pt.zLayer >= curZ && pt.zLayer < nextZ) {
            drawParticle(pt);
          }
        }
      }
    }
  }

  // Apply 2.5D Normal-Mapped Point Lighting within each light source's bounding box via Quantized Oklab LUT
  const fireflyLights = particles.filter((p) => p.isLightSource);
  if (thermalSources.length > 0 || fireflyLights.length > 0) {
    const lightSignalAt = new Float32Array(count);
    const hasCustomLightColor = thermalSources.some((src) => src.color !== undefined);
    const lightSourceIdxAt = hasCustomLightColor ? new Int16Array(count).fill(-1) : null;

    for (let sIdx = 0; sIdx < thermalSources.length; sIdx++) {
      const src = thermalSources[sIdx];
      const lRad = src.lightRadius ?? 56;
      if (lRad <= 0) continue;
      const maxR = Math.ceil(lRad * 1.2);
      const maxRSq = maxR * maxR;
      const attenDenom = (lRad * 0.6) ** 2;
      const lz = src.z ?? 24.0;
      const lzSq = lz * lz;
      const intensity = src.intensity ?? 1.0;
      const x0 = Math.max(0, Math.floor(src.x - maxR));
      const x1 = Math.min(width - 1, Math.ceil(src.x + maxR));
      const y0 = Math.max(0, Math.floor(src.y - maxR));
      const y1 = Math.min(height - 1, Math.ceil(src.y + maxR));

      for (let y = y0; y <= y1; y++) {
        const row = y * width;
        const ly = y - src.y;
        for (let x = x0; x <= x1; x++) {
          const lx = src.x - x;
          const distSq = lx * lx + ly * ly;
          if (distSq >= maxRSq) continue;
          const i = row + x;
          if (compPackedRgb[i] < 0) continue;
          const len = Math.sqrt(distSq + lzSq);
          const ndotl = Math.max(
            0,
            (compNx[i] * lx + compNy[i] * ly + compNz[i] * lz) / len,
          );
          const sig = (ndotl / (1.0 + distSq / attenDenom)) * intensity;
          if (sig > lightSignalAt[i]) {
            lightSignalAt[i] = sig;
            if (lightSourceIdxAt) lightSourceIdxAt[i] = sIdx;
          }
        }
      }
    }

    for (const fl of fireflyLights) {
      // Subtle 4px local firefly glow halo (prevents 36px neon-green polka-dot circles across the map!)
      const lRad = 4;
      const maxRSq = lRad * lRad;
      const attenDenom = (lRad * 0.5) ** 2;
      const lz = 4.0;
      const lzSq = lz * lz;
      const x0 = Math.max(0, fl.x - lRad);
      const x1 = Math.min(width - 1, fl.x + lRad);
      const y0 = Math.max(0, fl.y - lRad);
      const y1 = Math.min(height - 1, fl.y + lRad);
      for (let y = y0; y <= y1; y++) {
        const row = y * width;
        const ly = y - fl.y;
        for (let x = x0; x <= x1; x++) {
          const lx = fl.x - x;
          const distSq = lx * lx + ly * ly;
          if (distSq >= maxRSq) continue;
          const i = row + x;
          if (compPackedRgb[i] < 0) continue;
          const len = Math.sqrt(distSq + lzSq);
          const ndotl = Math.max(
            0,
            (compNx[i] * lx + compNy[i] * ly + compNz[i] * lz) / len,
          );
          const sig = (ndotl / (1.0 + distSq / attenDenom)) * 0.36;
          if (sig > lightSignalAt[i]) {
            lightSignalAt[i] = sig;
            if (lightSourceIdxAt) lightSourceIdxAt[i] = -1;
          }
        }
      }
    }

    const customLightOklab = hasCustomLightColor
      ? thermalSources.map((src) =>
          src.color ? rgbToOklab(src.color[0], src.color[1], src.color[2]) : null,
        )
      : null;
    const bandGains = [0.16, 0.36, 0.62] as const;

    for (let i = 0; i < count; i++) {
      const sig = lightSignalAt[i];
      if (sig <= 0.14) continue;
      const band: 1 | 2 | 3 = sig > 0.58 ? 3 : sig > 0.32 ? 2 : 1;
      const srcIdx = lightSourceIdxAt ? lightSourceIdxAt[i] : -1;
      const customLab = customLightOklab && srcIdx >= 0 ? customLightOklab[srcIdx] : null;
      const at = i * 4;
      if (customLab) {
        const packed = compPackedRgb[i];
        const [sL, sa, sb] = rgbToOklab(
          (packed >>> 16) & UINT8_MAX,
          (packed >>> 8) & UINT8_MAX,
          packed & UINT8_MAX,
        );
        const gain = bandGains[band - 1];
        const litRgb = oklabToRgb(
          clamp(sL + customLab[0] * gain * 0.28, 0, 1),
          sa + customLab[1] * gain * 0.35,
          sb + customLab[2] * gain * 0.35,
        );
        outData[at] = litRgb[0];
        outData[at + 1] = litRgb[1];
        outData[at + 2] = litRgb[2];
      } else {
        const lit = lut.gradeLit(compPackedRgb[i], band);
        outData[at] = (lit >>> 16) & UINT8_MAX;
        outData[at + 1] = (lit >>> 8) & UINT8_MAX;
        outData[at + 2] = lit & UINT8_MAX;
      }
    }
  }

  return {
    width,
    height,
    data: outData,
  };
}
