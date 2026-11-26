import { clamp, UINT8_MAX } from "@xprite/lighter";
import { hashU } from "../base/hash.js";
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
      pool: createParticlePool(width, height, layers.length),
      lutKey: "",
      lut: null,
      gradedLayers: null,
    };
    sceneEvalCache.set(scene, res);
  }

  const quantCool = Math.round(coolAmount * 200);
  const key = `${preset.id}|${quantCool}|${preservePalette ? 1 : 0}|${hasAnyPhase ? 1 : 0}|${layeredCoupling ? 1 : 0}`;
  if (res.lutKey !== key || !res.lut || !res.gradedLayers) {
    const lut = createOklabPaletteLut(
      layers,
      preset.baseOklabShift,
      coolAmount,
      preset.torchColor,
    );
    const gradedLayers = layers.map((layer) => {
      const arr = new Int32Array(count);
      const d = layer.pixels.data;
      const fg = layer.foreground;
      const applyAo =
        layeredCoupling && layer.role === LayerRole.Ground && hasAnyPhase;
      // Declaratively preserve liquid turquoise water color on Water layers when `preserveWaterBaseHue` is enabled
      const skipBaseHueShift =
        layer.role === LayerRole.Water &&
        Boolean(preset.operators?.preserveWaterBaseHue);
      const contactAo = coupling.contactAo;
      for (let i = 0; i < count; i++) {
        if (!fg[i]) continue;
        const at = i * 4;
        const r = d[at];
        const g = d[at + 1];
        const b = d[at + 2];
        let packed =
          !hasAnyPhase || !preservePalette || skipBaseHueShift
            ? (r << 16) | (g << 8) | b
            : lut.gradeBase(r, g, b);
        if (applyAo && contactAo[i] > 0) {
          const ao = 1.0 - contactAo[i] * 0.55;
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
    const effectiveStage = Math.max(0, stage - meltStagesAt[idx]);
    const extKind = bake.extrudeKind[idx];
    if (
      !scene.layeredCoupling ||
      extKind === ExtrudeKind.None ||
      bake.extrudeStage[idx] > effectiveStage
    ) {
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

    // Peripheral Silhouette Ash-Crumble Erosion on 2.5D Objects (Prop, Canopy, WaterProp)
    // (Pirk et al. 2017 SIGGRAPH Asia + Pixel Composer `sh_erode.fsh` Diamond Kernel & `sh_mk_fracture.fsh` Staggered Brick Cells):
    // As the pyrolysis flame front passes through a tree or structure (`delta = effectiveAccum - rankNorm > 0.08`),
    // its thin outer foliage tips, twigs, and roof eaves (`silhouetteDistance <= maxErodeDist`) fracture into
    // staggered pixel-art diamond/brick ash clusters and dissolve, while the inner charred trunk/wall skeleton remains standing!
    if (
      preset.erodeOnFinalStage &&
      !isGroundOrPath &&
      layer.role !== LayerRole.Water &&
      st > 0 &&
      bake.continuousRank[idx] < UINT8_MAX &&
      effectiveAccum > 0.05
    ) {
      const delta = effectiveAccum - rankNorm;
      const silDist = layer.silhouetteDistance[idx];
      const maxErodeDist = Math.min(5.5, 1.2 + Math.max(0, delta - 0.08) * 14.0);
      if (delta > 0.085 && silDist <= maxErodeDist) {
        const x = idx % width;
        const y = (idx / width) | 0;
        // Pixel Composer `sh_mk_fracture.fsh` staggered brick cell + `sh_erode.fsh` diamond parity kernel
        const rowCell = y >> 1;
        const brickX = (x + (rowCell & 1) * 2) >> 1;
        const diamondParity = ((x + y) & 1) * 0.014;
        const cellH = hashU(brickX, rowCell, 709);
        const erodeThreshold = 0.082 + silDist * 0.032 + cellH * 0.062 + diamondParity;
        if (delta >= erodeThreshold) {
          // Leave a sparse 1px detached glowing ember spark right at the crumbling outer boundary (`MK_Fracture` detach)
          if (delta < erodeThreshold + 0.016 && cellH < 0.22 && ((x + y) & 1) === 0) {
            const sparkCol = preset.overlayRamp[4];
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
    const isSynchronizedWavefront =
      waterMode === WaterPhaseMode.SynchronizedWavefront;

    if (layer.role === LayerRole.Water && !isSynchronizedWavefront) {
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
      const front = effectiveFront * frontScale;
      const d = (bake.continuousRank[idx] / 240.0) * maxD;

      if (waterMode === WaterPhaseMode.RainRipples) {
        // Jensen et al. (1999) + Pixel Composer `Node_MK_Rain` Wet Reflective Night Water with 2.5D Perspective Oval Ripples!
        const x = idx % width;
        const y = (idx / width) | 0;
        const curR = (packed >>> 16) & UINT8_MAX;
        const curG = (packed >>> 8) & UINT8_MAX;
        const curB = packed & UINT8_MAX;
        const baseWater = preset.waterRamp[1];
        // Blend deep rainy night reflection with 30% original water shading so shore foam & depth remain readable
        let col: Rgba = [
          Math.round(curR * 0.30 + baseWater[0] * 0.70),
          Math.round(curG * 0.30 + baseWater[1] * 0.70),
          Math.round(curB * 0.30 + baseWater[2] * 0.70),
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
      } else if (st > 0 && effectiveFront > 0.001 && d < front) {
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
          effectiveFront < 0.97;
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
          if (
            waterMode === WaterPhaseMode.StefanFreeze &&
            bake.crackMap[idx] > 0 &&
            (effectiveFront - 0.65) / 0.35 >= bake.crackMap[idx] / 250.0
          ) {
            col = preset.waterRamp[1];
          }
          if (st > 0 && st <= Math.max(0, effectiveStage - 1)) {
            col = upCol;
          }
          // Preserve 20% of the artist's painted shoreline foam and depth ripples inside the ice / stone!
          col = [
            Math.round(col[0] * 0.80 + curR * 0.20),
            Math.round(col[1] * 0.80 + curG * 0.20),
            Math.round(col[2] * 0.80 + curB * 0.20),
            255,
          ];
        }

        // Soft 2.4px shoreline & advancing-front transition blend so water never disconnects harshly from land or open water!
        const frontMargin = front - d;
        if (hasContinuousFrontRim && frontMargin < 2.2 && effectiveFront < 0.96) {
          const blendT = Math.max(0.25, Math.min(1.0, (frontMargin + 0.4) / 2.6));
          col = [
            Math.round(curR * (1 - blendT) + col[0] * blendT),
            Math.round(curG * (1 - blendT) + col[1] * blendT),
            Math.round(curB * (1 - blendT) + col[2] * blendT),
            255,
          ];
        }
        packed = packRgb(col);
      }
    } else if (st > 0 && bake.continuousRank[idx] < UINT8_MAX && effectiveAccum > 0.001) {
      const isPyrolysisMode =
        groundMode === GroundPhaseMode.PyrolysisWavefront ||
        propMode === PropPhaseMode.UpwardPyrolysis;
      const isPetrifyMode =
        groundMode === GroundPhaseMode.GeodesicWavefront ||
        propMode === PropPhaseMode.UpwardPetrify;
      const isCryoMode = groundMode === GroundPhaseMode.CryoBlanket;
      const isWetFilmMode =
        groundMode === GroundPhaseMode.PorousWetFilm ||
        propMode === PropPhaseMode.FresnelWetSheen;
      const isMossMode =
        groundMode === GroundPhaseMode.BryophyteCarpet ||
        propMode === PropPhaseMode.EpiphyticMoss;

      const frostBandWidth =
        isPyrolysisMode
          ? 0.075
          : isGroundOrPath
            ? 0.14
            : 0.1;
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
          delta < 0.11 &&
          toneIdx === 4
        ) {
          toneIdx = 3;
        }

        if (
          isCryoMode &&
          scene.layeredCoupling &&
          isGroundOrPath
        ) {
          const ao = coupling.contactAo[idx] + coupling.shelter[idx] * 0.35;
          const minAllowedTone = effectiveAccum <= 0.55 ? 2 : 1;
          if (ao > 0.36) {
            toneIdx = Math.max(minAllowedTone, toneIdx - 2);
          } else if (ao > 0.16) {
            toneIdx = Math.max(minAllowedTone, toneIdx - 1);
          }
        }

        let col = isAdvancingRim
          ? preset.rimColor
          : groundMode === GroundPhaseMode.TephraCaldera &&
              toneIdx === 4 &&
              bake.continuousRank[idx] <= 22
            ? preset.rimColor // White-hot yellow magma core inside Tone-4 molten orange fissure!
            : preset.overlayRamp[toneIdx];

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
            // glowing ember sparks (toneIdx === 3) only stay hot near the advancing front (delta < 0.16), cooling to ash further back!
            const effTone = toneIdx === 3 && delta > 0.16 ? 1 : toneIdx;
            const baseCol = preset.overlayRamp[effTone];
            col =
              effTone === 3
                ? baseCol
                : [
                    Math.round(baseCol[0] * 0.76 + curR * 0.24),
                    Math.round(baseCol[1] * 0.76 + curG * 0.24),
                    Math.round(baseCol[2] * 0.76 + curB * 0.24),
                    255,
                  ];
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
                  const phase = (time * 1.2 + seed * 4.1) % 1.0;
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
          // Pre-Char / Dehydration & Thermal Scorch Zone ahead of the flame front:
          // Multiplicatively toasts & darkens the underlying albedo toward deep scorched umber ([28, 18, 16])!
          const charStrength = bandT * bandT * 0.78;
          const fr = Math.round(curR * (1 - charStrength * 0.78) + 28 * charStrength * 0.35);
          const fg = Math.round(curG * (1 - charStrength * 0.86) + 18 * charStrength * 0.35);
          const fb = Math.round(curB * (1 - charStrength * 0.88) + 16 * charStrength * 0.35);
          packed = (fr << 16) | (fg << 8) | fb;
        } else {
          const frostCol = preset.overlayRamp[2];
          const frostAlpha = bandT * 0.58;
          const fr = Math.round(curR * (1 - frostAlpha) + frostCol[0] * frostAlpha);
          const fg = Math.round(curG * (1 - frostAlpha) + frostCol[1] * frostAlpha);
          const fb = Math.round(curB * (1 - frostAlpha) + frostCol[2] * frostAlpha);
          packed = (fr << 16) | (fg << 8) | fb;
        }
      }
    }

    const dstAt = idx * 4;
    outData[dstAt] = (packed >>> 16) & UINT8_MAX;
    outData[dstAt + 1] = (packed >>> 8) & UINT8_MAX;
    outData[dstAt + 2] = packed & UINT8_MAX;
    outData[dstAt + 3] = layer.pixels.data[dstAt + 3];
    compPackedRgb[idx] = packed;
    compNx[idx] = layer.normalX[idx];
    compNy[idx] = layer.normalY[idx];
    compNz[idx] = layer.normalZ[idx];
  }

  // Composite layers in Z-order and interleave depth-sorted 2.5D particles
  for (let li = 0; li < layers.length; li++) {
    const layer = layers[li];
    const bake = bakes[li];
    const gradedBase = gradedLayers[li];
    if (!layer.visible) continue;

    for (let i = 0; i < count; i++) {
      if (!layer.foreground[i]) {
        if (bake.extrudeKind[i] !== ExtrudeKind.None) {
          writeExtrudePixel(layer, bake, i);
        }
      } else {
        writeForegroundPixel(layer, gradedBase, bake, i);
      }
    }

    // Interleave depth-sorted 2.5D particles that sit immediately above this layer's Z plane
    for (const pt of particles) {
      if (Math.floor(pt.zLayer) === layer.zIndex) {
        if (preset.particleKind === ParticleKind.Rain) {
          if (pt.size === 2) {
            // Falling diagonal raindrop streak (5px slanted translucent line)
            for (let s = 0; s < 5; s++) {
              const px = pt.x + ((s + 1) >> 1);
              const py = pt.y - s;
              if (px >= 0 && px < width && py >= 0 && py < height) {
                const pIdx = py * width + px;
                const pAt = pIdx * 4;
                const alpha = (0.52 - s * 0.08);
                const r = Math.round(outData[pAt] * (1 - alpha) + pt.color[0] * alpha);
                const g = Math.round(outData[pAt + 1] * (1 - alpha) + pt.color[1] * alpha);
                const b = Math.round(outData[pAt + 2] * (1 - alpha) + pt.color[2] * alpha);
                outData[pAt] = r;
                outData[pAt + 1] = g;
                outData[pAt + 2] = b;
                outData[pAt + 3] = 255;
                compPackedRgb[pIdx] = (r << 16) | (g << 8) | b;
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
                const pIdx = py * width + px;
                const pAt = pIdx * 4;
                const alpha = oy === 0 ? 0.65 : 0.45;
                const r = Math.round(outData[pAt] * (1 - alpha) + pt.color[0] * alpha);
                const g = Math.round(outData[pAt + 1] * (1 - alpha) + pt.color[1] * alpha);
                const b = Math.round(outData[pAt + 2] * (1 - alpha) + pt.color[2] * alpha);
                outData[pAt] = r;
                outData[pAt + 1] = g;
                outData[pAt + 2] = b;
                outData[pAt + 3] = 255;
                compPackedRgb[pIdx] = (r << 16) | (g << 8) | b;
              }
            }
          }
          continue;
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
          continue;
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
    }
  }

  // Apply 2.5D Normal-Mapped Point Lighting within each light source's bounding box via Quantized Oklab LUT
  const fireflyLights = particles.filter((p) => p.isLightSource);
  if (thermalSources.length > 0 || fireflyLights.length > 0) {
    const lightSignalAt = new Float32Array(count);

    for (const src of thermalSources) {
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
          if (sig > lightSignalAt[i]) lightSignalAt[i] = sig;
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

  return {
    width,
    height,
    data: outData,
  };
}
