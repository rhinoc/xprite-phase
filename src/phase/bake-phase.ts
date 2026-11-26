import { UINT8_MAX } from "@xprite/lighter";
import { multiScaleJitter, smoothJitter } from "../base/integral-image.js";
import {
  ExtrudeKind,
  LayerRole,
  PhaseMapFlag,
  PropPhaseMode,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type LayerPhaseBake,
  type PhaseBakeOptions,
  type PhasePresetConfig,
  type PixelBuffer,
  type SceneLayerInput,
  type ScenePhaseBake,
} from "../base/types.js";
import { computeCrossLayerCoupling } from "../coupling/cross-layer.js";
import { reconstructLayerGBuffer25D } from "../intrinsic/layer-gbuffer.js";
import { normalizeSceneLayerInputs } from "../intrinsic/pseudo-layering.js";
import { synthesizeAdaptiveRamp } from "../palette/oklab.js";
import { resolvePhasePreset } from "../presets/index.js";
import {
  analyzeGroundSurfaceIntrinsic,
  bakeGroundOrPathLayer,
  type GroundSurfaceIntrinsic,
} from "./bake-ground.js";
import {
  analyzePropCanopySurfaceIntrinsic,
  bakePropOrCanopyLayer,
  type PropCanopySurfaceIntrinsic,
} from "./bake-prop-canopy.js";
import { bakeWaterLayer } from "./bake-water.js";
import { computeExteriorMorphology } from "./morphology.js";
import {
  computeAnisotropicGlare,
  computeBranchingFilaments,
} from "./sub-patterns.js";

const RAD_PER_DEGREE = Math.PI / 180;

export interface ScenePhaseBaker {
  readonly width: number;
  readonly height: number;
  readonly layers: readonly LayerGBuffer25D[];
  bake(options?: PhaseBakeOptions): ScenePhaseBake;
}

interface CachedJitterFields {
  readonly key: string;
  readonly jitter: Float32Array;
  readonly jitter5: Float32Array;
  readonly macroDrift: Float32Array;
  readonly medDrift: Float32Array;
}

interface CachedCouplingState {
  readonly key: string;
  readonly coupling: CrossLayerCoupling;
  readonly groundIntrinsics: (GroundSurfaceIntrinsic | null)[];
  readonly waterGlare: (Uint8Array | null)[];
  readonly waterCracks: (Uint8Array | null)[];
}

/**
 * Create a stateful scene phase baker that caches per-layer 2.5D Intrinsic G-Buffers,
 * Oklab surface decompositions, cross-layer coupling, and multi-scale jitter fields
 * across interactive parameter edits (customization sliders, presets, wind angle, seed).
 */
export function createScenePhaseBaker(
  inputs: PixelBuffer | readonly SceneLayerInput[],
): ScenePhaseBaker {
  const normalizedInputs = normalizeSceneLayerInputs(inputs);
  const layers = normalizedInputs.map((input, idx) =>
    reconstructLayerGBuffer25D(input, idx),
  );
  const width = layers[0].width;
  const height = layers[0].height;

  // Precompute layer-intrinsic Oklab & component decompositions for Prop/Canopy layers once
  const propCanopyIntrinsics: (PropCanopySurfaceIntrinsic | null)[] = layers.map(
    (layer) =>
      layer.role === LayerRole.Ground ||
      layer.role === LayerRole.Path ||
      layer.role === LayerRole.Water ||
      layer.foregroundArea === 0
        ? null
        : analyzePropCanopySurfaceIntrinsic(layer),
  );

  let cachedJitter: CachedJitterFields | null = null;
  let cachedCoupling: CachedCouplingState | null = null;

  return {
    width,
    height,
    layers,
    bake(options: PhaseBakeOptions = {}): ScenePhaseBake {
      const count = width * height;
      const basePreset = resolvePhasePreset(options.preset);
      const windAngle = options.windAngle ?? 135;
      const layeredCoupling = options.layeredCoupling ?? true;
      const morphology = options.morphology ?? true;
      const toroidal = options.toroidal ?? false;
      const salt = options.seed ?? 0;

      const mergedSurface = {
        roofSlopeDepth: 0.54,
        gableArchSlope: 0.37,
        celBandContrast: 0.55,
        cliffDrape: 0.52,
        microReliefWeight: 0.48,
        roadClearance: 0.54,
        ...(basePreset.surface ?? {}),
        ...(options.surface ?? {}),
      };

      const preset: PhasePresetConfig = {
        ...basePreset,
        surface: mergedSurface,
        overlayRamp: options.adaptiveRamp
          ? synthesizeAdaptiveRamp(layers, basePreset.overlayRamp)
          : basePreset.overlayRamp,
      };

      const couplingKey = `${windAngle}|${layeredCoupling ? 1 : 0}|${toroidal ? 1 : 0}|${salt}`;
      if (!cachedCoupling || cachedCoupling.key !== couplingKey) {
        const coupling = computeCrossLayerCoupling(
          layers,
          windAngle,
          layeredCoupling,
          toroidal,
        );
        const groundIntrinsics = layers.map((layer) =>
          layer.role === LayerRole.Ground || layer.role === LayerRole.Path
            ? analyzeGroundSurfaceIntrinsic(layer, coupling)
            : null,
        );
        const waterGlare = layers.map((layer) =>
          layer.role === LayerRole.Water && layer.foregroundArea > 0
            ? computeAnisotropicGlare(
                layer.foreground,
                coupling.shoreDistance,
                width,
                height,
              )
            : null,
        );
        const waterCracks = layers.map((layer) =>
          layer.role === LayerRole.Water && layer.foregroundArea > 0
            ? computeBranchingFilaments(
                layer.foreground,
                coupling.shoreDistance,
                width,
                height,
                6,
                74 + salt,
              )
            : null,
        );
        cachedCoupling = {
          key: couplingKey,
          coupling,
          groundIntrinsics,
          waterGlare,
          waterCracks,
        };
      }

      const jitterKey = `${salt}|${toroidal ? 1 : 0}`;
      if (!cachedJitter || cachedJitter.key !== jitterKey) {
        cachedJitter = {
          key: jitterKey,
          jitter: multiScaleJitter(width, height, 31 + salt, toroidal),
          jitter5: smoothJitter(width, height, 71 + salt, 2, toroidal),
          macroDrift: smoothJitter(width, height, 47 + salt, 7, toroidal),
          medDrift: smoothJitter(width, height, 59 + salt, 3, toroidal),
        };
      }

      const { coupling, groundIntrinsics, waterGlare, waterCracks } = cachedCoupling;
      const { jitter, jitter5, macroDrift, medDrift } = cachedJitter;
      const rad = windAngle * RAD_PER_DEGREE;
      const wx = Math.cos(rad);
      const wy = Math.sin(rad);

      const bakes: LayerPhaseBake[] = layers.map((layer, lIdx) => {
        const stageMap = new Uint8Array(count);
        const continuousRank = new Uint8Array(count);
        const toneMap = new Uint8Array(count);
        let glareMap: Uint8Array = new Uint8Array(count);
        let crackMap: Uint8Array = new Uint8Array(count);
        let extrudeKind: Uint8Array = new Uint8Array(count);
        let extrudeStage: Uint8Array = new Uint8Array(count);
        let extrudeTone: Uint8Array = new Uint8Array(count);

        if (!layer.visible || layer.foregroundArea === 0) {
          return {
            layerId: layer.id,
            role: layer.role,
            stageMap,
            continuousRank,
            toneMap,
            glareMap,
            crackMap,
            extrudeKind,
            extrudeStage,
            extrudeTone,
            phaseMapTexture: packPhaseMapTexture(
              width,
              height,
              stageMap,
              continuousRank,
              toneMap,
              glareMap,
              crackMap,
              extrudeKind,
              preset.erodeOnFinalStage,
            ),
          };
        }

        if (layer.role === LayerRole.Ground || layer.role === LayerRole.Path) {
          bakeGroundOrPathLayer(
            layer,
            groundIntrinsics[lIdx]!,
            coupling,
            preset,
            windAngle,
            macroDrift,
            medDrift,
            jitter,
            stageMap,
            continuousRank,
            toneMap,
            salt,
          );
        } else if (layer.role === LayerRole.Water) {
          glareMap = waterGlare[lIdx] ?? glareMap;
          crackMap = waterCracks[lIdx] ?? crackMap;
          bakeWaterLayer(
            layer,
            coupling,
            jitter5,
            stageMap,
            continuousRank,
            toneMap,
            salt,
            preset,
          );
        } else {
          bakePropOrCanopyLayer(
            layer,
            propCanopyIntrinsics[lIdx]!,
            coupling,
            preset,
            windAngle,
            wx,
            wy,
            jitter,
            layeredCoupling,
            morphology,
            stageMap,
            continuousRank,
            toneMap,
            salt,
          );

          const ops = preset.operators ?? {};
          const propMode = ops.propMode ?? PropPhaseMode.TopBlanket;
          const enableOutlineLift =
            propMode === PropPhaseMode.TopBlanket ||
            propMode === PropPhaseMode.EpiphyticMoss;
          const allowExteriorExtrude =
            layeredCoupling &&
            morphology &&
            (enableOutlineLift ||
              preset.enableOverhangFilaments ||
              Boolean(ops.enableSurfaceTufts));
          if (allowExteriorExtrude) {
            const ext = computeExteriorMorphology(
              layer,
              stageMap,
              continuousRank,
              toneMap,
              preset.enableOverhangFilaments,
              salt,
              {
                enableOutlineLift,
                enableTaperedDrips: ops.enableTaperedDrips,
                enableSurfaceTufts: ops.enableSurfaceTufts,
              },
            );
            extrudeKind = ext.extrudeKind;
            extrudeStage = ext.extrudeStage;
            extrudeTone = ext.extrudeTone;
          }
        }

        const phaseMapTexture = packPhaseMapTexture(
          width,
          height,
          stageMap,
          continuousRank,
          toneMap,
          glareMap,
          crackMap,
          extrudeKind,
          preset.erodeOnFinalStage,
        );

        return {
          layerId: layer.id,
          role: layer.role,
          stageMap,
          continuousRank,
          toneMap,
          glareMap,
          crackMap,
          extrudeKind,
          extrudeStage,
          extrudeTone,
          phaseMapTexture,
        };
      });

      return {
        width,
        height,
        preset,
        windAngle,
        layeredCoupling,
        toroidal,
        layers,
        coupling,
        bakes,
      };
    },
  };
}

/**
 * Bake the 2.5D Intrinsic Geometry, Cross-Layer Coupling, and Discrete Phase-Field Maps
 * for an entire layered pixel-art scene (or a single sprite/image via automatic normalization).
 */
export function bakeScenePhase(
  inputs: PixelBuffer | readonly SceneLayerInput[],
  options: PhaseBakeOptions = {},
): ScenePhaseBake {
  return createScenePhaseBaker(inputs).bake(options);
}

function packPhaseMapTexture(
  width: number,
  height: number,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  glareMap: Uint8Array,
  crackMap: Uint8Array,
  extrudeKind: Uint8Array,
  erodeOnFinalStage: boolean,
): PixelBuffer {
  const count = width * height;
  const data = new Uint8ClampedArray(count * 4);
  for (let i = 0; i < count; i++) {
    const st = stageMap[i];
    const ext = extrudeKind[i];
    if (st === 0 && continuousRank[i] === 0 && ext === ExtrudeKind.None) continue;

    let flags = st & PhaseMapFlag.StageMask;
    if (glareMap[i]) flags |= PhaseMapFlag.GlareStreak;
    if (ext === ExtrudeKind.LiftedOutline) flags |= PhaseMapFlag.LiftedOutline;
    else if (ext === ExtrudeKind.ExtrudedCap) flags |= PhaseMapFlag.ExtrudedCap;
    else if (ext === ExtrudeKind.OverhangFilament) flags |= PhaseMapFlag.OverhangFilament;
    if (erodeOnFinalStage) flags |= PhaseMapFlag.ErodeOnFinalStage;

    const alpha =
      crackMap[i] > 0
        ? 200 + Math.min(50, Math.round((crackMap[i] / 250) * 50))
        : UINT8_MAX;

    const at = i * 4;
    data[at] = continuousRank[i];
    data[at + 1] = toneMap[i];
    data[at + 2] = flags;
    data[at + 3] = alpha;
  }
  return { width, height, data };
}
