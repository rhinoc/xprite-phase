import { UINT8_MAX } from "@xprite/lighter";
import { isotropicDriftGrid } from "../base/hash.js";
import { multiScaleJitter, smoothJitter } from "../base/integral-image.js";
import {
  ExtrudeKind,
  GroundPhaseMode,
  LayerRole,
  PhaseMapFlag,
  PropPhaseMode,
  SceneProjection,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type LayerPhaseBake,
  type PhaseBakeOptions,
  type PhasePresetConfig,
  type PixelBuffer,
  type SceneLayerInput,
  type ScenePhaseBake,
} from "../base/types.js";
import {
  computeCrossLayerCoupling,
  DEFAULT_WIND_SCATTER,
  DEFAULT_WIND_STRENGTH,
} from "../coupling/cross-layer.js";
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
import {
  computeExteriorMorphology,
  perturbArtificialStraightCuts,
} from "./morphology.js";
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

interface CachedGeometryState {
  readonly key: string;
  readonly layers: LayerGBuffer25D[];
  readonly propCanopyIntrinsics: (PropCanopySurfaceIntrinsic | null)[];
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

function geometryKeyFor(
  paintedLightAngle: number | undefined,
  paintedLightInfluence: number | undefined,
): string {
  const aKey =
    typeof paintedLightAngle === "number" && Number.isFinite(paintedLightAngle)
      ? String(((Math.round(paintedLightAngle) % 360) + 360) % 360)
      : "auto";
  const iKey =
    typeof paintedLightInfluence === "number" && Number.isFinite(paintedLightInfluence)
      ? String(Math.max(0, Math.min(100, Math.round(paintedLightInfluence))))
      : "default";
  return `${aKey}|${iKey}`;
}

function buildGeometryState(
  normalizedInputs: readonly SceneLayerInput[],
  paintedLightAngle: number | undefined,
  paintedLightInfluence: number | undefined,
  key: string,
): CachedGeometryState {
  const rawLayers = normalizedInputs.map((input, idx) =>
    reconstructLayerGBuffer25D(input, idx, {
      paintedLightAngle,
      paintedLightInfluence,
    }),
  );

  // Scene-wide fit-weighted circular consensus `effectiveLightAngle`:
  // when a small prop layer's own auto-estimate is inconclusive (`effectiveLightAngle === null`),
  // inherit the confident consensus light direction from the rest of the scene instead of falling back to 105 deg!
  let sinSum = 0;
  let cosSum = 0;
  let totalWeight = 0;
  for (const layer of rawLayers) {
    if (
      !layer.visible ||
      layer.estimatedLightAngle === null ||
      layer.estimatedLightFit < 0.30 ||
      layer.foregroundArea === 0
    ) {
      continue;
    }
    const w = layer.estimatedLightFit * Math.sqrt(layer.foregroundArea);
    const rad = layer.estimatedLightAngle * RAD_PER_DEGREE;
    cosSum += Math.cos(rad) * w;
    sinSum += Math.sin(rad) * w;
    totalWeight += w;
  }
  const consensusLightAngle =
    totalWeight > 0 && Math.hypot(cosSum, sinSum) > totalWeight * 0.25
      ? ((Math.round((Math.atan2(sinSum, cosSum) * 180) / Math.PI) % 360) + 360) % 360
      : null;

  const layers: LayerGBuffer25D[] =
    consensusLightAngle !== null
      ? rawLayers.map((layer) =>
          layer.effectiveLightAngle === null
            ? { ...layer, effectiveLightAngle: consensusLightAngle }
            : layer,
        )
      : rawLayers;

  const propCanopyIntrinsics: (PropCanopySurfaceIntrinsic | null)[] = layers.map(
    (layer) =>
      layer.role === LayerRole.Backdrop ||
      layer.role === LayerRole.Ground ||
      layer.role === LayerRole.Path ||
      layer.role === LayerRole.Water ||
      layer.foregroundArea === 0
        ? null
        : analyzePropCanopySurfaceIntrinsic(layer),
  );
  return { key, layers, propCanopyIntrinsics };
}

/**
 * Create a stateful scene phase baker that caches per-layer 2.5D Intrinsic G-Buffers,
 * Oklab surface decompositions, cross-layer coupling, and multi-scale jitter fields
 * across interactive parameter edits (customization sliders, presets, wind angle, light override, seed).
 */
export function createScenePhaseBaker(
  inputs: PixelBuffer | readonly SceneLayerInput[],
): ScenePhaseBaker {
  const normalizedInputs = normalizeSceneLayerInputs(inputs);
  const initialGeomKey = geometryKeyFor(undefined, undefined);
  let cachedGeom: CachedGeometryState = buildGeometryState(
    normalizedInputs,
    undefined,
    undefined,
    initialGeomKey,
  );
  const width = cachedGeom.layers[0].width;
  const height = cachedGeom.layers[0].height;

  let cachedJitter: CachedJitterFields | null = null;
  let cachedCoupling: CachedCouplingState | null = null;

  return {
    width,
    height,
    get layers(): readonly LayerGBuffer25D[] {
      return cachedGeom.layers;
    },
    bake(options: PhaseBakeOptions = {}): ScenePhaseBake {
      const count = width * height;
      const basePreset = resolvePhasePreset(options.preset);
      const windAngle = options.windAngle ?? 135;
      const windStrength = Math.max(
        0,
        Math.min(
          1,
          typeof options.windStrength === "number" && Number.isFinite(options.windStrength)
            ? options.windStrength
            : DEFAULT_WIND_STRENGTH,
        ),
      );
      const windScatter = Math.max(
        0,
        Math.min(
          1,
          typeof options.windScatter === "number" && Number.isFinite(options.windScatter)
            ? options.windScatter
            : DEFAULT_WIND_SCATTER,
        ),
      );
      // Strict physical calm invariance: when `windStrength === 0`, incoming precipitation is purely
      // vertical gravity (90 deg) regardless of what `windAngle` value was passed!
      const effectiveWindAngle = windStrength <= 1e-4 ? 90 : windAngle;
      const projection = options.projection ?? SceneProjection.Auto;
      const layeredCoupling = options.layeredCoupling ?? true;
      const morphology = options.morphology ?? true;
      const toroidal = options.toroidal ?? false;
      const salt = options.seed ?? 0;

      // Rebuild G-Buffers & prop intrinsics ONLY when custom painted-light override changes
      const geomKey = geometryKeyFor(
        options.paintedLightAngle,
        options.paintedLightInfluence,
      );
      if (cachedGeom.key !== geomKey) {
        cachedGeom = buildGeometryState(
          normalizedInputs,
          options.paintedLightAngle,
          options.paintedLightInfluence,
          geomKey,
        );
        cachedCoupling = null;
      }

      const { layers, propCanopyIntrinsics } = cachedGeom;

      const mergedSurface = {
        roofSlopeDepth: 0.58,
        gableArchSlope: 0.36,
        tierSensitivity: 0.72,
        celBandContrast: 0.55,
        sideCling: 0.32,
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

      const couplingKey = `${geomKey}|${effectiveWindAngle}|${windStrength}|${projection}|${layeredCoupling ? 1 : 0}|${toroidal ? 1 : 0}|${salt}`;
      if (!cachedCoupling || cachedCoupling.key !== couplingKey) {
        const coupling = computeCrossLayerCoupling(
          layers,
          effectiveWindAngle,
          layeredCoupling,
          toroidal,
          projection,
          windStrength,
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
        const sceneScale = Math.max(0.6, Math.min(2.2, Math.sqrt(count / (352 * 256))));
        cachedJitter = {
          key: jitterKey,
          jitter: multiScaleJitter(width, height, 31 + salt, toroidal),
          jitter5: smoothJitter(width, height, 71 + salt, 2, toroidal),
          // Isotropic rotated C^2 value-noise drift fields scaled to canvas resolution: zero plaid stripes!
          macroDrift: isotropicDriftGrid(width, height, Math.round(38 * sceneScale), 47 + salt, toroidal),
          medDrift: isotropicDriftGrid(width, height, Math.round(16 * sceneScale), 59 + salt, toroidal),
        };
      }

      const { coupling, groundIntrinsics, waterGlare, waterCracks } = cachedCoupling;
      const { jitter, jitter5, macroDrift, medDrift } = cachedJitter;
      const rad = effectiveWindAngle * RAD_PER_DEGREE;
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
        let extrudeRank: Uint8Array = new Uint8Array(count);
        let extrudeTone: Uint8Array = new Uint8Array(count);

        if (
          !layer.visible ||
          layer.foregroundArea === 0 ||
          layer.role === LayerRole.Backdrop
        ) {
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
            extrudeRank,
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
              extrudeStage,
              extrudeRank,
              extrudeTone,
              preset.erodeOnFinalStage,
            ),
          };
        }

        if (layer.role === LayerRole.Ground || layer.role === LayerRole.Path) {
          bakeGroundOrPathLayer(
            layer,
            groundIntrinsics[lIdx]!,
            coupling,
            coupling.layerIncidentOcclusion[lIdx],
            preset,
            effectiveWindAngle,
            macroDrift,
            medDrift,
            jitter,
            stageMap,
            continuousRank,
            toneMap,
            salt,
            windStrength,
          );
          const gMode = preset.operators?.groundMode ?? GroundPhaseMode.CryoBlanket;
          if (
            layeredCoupling &&
            morphology &&
            gMode !== GroundPhaseMode.GeodesicWavefront &&
            gMode !== GroundPhaseMode.PyrolysisWavefront
          ) {
            perturbArtificialStraightCuts(
              layer,
              stageMap,
              continuousRank,
              toneMap,
              salt,
              6,
              coupling.layerIncidentOcclusion[lIdx],
            );
          }
          // Elevated `Path` structures (bridges/catwalks with no underlying Ground — identical over water vs dry gully!)
          // receive the same 3D upward snow-cap outline lift and downward overhang icicles as `Prop` structures!
          if (
            layer.role === LayerRole.Path &&
            layeredCoupling &&
            morphology &&
            (gMode === GroundPhaseMode.CryoBlanket || gMode === GroundPhaseMode.BryophyteCarpet)
          ) {
            const elevatedPathMask = groundIntrinsics[lIdx]!.elevatedPathMask;
            let anyElevated = false;
            for (let i = 0; i < count; i++) {
              if (elevatedPathMask[i] === 1) {
                anyElevated = true;
                break;
              }
            }
            if (anyElevated) {
              const ext = computeExteriorMorphology(
                layer,
                stageMap,
                continuousRank,
                toneMap,
                preset.enableOverhangFilaments,
                salt,
                {
                  enableOutlineLift: true,
                  enableTaperedDrips: preset.operators?.enableTaperedDrips,
                  enableSurfaceTufts: preset.operators?.enableSurfaceTufts,
                  elevatedPathMask,
                  incidentOcclusion: coupling.layerIncidentOcclusion[lIdx],
                },
              );
              extrudeKind = ext.extrudeKind;
              extrudeStage = ext.extrudeStage;
              extrudeRank = ext.extrudeRank;
              extrudeTone = ext.extrudeTone;
            }
          }
        } else if (layer.role === LayerRole.Water) {
          glareMap = waterGlare[lIdx] ?? glareMap;
          crackMap = waterCracks[lIdx] ?? crackMap;
          if (layer.phaseMask) {
            const maskedGlare = new Uint8Array(glareMap);
            const maskedCrack = new Uint8Array(crackMap);
            for (let i = 0; i < count; i++) {
              if (!layer.phaseMask[i]) {
                maskedGlare[i] = 0;
                maskedCrack[i] = 0;
              }
            }
            glareMap = maskedGlare;
            crackMap = maskedCrack;
          }
          bakeWaterLayer(
            layer,
            coupling,
            jitter5,
            stageMap,
            continuousRank,
            toneMap,
            salt,
            preset,
            effectiveWindAngle,
            windStrength,
          );
        } else {
          bakePropOrCanopyLayer(
            layer,
            propCanopyIntrinsics[lIdx]!,
            coupling,
            coupling.layerIncidentOcclusion[lIdx],
            preset,
            effectiveWindAngle,
            windStrength,
            windScatter,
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
          if (
            layeredCoupling &&
            morphology &&
            propMode !== PropPhaseMode.TopBlanket &&
            propMode !== PropPhaseMode.UpwardPetrify &&
            propMode !== PropPhaseMode.UpwardPyrolysis
          ) {
            perturbArtificialStraightCuts(
              layer,
              stageMap,
              continuousRank,
              toneMap,
              salt,
              6,
              coupling.layerIncidentOcclusion[lIdx],
            );
          }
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
                incidentOcclusion: coupling.layerIncidentOcclusion[lIdx],
              },
            );
            extrudeKind = ext.extrudeKind;
            extrudeStage = ext.extrudeStage;
            extrudeRank = ext.extrudeRank;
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
          extrudeStage,
          extrudeRank,
          extrudeTone,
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
          extrudeRank,
          extrudeTone,
          elevatedPathMask:
            layer.role === LayerRole.Path ? groundIntrinsics[lIdx]?.elevatedPathMask : undefined,
          phaseMapTexture,
        };
      });

      return {
        width,
        height,
        preset,
        windAngle,
        windStrength,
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
  extrudeStage: Uint8Array,
  extrudeRank: Uint8Array,
  extrudeTone: Uint8Array,
  erodeOnFinalStage: boolean,
): PixelBuffer {
  const count = width * height;
  const data = new Uint8ClampedArray(count * 4);
  for (let i = 0; i < count; i++) {
    const st = stageMap[i];
    const ext = extrudeKind[i];
    if (st === 0 && continuousRank[i] === 0 && ext === ExtrudeKind.None) continue;

    const effectiveStage = st > 0 ? st : extrudeStage[i];
    const effectiveRank = st > 0 ? continuousRank[i] : extrudeRank[i];
    const effectiveTone = st > 0 ? toneMap[i] : extrudeTone[i];
    let flags = effectiveStage & PhaseMapFlag.StageMask;
    if (glareMap[i]) flags |= PhaseMapFlag.GlareStreak;
    if (ext === ExtrudeKind.LiftedOutline) flags |= PhaseMapFlag.LiftedOutline;
    else if (ext === ExtrudeKind.ExtrudedCap || ext === ExtrudeKind.SurfaceTuft) {
      flags |= PhaseMapFlag.ExtrudedCap;
    } else if (ext === ExtrudeKind.OverhangFilament) flags |= PhaseMapFlag.OverhangFilament;
    if (erodeOnFinalStage) flags |= PhaseMapFlag.ErodeOnFinalStage;

    const at = i * 4;
    data[at] = effectiveRank;
    data[at + 1] = effectiveTone;
    data[at + 2] = flags;
    data[at + 3] = crackMap[i] > 0 ? Math.min(250, 200 + Math.round(crackMap[i] / 5)) : UINT8_MAX;
  }
  return { width, height, data };
}
