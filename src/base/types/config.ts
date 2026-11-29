import type {
  GroundPhaseMode,
  ParticleKind,
  PhasePresetId,
  PropPhaseMode,
  SceneProjection,
  WaterPhaseMode,
} from "./enums.js";
import type { Rgba } from "./geometry.js";

/**
 * Declarative parameters controlling how a preset's phase operators execute and combine.
 */
export interface PhaseOperatorsConfig {
  readonly groundMode?: GroundPhaseMode;
  readonly propMode?: PropPhaseMode;
  readonly waterMode?: WaterPhaseMode;
  /** Multi-tone autumn leaf palette distribution for `FoliarLitter` / `FloatingLitter`. Default false. */
  readonly multiToneLitter?: boolean;
  /** Preserve original liquid water base hue during Oklab scene color grading (e.g. oasis water in desert). Default false. */
  readonly preserveWaterBaseHue?: boolean;
  /** Enable upward 1-2px pixel-art surface tufts (`MK_Grass` micro-operator) on moss/overgrowth ledges. Default false. */
  readonly enableSurfaceTufts?: boolean;
  /** Enable tapered 2px-to-1px overhang drips with bright droplet tips (`MK_Drip` micro-operator). Default false. */
  readonly enableTaperedDrips?: boolean;
  /** Enable staggered pixel fracture veins (`MK_Fracture` micro-operator) on petrified/charred surfaces. Default false. */
  readonly enableFractureVeins?: boolean;
  /** Allow `erodeOnFinalStage` to also dissolve elevated path structures (e.g. bridges/piers). Default false. */
  readonly erodeElevatedPaths?: boolean;
}

export interface GeometricAffinityWeights {
  /** Weight for directional normal alignment (N . omega). */
  readonly normalAlignment: number;
  /** Weight for mean curvature kappa (> 0 prefers convex edges, < 0 prefers concave valleys). */
  readonly curvature: number;
  /** Weight for cavity occlusion (> 0 prefers crevices, < 0 avoids crevices). */
  readonly cavity: number;
  /** Weight for boundary distance field. */
  readonly boundaryDistance: number;
  /** Weight for directional exposure (1 - shelter). */
  readonly exposure: number;
}

/**
 * General-purpose 2.5D surface, facade, and material customization parameters
 * for adapting @xprite/phase across diverse pixel-art tilesets and art styles.
 */
export interface PhaseSurfaceConfig {
  /** Center wedge/dome/cap drape depth ratio in [0.15, 0.95]. Default 0.58. */
  readonly roofSlopeDepth?: number;
  /** Lateral wedge/gable/dome eave droop ratio from crest to shoulders in [0.0, 0.65]. Default 0.36. */
  readonly gableArchSlope?: number;
  /** Multi-tier internal shelf / bough cushion sensitivity in [0.0, 1.0]. Default 0.72. */
  readonly tierSensitivity?: number;
  /** Component-local cel-shading band & crevice retention contrast in [0.0, 1.0]. Default 0.55. */
  readonly celBandContrast?: number;
  /** Windward rough-flank snow clinging / rime multiplier in [0.0, 1.0]. Default 0.32. */
  readonly sideCling?: number;
  /** Cliff/facade top cornice overhang, mid-wall boulder shelf support & basal bank in [0.0, 1.0]. Default 0.52. */
  readonly cliffDrape?: number;
  /** Ground micro-relief ridge-to-valley arrival contrast in [0.1, 0.9]. Default 0.48. */
  readonly microReliefWeight?: number;
  /** Trodden path & paved road center resistance in [0.0, 1.0]. Default 0.54. */
  readonly roadClearance?: number;
}

export interface PhasePresetConfig {
  readonly id: PhasePresetId | string;
  readonly name: string;
  readonly affinity: GeometricAffinityWeights;
  /** Declarative 2.5D phase operators and micro-operator flags (`MK_Grass`, `MK_Drip`, `MK_Fracture`). */
  readonly operators?: PhaseOperatorsConfig;
  /** Optional 2.5D surface & facade customization weights. */
  readonly surface?: PhaseSurfaceConfig;
  /** 5-tone material palette ramp from shadow (0) to highlight (4). */
  readonly overlayRamp: readonly [Rgba, Rgba, Rgba, Rgba, Rgba];
  /** 5-tone water freeze / transformation palette ramp. */
  readonly waterRamp: readonly [Rgba, Rgba, Rgba, Rgba, Rgba];
  /** 1px advancing front rim color (ice rim, glowing ember, magic ring). */
  readonly rimColor: Rgba;
  /** Overhang filament (icicle / hanging vine) color. */
  readonly overhangColor: Rgba;
  /** Oklab base palette adaptation: [deltaL, chromaScale, hueTargetRad, hueBlend]. */
  readonly baseOklabShift: readonly [number, number, number, number];
  /** Color for firefly and ember particles and the tint of firefly point lighting. */
  readonly glowColor: Rgba;
  readonly particleKind: ParticleKind;
  readonly enableSandpileSlide: boolean;
  readonly enableOverhangFilaments: boolean;
  readonly erodeOnFinalStage: boolean;
}

export interface PhaseBakeOptions {
  readonly preset?: PhasePresetId | PhasePresetConfig;
  /** Wind / incoming precipitation azimuth in degrees (0 = from right, 90 = straight down/calm, 135 = from top-left, 180 = from left). Default 135. */
  readonly windAngle?: number;
  /**
   * Dimensionless wind-to-gravity strength in [0, 1] controlling prevailing incoming precipitation bias,
   * cross-layer shadow slant, windward shoulder/flank clinging, and particle drift.
   * `0` = strict calm vertical fall; default `0.35` (natural breeze with diffuse turbulent scatter).
   */
  readonly windStrength?: number;
  /**
   * Dimensionless ambient turbulent scatter in [0, 1] controlling how diffuse vs collimated snowfall is.
   * Higher values spread snow naturally across both windward and leeward slopes while prevailing wind
   * acts as a smooth directional bias (like diffuse illumination). Default `0.68`.
   */
  readonly windScatter?: number;
  /**
   * Optional custom ground-truth painted light azimuth in degrees (0 = right, 90 = top, 135 = top-left),
   * independent of `windAngle` and gravity. Passed directly to `@xprite/lighter` normal reconstruction and shading.
   * When omitted, `@xprite/lighter` automatically estimates light direction from contour shading.
   */
  readonly paintedLightAngle?: number;
  /** Optional painted-light influence in [0, 100] passed to `@xprite/lighter`. Default 60. */
  readonly paintedLightInfluence?: number;
  /** Projection for incident visibility. In a single Auto image, Auto treats disconnected sprites
   * as independent receivers. SideView places them in a shared elevation for casting shadows. */
  readonly projection?: SceneProjection;
  /** Enable cross-layer 2.5D shelter, contact AO, and inner-shoreline SDF coupling. Default true. */
  readonly layeredCoupling?: boolean;
  /** Enable sandpile repose sliding, valley bridging, outline-lifting extrusion, and overhang filaments. Default true. */
  readonly morphology?: boolean;
  /** Enable toroidal periodic boundary wrapping for seamless tilemaps. Default false. */
  readonly toroidal?: boolean;
  /** Harmonize the 5-tone overlay ramp with the input artwork's Oklab color temperature. Default false. */
  readonly adaptiveRamp?: boolean;
  /** Optional per-scene or interactive 2.5D surface & facade customization overrides. */
  readonly surface?: PhaseSurfaceConfig;
  /** Deterministic random salt offset. Default 0. */
  readonly seed?: number;
}
