import type { PixelBuffer, Point, Rgba } from "@xprite/lighter";

export type { PixelBuffer, Point, Rgba };

export enum LayerRole {
  Backdrop = "backdrop",
  Ground = "ground",
  Water = "water",
  Path = "path",
  WaterProp = "water-prop",
  Prop = "prop",
  Canopy = "canopy",
  Auto = "auto",
}

/**
 * Scene camera projection governing how cross-layer incident occlusion propagates:
 * - `Auto`: infers `TopDown` when declared `Ground`/`Water` covers a full-canvas terrain plane, else `SideView`.
 * - `SideView`: coplanar elevation view where screen `-Y` is vertical height `+Z` (unbounded parallel incident rays).
 * - `TopDown`: oblique 2.5D map view where screen `Y` mixes ground-Y and height-Z (direct overlap + bounded 2.5D footprint shadows).
 */
export enum SceneProjection {
  Auto = "auto",
  SideView = "side-view",
  TopDown = "top-down",
}

export enum PhasePresetId {
  WinterSnow = "winter-snow",
  SpringSakura = "spring-sakura",
  AutumnGolden = "autumn-golden",
  DesertSandstorm = "desert-sandstorm",
  NeonRain = "neon-rain",
  VolcanicAsh = "volcanic-ash",
  CavityMoss = "cavity-moss",
  GeodesicPetrify = "geodesic-petrify",
  EmberDissolve = "ember-dissolve",
}

export enum ExtrudeKind {
  None = 0,
  LiftedOutline = 1,
  ExtrudedCap = 2,
  OverhangFilament = 3,
  SurfaceTuft = 4,
}

export enum ParticleKind {
  None = "none",
  Snow = "snow",
  Sakura = "sakura",
  AutumnLeaf = "autumn-leaf",
  Firefly = "firefly",
  Ember = "ember",
  Sand = "sand",
  Rain = "rain",
}

/**
 * Declarative 2.5D ground & path phase-field operator modes (inspired by Pixel Composer's modular MKFX operators).
 */
export enum GroundPhaseMode {
  /** Fearing (2000) continuous micro-relief snow blanket, 3D cliff cornices & hoarfrost fringe. */
  CryoBlanket = "cryo-blanket",
  /** Desbenoit et al. (2004) discrete wind-eddy petal / fallen leaf clusters in shelter & AO traps. */
  FoliarLitter = "foliar-litter",
  /** Jensen et al. (1999) porous wet surface darkening, micro-relief water film & Fresnel wet specular sheen. */
  PorousWetFilm = "porous-wet-film",
  /** Cohesive forest bryophyte carpet nucleating from stone mortar grooves, shoreline banks & turf hollows. */
  BryophyteCarpet = "bryophyte-carpet",
  /** Bagnold (1941) C^2 wind-swept aeolian sand expanse & leeward obstacle sandbanks. */
  AeolianSand = "aeolian-sand",
  /** Stora et al. (1999) shoreline-radiating incandescent magma fault fissures + 3D volcanic pumice-ash blanket. */
  TephraCaldera = "tephra-caldera",
  /** 2D spatial geodesic wavefront with chiselled stone relief & mineral fracture veins. */
  GeodesicWavefront = "geodesic-wavefront",
  /** Pirk et al. (2017) 2D spatial combustion wavefront with pre-char scorch zone, blackbody flame & ember ash bed. */
  PyrolysisWavefront = "pyrolysis-wavefront",
}

/**
 * Declarative 2.5D prop, building & tree canopy phase-field operator modes.
 */
export enum PropPhaseMode {
  /** Top-down roof gable arch, dome-step tree crown & bough cushions, and foundation banks (snow / volcanic ash). */
  TopBlanket = "top-blanket",
  /** Mochizuki et al. (2007) botanical crown chlorophyll-to-blossom/autumn pigment senescence + roof-ledge litter. */
  FoliarSenescence = "foliar-senescence",
  /** Jensen et al. (1999) 1px upward wet Fresnel specular ridge glints + basal capillary rising damp. */
  FresnelWetSheen = "fresnel-wet-sheen",
  /** Epiphytic tree bough moss, hanging tendrils, upward pixel moss tufts (`MK_Grass`) & ruin overgrowth. */
  EpiphyticMoss = "epiphytic-moss",
  /** Wedge-shaped leeward basal sandbanks & windward roof/bough sand dusting. */
  AeolianDrift = "aeolian-drift",
  /** Scene-coupled ground-contact trigger + upward geodesic petrification climb & mineral fracture veins. */
  UpwardPetrify = "upward-petrify",
  /** Scene-coupled ground-contact trigger + upward thermal buoyancy pyrolysis climb & brick-cell ash erosion. */
  UpwardPyrolysis = "upward-pyrolysis",
}

/**
 * Declarative 2.5D water-body phase transition & surface operator modes.
 */
export enum WaterPhaseMode {
  /** Centripetal Stefan shoreline ice freezing with advancing rim & branching ice fractures. */
  StefanFreeze = "stefan-freeze",
  /** Liquid water with discrete floating petal rafts or drifting autumn leaves near shores & eddies. */
  FloatingLitter = "floating-litter",
  /** Reflective night water with 3-stage 2.5D perspective-foreshortened raindrop impact ripples (`MK_Rain`). */
  RainRipples = "rain-ripples",
  /** Organic shoreline moss & duckweed mat encroaching from the bank while keeping center pond liquid. */
  ShorelineMat = "shoreline-mat",
  /** Receding drought shoreline exposing sun-baked cracked mud/salt flats while preserving center oasis water. */
  DroughtRecession = "drought-recession",
  /** Solidifying obsidian basalt crust plates fractured by 3-tier incandescent magma veins. */
  MagmaCrust = "magma-crust",
  /** Continuous 2D spatial wavefront across water synchronized with ground wavefront. */
  SynchronizedWavefront = "synchronized-wavefront",
}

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

/** Bit flags packed into the B channel of the exported RGBA8 PhaseMap texture. */
export enum PhaseMapFlag {
  None = 0,
  StageMask = 0x07,
  GlareStreak = 0x08,
  LiftedOutline = 0x10,
  ExtrudedCap = 0x20,
  OverhangFilament = 0x40,
  ErodeOnFinalStage = 0x80,
}

export interface SceneLayerInput {
  readonly id: string;
  readonly name?: string;
  readonly role?: LayerRole;
  readonly zIndex?: number;
  readonly visible?: boolean;
  /** Optional explicit grounded contact hint (`true`: resting on ground, `false`: floating/airborne). */
  readonly grounded?: boolean;
  /** Optional per-layer custom painted-light azimuth override in degrees (0 = right, 90 = top, 135 = top-left). */
  readonly paintedLightAngle?: number;
  /** Optional per-layer painted-light influence in [0, 100] passed to `@xprite/lighter`. */
  readonly paintedLightInfluence?: number;
  /** Optional caller-declared per-pixel participation mask (`1` = active material, `0` = excluded/inert). */
  readonly phaseMask?: Uint8Array;
  readonly pixels: PixelBuffer;
}

export interface ClusterRegion {
  readonly id: number;
  readonly pixels: readonly number[];
  readonly luminance: number;
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly centroidX: number;
  readonly centroidY: number;
  readonly spanY: number;
}

/** Reconstructed 2.5D Intrinsic Geometry Buffer for a single pixel layer. */
export interface LayerGBuffer25D {
  readonly id: string;
  readonly name: string;
  readonly role: LayerRole;
  readonly zIndex: number;
  readonly visible: boolean;
  readonly grounded?: boolean;
  readonly phaseMask?: Uint8Array;
  readonly width: number;
  readonly height: number;
  readonly pixels: PixelBuffer;
  readonly foreground: Uint8Array;
  readonly foregroundArea: number;
  readonly luminance: Float32Array;
  readonly minLuminance: number;
  readonly maxLuminance: number;
  readonly luminanceRange: number;
  /** Cached per-pixel Oklab `(L, a, b)` for foreground pixels (computed once in `reconstructLayerGBuffer25D`). */
  readonly pixL: Float32Array;
  readonly pixA: Float32Array;
  readonly pixB: Float32Array;
  readonly labels: Int32Array;
  readonly clusters: readonly ClusterRegion[];
  readonly thinOutline: Uint8Array;
  readonly dominantOutlineColor: Rgba;
  readonly silhouetteDistance: Float32Array;
  readonly paintedLightSignal: Float32Array;
  /** Auto-estimated painted-light azimuth from `@xprite/lighter` in degrees, or null when inconclusive. */
  readonly estimatedLightAngle: number | null;
  /** Goodness-of-fit confidence in [0, 1] for `estimatedLightAngle` from `@xprite/lighter` (0 when unavailable). */
  readonly estimatedLightFit: number;
  /** Effective artwork light azimuth in degrees (explicit custom override ?? auto-estimated ?? scene consensus ?? null), independent of wind. */
  readonly effectiveLightAngle: number | null;
  readonly heightField: Float32Array;
  /** Stylized cluster-quantized 2.5D unit normals from `@xprite/lighter` (for crisp cel/pixel lighting). */
  readonly normalX: Float32Array;
  readonly normalY: Float32Array;
  readonly normalZ: Float32Array;
  /** Continuous pre-quantization 2.5D unit geometric normals (free of 8-way cluster quantization & (0,0,1) collapse). */
  readonly geomNormalX: Float32Array;
  readonly geomNormalY: Float32Array;
  readonly geomNormalZ: Float32Array;
  /** Normal texture produced by @xprite/lighter for direct engine export. */
  readonly normalMap: PixelBuffer;
  /** Mean curvature div(N) in [-1, 1]: > 0 convex ridge, < 0 concave valley. */
  readonly curvature: Float32Array;
  /** Cavity occlusion in [0, 1] combining enclosed dark crevices and concave curvature. */
  readonly cavity: Float32Array;
  /** Vertical row distance from the nearest top silhouette or internal 2.5D clump ledge. */
  readonly ledgeRows: Float32Array;
  /** Scale-adaptive maximum cap thickness in rows derived from cluster vertical span. */
  readonly maxCapDepth: Float32Array;
  /** 1 on upward-facing 2.5D ridge pixels where falling particles can physically collide and rest. */
  readonly collisionLedge: Uint8Array;
}

/** Cross-layer 2.5D spatial coupling fields shared across the scene stack. */
export interface CrossLayerCoupling {
  readonly width: number;
  readonly height: number;
  /** 2.5D raymarched wind and overhead canopy shelter in [0, 1]. */
  readonly shelter: Float32Array;
  /** Cross-layer vertical contact ambient occlusion in [0, 1]. */
  readonly contactAo: Float32Array;
  /** Trodden path suppression mask in [0, 1]. */
  readonly pathMask: Float32Array;
  /** Combined solid ground occupancy mask (1 = LayerRole.Ground exists beneath). */
  readonly groundMask: Uint8Array;
  /** Geometric ground-surface support edge (1 = air above transitioning directly to solid ground below). */
  readonly groundSupportEdge: Uint8Array;
  /** Combined water pixel occupancy mask (1 = water). */
  readonly waterMask: Uint8Array;
  /** Exact Euclidean distance from each water pixel to nearest outer shore OR inner WaterProp. */
  readonly shoreDistance: Float32Array;
  readonly maxShoreDistance: number;
  /** Resolved scene projection used for cross-layer incident occlusion (`SideView` or `TopDown`). */
  readonly projection: SceneProjection.SideView | SceneProjection.TopDown;
  /** Per-layer directional incident occlusion in [0, 1] cast by strictly higher-Z solid layers (`Prop`/`Canopy`/`WaterProp`/`Path`). */
  readonly layerIncidentOcclusion: readonly Float32Array[];
  /**
   * Cached O(W * H) SideView maximum solid occluder `zIndex` along the incoming precipitation ray (`-Infinity` when unobstructed).
   * Null in `TopDown` projection or when coupling is disabled; reused across animation frames with zero per-frame allocation.
   */
  readonly sideViewMaxOccluderZ: Float64Array | null;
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
  /** Default dynamic torch point light color. */
  readonly torchColor: Rgba;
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
  /** Scene projection convention for cross-layer incident visibility (`Auto` | `SideView` | `TopDown`). Default `Auto`. */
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

export interface LayerPhaseBake {
  readonly layerId: string;
  readonly role: LayerRole;
  /** Discrete arrival stage (0 = never, 1..4 = active stage). */
  readonly stageMap: Uint8Array;
  /** Fine arrival quantile rank in [0..255] for smooth front rims and localized thermal melting. */
  readonly continuousRank: Uint8Array;
  /** Material tone index in [0..4], shaded via 2.5D reconstructed normals and painted-light angle. */
  readonly toneMap: Uint8Array;
  /** 1 where periodic anisotropic glare streaks occur on water/ice. */
  readonly glareMap: Uint8Array;
  /** 0 = no crack, 1..250 = normalized progression along branching fracture filaments. */
  readonly crackMap: Uint8Array;
  /** Morphological exterior extrusion type (LiftedOutline, ExtrudedCap, OverhangFilament, SurfaceTuft). */
  readonly extrudeKind: Uint8Array;
  readonly extrudeStage: Uint8Array;
  /** Continuous arrival rank in [0..255] for smooth exterior growth (inherited from supporting interior pixel). */
  readonly extrudeRank: Uint8Array;
  readonly extrudeTone: Uint8Array;
  /** 1 for pixels belonging to elevated Path components (bridges/docks spanning non-ground void, incl. shoreline abutments). */
  readonly elevatedPathMask?: Uint8Array;
  /**
   * Compact single-texture RGBA8 export for game engine shaders (Godot / Unity / WebGL):
   * R = continuousRank (0..255), G = toneIndex (0..4), B = PhaseMapFlag bits | stage, A = 255 or crack progression (200..250).
   */
  readonly phaseMapTexture: PixelBuffer;
}

export interface ScenePhaseBake {
  readonly width: number;
  readonly height: number;
  readonly preset: PhasePresetConfig;
  readonly windAngle: number;
  readonly windStrength: number;
  readonly layeredCoupling: boolean;
  readonly toroidal: boolean;
  readonly layers: readonly LayerGBuffer25D[];
  readonly coupling: CrossLayerCoupling;
  readonly bakes: readonly LayerPhaseBake[];
}

export interface ThermalLightSource {
  readonly x: number;
  readonly y: number;
  readonly z?: number;
  /** Radius in pixels within which the phase field is thermally suppressed / melted. */
  readonly meltRadius?: number;
  /** Point-light illumination radius in pixels. */
  readonly lightRadius?: number;
  readonly color?: Rgba;
  readonly intensity?: number;
}

export interface PhaseEvaluateOptions {
  /** Active discrete stage (0..4). Default 3. */
  readonly stage?: number;
  /** Continuous SDF wave / freeze front progress in [0, 1]. Default 0.75. */
  readonly frontProgress?: number;
  /** Animation timestamp in seconds for stateless particles and water sparkles. Default 0. */
  readonly time?: number;
  /** Optional loop duration in seconds so particles clear cleanly before the loop point. */
  readonly loopDuration?: number;
  /** Interactive or animated thermal point-light sources (e.g. player torch, campfire, lantern). */
  readonly thermalSources?: readonly ThermalLightSource[];
  /** Enable Oklab palette conservation LUT so base & lit pixels introduce zero non-palette stray colors. Default true. */
  readonly preservePalette?: boolean;
  /** Enable stateless 2.5D ledge-colliding particles between layers. Default true. */
  readonly particles?: boolean;
}
