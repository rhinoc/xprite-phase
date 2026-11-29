/** Per-pixel participation in a phase. Catch supplies an upward contact on an object. */
export enum PhaseMaskHint {
  Exclude = 0,
  Auto = 1,
  Catch = 2,
}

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
  AutumnLeaves = "autumn-leaves",
  DesertSand = "desert-sand",
  NightRain = "night-rain",
  VolcanicAsh = "volcanic-ash",
  ForestMoss = "forest-moss",
  StonePetrify = "stone-petrify",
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
  /** Scene-coupled ground-contact trigger + upward buoyancy-driven pyrolysis & brick-cell ash erosion. */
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

/** Bit flags packed into the B channel of the exported RGBA8 PhaseMap texture. */
export enum PhaseMapFlag {
  None = 0,
  StageMask = 0x07,
  LiftedOutline = 0x10,
  ExtrudedCap = 0x20,
  OverhangFilament = 0x40,
  ErodeOnFinalStage = 0x80,
}
