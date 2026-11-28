import type { PhasePresetConfig } from "./config.js";
import type { LayerRole } from "./enums.js";
import type { CrossLayerCoupling, LayerGBuffer25D, PixelBuffer, Rgba } from "./geometry.js";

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
