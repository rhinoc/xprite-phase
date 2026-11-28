import type { PixelBuffer, Point, Rgba } from "@xprite/lighter";
import type { LayerRole, SceneProjection } from "./enums.js";

export type { PixelBuffer, Point, Rgba };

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
