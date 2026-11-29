import {
  SceneProjection,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
} from "../base/types/index.js";
import { computeWindShelterAndAo } from "./footprint.js";
import { computeLayerIncidentOcclusion } from "./incident-occlusion.js";
import { computeTerrainAndShorelineMasks } from "./shoreline.js";
import {
  DEFAULT_WIND_SCATTER,
  DEFAULT_WIND_STRENGTH,
  resolveIncidentSnowSlope,
} from "./wind.js";

export { DEFAULT_WIND_SCATTER, DEFAULT_WIND_STRENGTH, resolveIncidentSnowSlope };

/**
 * Compute Cross-Layer 2.5D Spatial Coupling across the layer stack:
 * 1. Ground-Plane Projected 2.5D Wind/Light Shelter (`shelter`) cast from the 2.5D ground footprints
 *    of Canopy & Prop layers onto lower layers, smoothed in O(N) via separable integral box filter.
 * 2. Cross-layer Ground Contact Ambient Occlusion (`contactAo`) around object bases.
 * 3. Cross-layer Shoreline Exact Euclidean Distance Field (`shoreDistance`) in O(N) via Meijster EDT,
 *    treating `WaterProp` layers (e.g. rocks, shrines, piers inside water) as inner shorelines.
 * 4. Projection-aware O(L * W * H) directional incident occlusion across higher-Z solid layers.
 */
export function computeCrossLayerCoupling(
  layers: readonly LayerGBuffer25D[],
  windAngleDeg: number,
  enabled = true,
  toroidal = false,
  projection: SceneProjection = SceneProjection.Auto,
  windStrength = DEFAULT_WIND_STRENGTH,
): CrossLayerCoupling {
  const width = layers[0].width;
  const height = layers[0].height;
  const count = width * height;

  const terrain = computeTerrainAndShorelineMasks(layers, enabled, toroidal);

  let shelter: Float32Array = new Float32Array(count);
  let contactAo: Float32Array = terrain.contactAo;
  if (enabled) {
    const shaded = computeWindShelterAndAo(
      width,
      height,
      terrain.footprintStrength,
      terrain.contactAo,
      windAngleDeg,
      windStrength,
      toroidal,
    );
    shelter = shaded.shelter;
    contactAo = shaded.contactAo;
  }

  const occlusion = computeLayerIncidentOcclusion(
    layers,
    terrain.groundMask,
    terrain.waterMask,
    projection,
    windAngleDeg,
    windStrength,
    enabled,
    toroidal,
  );

  return {
    width,
    height,
    shelter,
    contactAo,
    pathMask: terrain.pathMask,
    groundMask: terrain.groundMask,
    groundSupportEdge: terrain.groundSupportEdge,
    waterMask: terrain.waterMask,
    shoreDistance: terrain.shoreDistance,
    maxShoreDistance: terrain.maxShoreDistance,
    projection: occlusion.projection,
    layerIncidentOcclusion: occlusion.layerIncidentOcclusion,
    sideViewMaxOccluderZ: occlusion.sideViewMaxOccluderZ,
  };
}
