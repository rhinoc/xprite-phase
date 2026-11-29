import type { LayerGBuffer25D } from "../../../base/types/index.js";
import { analyzePropTopology } from "../topology/index.js";
import { analyzeSlopedContoursAndDomes } from "./contours.js";
import { analyzeStructuralFacets } from "./structural-facets.js";
import { analyzeTieredShelvesAndRims } from "./tiered-shelves.js";
import { analyzeUpperFacetsAndStems } from "./upper-facet.js";

/**
 * Purely geometric, asset-agnostic 2.5D surface intrinsic cache for any `Prop`, `Canopy`, or `WaterProp` layer.
 * Contains ONLY continuous topological, differential-geometry, photometric (Oklab), and structural-seam
 * fields — zero game-asset templates, color rules, or binary morphological class switches.
 */
export interface PropCanopySurfaceIntrinsic {
  readonly pixL: Float32Array;
  readonly pixA: Float32Array;
  readonly pixB: Float32Array;
  readonly compMap: Int32Array;
  readonly compMinX: number[];
  readonly compMaxX: number[];
  readonly compMinY: number[];
  readonly compMaxY: number[];
  readonly compCrownMaxY: Int32Array;
  readonly compPixels: number[][];
  readonly compHasInterior: Uint8Array;
  readonly compCelRank: Float32Array;
  readonly rowCelRank: Float32Array;
  readonly topRun: Uint16Array;
  readonly botRun: Uint16Array;
  readonly smoothSpanY: Float32Array;
  readonly compLedgeRows: Float32Array;
  readonly localRowRunW: Uint16Array;
  readonly topBorderFullBleed: boolean;
  readonly croppedTopCol: Uint8Array;
  readonly smoothNx: Float32Array;
  readonly smoothNy: Float32Array;
  readonly localRelief: Float32Array;
  readonly silNormalX: Float32Array;
  readonly silNormalY: Float32Array;
  readonly flankCatchiness: Float32Array;
  readonly smoothLum: Float32Array;
  readonly compMeanLum: Float32Array;
  readonly compStdLum: Float32Array;
  readonly contourEaveY: Int16Array;
  readonly contourRise: Float32Array;
  readonly contourSideFrac: Float32Array;
  readonly smoothTopDist: Float32Array;
  readonly dropFromApexMap: Float32Array;
  readonly hasDistinctLowerBody: Uint8Array;
  readonly upperFacetMatch: Float32Array;
  readonly compUpperFacetH: Uint16Array;
  readonly isNarrowSupportStem: Uint8Array;
  /** Continuous [0, 1] organic multi-lobe / tiered crown relief field. */
  readonly compFoliageField: Float32Array;
  /** Continuous [0, 1] conical apex taper within a foliated crown. */
  readonly compApexTaper: Float32Array;
  /** Continuous [0, 1] unbroken curved 3D volume continuity. */
  readonly compCurvedVolume: Float32Array;
  readonly bandMeanLum: Float32Array;
  readonly bandStdLum: Float32Array;
  readonly tierRunMap: Float32Array;
  readonly validCapRimMask: Uint8Array;
  readonly hasLowerFacadeSeam: Uint8Array;
  readonly seamShelf: Uint8Array;
  readonly structuralBarrier: Uint8Array;
}

/**
 * Precompute per-layer Oklab color, topological connected components, edge-preserving smoothed normals,
 * sloped upper-contour geometry, structural seam facets, and tiered shelf ridges.
 * Cached per layer across interactive parameter/preset/wind changes.
 */
export function analyzePropCanopySurfaceIntrinsic(
  layer: LayerGBuffer25D,
): PropCanopySurfaceIntrinsic {
  const topo = analyzePropTopology(layer);
  const facets = analyzeUpperFacetsAndStems(layer, topo);
  const contours = analyzeSlopedContoursAndDomes(layer, topo);
  const { hasLowerFacadeSeam, seamShelf, structuralBarrier } = analyzeStructuralFacets(
    layer,
    topo,
    facets,
  );
  const shelves = analyzeTieredShelvesAndRims(layer, topo, facets);

  return {
    pixL: topo.pixL,
    pixA: topo.pixA,
    pixB: topo.pixB,
    compMap: topo.compMap,
    compMinX: topo.compMinX,
    compMaxX: topo.compMaxX,
    compMinY: topo.compMinY,
    compMaxY: topo.compMaxY,
    compCrownMaxY: facets.compCrownMaxY,
    compPixels: topo.compPixels,
    compHasInterior: topo.compHasInterior,
    compCelRank: topo.compCelRank,
    rowCelRank: topo.rowCelRank,
    topRun: topo.topRun,
    botRun: topo.botRun,
    smoothSpanY: topo.smoothSpanY,
    compLedgeRows: topo.compLedgeRows,
    localRowRunW: topo.localRowRunW,
    topBorderFullBleed: topo.topBorderFullBleed,
    croppedTopCol: topo.croppedTopCol,
    smoothNx: topo.smoothNx,
    smoothNy: topo.smoothNy,
    localRelief: topo.localRelief,
    silNormalX: topo.silNormalX,
    silNormalY: topo.silNormalY,
    flankCatchiness: topo.flankCatchiness,
    smoothLum: topo.smoothLum,
    compMeanLum: topo.compMeanLum,
    compStdLum: topo.compStdLum,
    contourEaveY: contours.contourEaveY,
    contourRise: contours.contourRise,
    contourSideFrac: contours.contourSideFrac,
    smoothTopDist: contours.smoothTopDist,
    dropFromApexMap: contours.dropFromApexMap,
    hasDistinctLowerBody: facets.hasDistinctLowerBody,
    upperFacetMatch: facets.upperFacetMatch,
    compUpperFacetH: facets.compUpperFacetH,
    isNarrowSupportStem: facets.isNarrowSupportStem,
    compFoliageField: facets.compFoliageField,
    compApexTaper: facets.compApexTaper,
    compCurvedVolume: facets.compCurvedVolume,
    bandMeanLum: shelves.bandMeanLum,
    bandStdLum: shelves.bandStdLum,
    tierRunMap: shelves.tierRunMap,
    validCapRimMask: shelves.validCapRimMask,
    hasLowerFacadeSeam,
    seamShelf,
    structuralBarrier,
  };
}
