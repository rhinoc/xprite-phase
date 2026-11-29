import type { LayerGBuffer25D } from "../../../base/types/index.js";
import { buildPropClusterRAG, type PropClusterRAG } from "./cluster-rag.js";
import { computeInteriorComponents } from "./components.js";
import { computeRunsNormalsAndCel } from "./runs-and-normals.js";

export type { PropClusterRAG };

/**
 * Low-level topological, photometric (Oklab), run-length, differential-geometry,
 * and `@xprite/lighter` cluster RAG precomputation for a `Prop`, `Canopy`, or `WaterProp` layer.
 */
export interface PropTopologyIntrinsic {
  readonly pixL: Float32Array;
  readonly pixA: Float32Array;
  readonly pixB: Float32Array;
  readonly rawComp: Int32Array;
  readonly numRaw: number;
  readonly rawArea: number[];
  readonly rawMinX: number[];
  readonly rawMaxX: number[];
  readonly rawMinY: number[];
  readonly rawMaxY: number[];
  readonly rawSumL: Float64Array;
  readonly rawStdLum: Float32Array;
  readonly rawOwnerCid: Int32Array;
  readonly compMap: Int32Array;
  readonly nextCid: number;
  readonly compMinX: number[];
  readonly compMaxX: number[];
  readonly compMinY: number[];
  readonly compMaxY: number[];
  readonly compPixels: number[][];
  readonly compHasInterior: Uint8Array;
  readonly compCelRank: Float32Array;
  readonly rowCelRank: Float32Array;
  readonly topRun: Uint16Array;
  readonly botRun: Uint16Array;
  readonly smoothSpanY: Float32Array;
  readonly compLedgeRows: Float32Array;
  readonly localRowRunW: Uint16Array;
  readonly localRowMidX: Uint16Array;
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
  readonly clusterRag: PropClusterRAG;
}

export function analyzePropTopology(layer: LayerGBuffer25D): PropTopologyIntrinsic {
  const {
    width,
    height,
    foreground,
    luminance,
    minLuminance,
    luminanceRange,
    pixL,
    pixA,
    pixB,
    paintedLightSignal,
  } = layer;
  const count = width * height;
  const celScore = new Float32Array(count);

  let topRowFg = 0;
  for (let x = 0; x < width; x++) {
    if (foreground[x]) topRowFg++;
  }
  const topBorderFullBleed = topRowFg >= width * 0.85;
  const minCroppedRun = Math.max(16, Math.round(width * 0.45));
  const croppedTopCol = new Uint8Array(width);
  for (let x = 0; x < width; ) {
    if (!foreground[x]) {
      x++;
      continue;
    }
    const start = x;
    while (x < width && foreground[x]) x++;
    if (x - start >= minCroppedRun) {
      for (let rx = start; rx < x; rx++) croppedTopCol[rx] = 1;
    }
  }

  for (let i = 0; i < count; i++) {
    if (!foreground[i]) continue;
    const relL = Math.max(0, Math.min(1, (luminance[i] - minLuminance) / luminanceRange));
    const lit = Math.max(0, Math.min(1, 0.5 + paintedLightSignal[i] * 3.2));
    celScore[i] = 0.62 * relL + 0.38 * lit;
  }

  const comps = computeInteriorComponents(layer);
  const runs = computeRunsNormalsAndCel(layer, comps, topBorderFullBleed, celScore);
  const clusterRag = buildPropClusterRAG(layer, comps, topBorderFullBleed, croppedTopCol);

  return {
    pixL,
    pixA,
    pixB,
    ...comps,
    ...runs,
    topBorderFullBleed,
    croppedTopCol,
    clusterRag,
  };
}
