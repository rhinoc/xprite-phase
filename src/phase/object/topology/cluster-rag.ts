import type { LayerGBuffer25D } from "../../../base/types/index.js";
import type { PropComponentsResult } from "./components.js";

/**
 * Region Adjacency Graph (RAG) built over `@xprite/lighter`'s native 4-connected pixel-art clusters
 * (`layer.labels` / `layer.clusters`). Provides O(W * H) per-cluster photometry, continuous geometric
 * normals, open-sky exposure, outline-seamed vertical adjacency, and enclosed-inset topology.
 */
export interface PropClusterRAG {
  readonly clusterCount: number;
  readonly clusterCompId: Int32Array;
  readonly clusterArea: Int32Array;
  readonly clusterIsOutline: Uint8Array;
  readonly clusterMinX: Uint16Array;
  readonly clusterMaxX: Uint16Array;
  readonly clusterMinY: Uint16Array;
  readonly clusterMaxY: Uint16Array;
  readonly clusterMeanL: Float32Array;
  readonly clusterMeanA: Float32Array;
  readonly clusterMeanB: Float32Array;
  readonly clusterMeanLum: Float32Array;
  readonly clusterMeanGeomNy: Float32Array;
  /** Fraction of cluster's horizontal columns directly exposed to open sky (or via 1px outline). */
  readonly clusterTopSkyFrac: Float32Array;
  /** Fraction of cluster's horizontal columns bordered ABOVE by an outline seam under same-comp solid. */
  readonly clusterAboveSeamFrac: Float32Array;
  /** Fraction of cluster's horizontal columns bordered BELOW by an outline seam over same-comp solid. */
  readonly clusterBelowSeamFrac: Float32Array;
  /** Column-weighted mean luminance of same-component non-outline clusters directly above / below (`-1` if none). */
  readonly clusterAboveMeanLum: Float32Array;
  readonly clusterBelowMeanLum: Float32Array;
  /** 1 if this non-outline interior cluster is enclosed left & right by darker flatter wall clusters (e.g. window/plaque). */
  readonly clusterEnclosedInset: Uint8Array;
  /** Undirected intra-component adjacency lists for non-outline clusters (each entry encodes neighbor id & seam flag). */
  readonly neighbors: ReadonlyArray<
    ReadonlyArray<{
      readonly to: number;
      readonly shared: number;
      readonly seamed: number;
      readonly vertical: boolean;
    }>
  >;
}

/**
 * Pass 5: Build the O(W * H) Cluster Region Adjacency Graph (RAG) directly over
 * `@xprite/lighter`'s `layer.labels` and `layer.clusters`.
 */
export function buildPropClusterRAG(
  layer: LayerGBuffer25D,
  comps: PropComponentsResult,
  topBorderFullBleed: boolean,
  croppedTopCol: Uint8Array,
): PropClusterRAG {
  const {
    width,
    height,
    foreground,
    luminance,
    pixL,
    pixA,
    pixB,
    thinOutline,
    geomNormalY,
    labels,
    clusters,
  } = layer;
  const { compMap, compMinX, compMaxX } = comps;

  const clusterCount = clusters.length;
  const clusterCompId = new Int32Array(clusterCount).fill(-1);
  const clusterArea = new Int32Array(clusterCount);
  const clusterIsOutline = new Uint8Array(clusterCount);
  const clusterMinX = new Uint16Array(clusterCount).fill(width);
  const clusterMaxX = new Uint16Array(clusterCount);
  const clusterMinY = new Uint16Array(clusterCount).fill(height);
  const clusterMaxY = new Uint16Array(clusterCount);
  const clusterMeanL = new Float32Array(clusterCount);
  const clusterMeanA = new Float32Array(clusterCount);
  const clusterMeanB = new Float32Array(clusterCount);
  const clusterMeanLum = new Float32Array(clusterCount);
  const clusterMeanGeomNy = new Float32Array(clusterCount);
  const clusterTopSkyFrac = new Float32Array(clusterCount);
  const clusterAboveSeamFrac = new Float32Array(clusterCount);
  const clusterBelowSeamFrac = new Float32Array(clusterCount);
  const clusterAboveMeanLum = new Float32Array(clusterCount).fill(-1);
  const clusterBelowMeanLum = new Float32Array(clusterCount).fill(-1);
  const clusterEnclosedInset = new Uint8Array(clusterCount);
  const neighbors: Array<
    Array<{ readonly to: number; readonly shared: number; readonly seamed: number; readonly vertical: boolean }>
  > = Array.from({ length: clusterCount }, () => []);

  if (clusterCount > 0) {
    const cNonOutArea = new Int32Array(clusterCount);
    const cSumL = new Float64Array(clusterCount);
    const cSumA = new Float64Array(clusterCount);
    const cSumB = new Float64Array(clusterCount);
    const cSumLum = new Float64Array(clusterCount);
    const cSumGny = new Float64Array(clusterCount);

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;
        const c = labels[i];
        if (c < 0 || c >= clusterCount) continue;
        clusterArea[c]++;
        if (x < clusterMinX[c]) clusterMinX[c] = x;
        if (x > clusterMaxX[c]) clusterMaxX[c] = x;
        if (y < clusterMinY[c]) clusterMinY[c] = y;
        if (y > clusterMaxY[c]) clusterMaxY[c] = y;
        cSumL[c] += pixL[i];
        cSumA[c] += pixA[i];
        cSumB[c] += pixB[i];
        cSumLum[c] += luminance[i];
        cSumGny[c] += geomNormalY[i];
        if (!thinOutline[i]) {
          cNonOutArea[c]++;
          if (clusterCompId[c] < 0) clusterCompId[c] = compMap[i];
        } else if (clusterCompId[c] < 0) {
          clusterCompId[c] = compMap[i];
        }
      }
    }

    for (let c = 0; c < clusterCount; c++) {
      const area = Math.max(1, clusterArea[c]);
      clusterMeanL[c] = cSumL[c] / area;
      clusterMeanA[c] = cSumA[c] / area;
      clusterMeanB[c] = cSumB[c] / area;
      clusterMeanLum[c] = cSumLum[c] / area;
      clusterMeanGeomNy[c] = cSumGny[c] / area;
      if (cNonOutArea[c] * 4 < clusterArea[c]) {
        clusterIsOutline[c] = 1;
      }
    }

    const skyCols = new Int32Array(clusterCount);
    const aboveSeamCols = new Int32Array(clusterCount);
    const belowSeamCols = new Int32Array(clusterCount);
    const aboveLumSum = new Float64Array(clusterCount);
    const aboveLSum = new Float64Array(clusterCount);
    const aboveASum = new Float64Array(clusterCount);
    const aboveBSum = new Float64Array(clusterCount);
    const aboveLumWeight = new Int32Array(clusterCount);
    const belowLumSum = new Float64Array(clusterCount);
    const belowLSum = new Float64Array(clusterCount);
    const belowASum = new Float64Array(clusterCount);
    const belowBSum = new Float64Array(clusterCount);
    const belowLumWeight = new Int32Array(clusterCount);
    const hasDarkerLeft = new Uint8Array(clusterCount);
    const hasDarkerRight = new Uint8Array(clusterCount);
    const vertEdgeMap = new Map<number, { shared: number; seamed: number }>();
    const horizEdgeMap = new Map<number, { shared: number; seamed: number }>();
    const stride = clusterCount;

    const addEdge = (
      map: Map<number, { shared: number; seamed: number }>,
      a: number,
      b: number,
      seamed: boolean,
    ): void => {
      const key = a * stride + b;
      let rec = map.get(key);
      if (!rec) {
        rec = { shared: 0, seamed: 0 };
        map.set(key, rec);
      }
      rec.shared++;
      if (seamed) rec.seamed++;
    };

    const colFirstFgY = new Int32Array(width).fill(-1);
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) {
        if (foreground[y * width + x]) {
          colFirstFgY[x] = y;
          break;
        }
      }
    }

    const lastSkyCol = new Int32Array(clusterCount).fill(-1);
    const lastAboveSeamCol = new Int32Array(clusterCount).fill(-1);
    const lastBelowSeamCol = new Int32Array(clusterCount).fill(-1);

    for (let x = 0; x < width; x++) {
      const firstFgY = colFirstFgY[x];
      const colCroppedAtTop = firstFgY === 0 && (croppedTopCol[x] === 1 || topBorderFullBleed);
      for (let y = 0; y < height; y++) {
        const i = y * width + x;
        if (!foreground[i] || thinOutline[i]) continue;
        const c = labels[i];
        if (c < 0 || c >= clusterCount || clusterIsOutline[c]) continue;
        const cid = compMap[i];

        const sameAbove =
          y > 0 && foreground[i - width] && !thinOutline[i - width] && labels[i - width] === c;
        if (!sameAbove) {
          let isTrueOpenSky = false;
          if (!colCroppedAtTop && firstFgY >= 0 && y >= firstFgY && y - firstFgY <= 2) {
            isTrueOpenSky = true;
            for (let sy = firstFgY; sy < y; sy++) {
              if (!thinOutline[sy * width + x]) {
                isTrueOpenSky = false;
                break;
              }
            }
          }
          if (isTrueOpenSky) {
            if (lastSkyCol[c] !== x) {
              lastSkyCol[c] = x;
              skyCols[c]++;
            }
          } else if (y > 0 && foreground[i - width]) {
            let crossedOutline = false;
            let uy = y - 1;
            let steps = 0;
            while (uy >= 0 && steps < 2 && foreground[uy * width + x] && thinOutline[uy * width + x]) {
              crossedOutline = true;
              uy--;
              steps++;
            }
            if (uy >= 0) {
              const ui = uy * width + x;
              if (foreground[ui] && !thinOutline[ui] && compMap[ui] === cid) {
                const uc = labels[ui];
                if (uc >= 0 && uc < clusterCount && uc !== c && !clusterIsOutline[uc]) {
                  if (crossedOutline && lastAboveSeamCol[c] !== x) {
                    lastAboveSeamCol[c] = x;
                    aboveSeamCols[c]++;
                  }
                  aboveLumSum[c] += clusterMeanLum[uc];
                  aboveLSum[c] += clusterMeanL[uc];
                  aboveASum[c] += clusterMeanA[uc];
                  aboveBSum[c] += clusterMeanB[uc];
                  aboveLumWeight[c]++;
                }
              }
            }
          }
        }

        const sameBelow =
          y + 1 < height &&
          foreground[i + width] &&
          !thinOutline[i + width] &&
          labels[i + width] === c;
        if (!sameBelow && y + 1 < height && foreground[i + width]) {
          let crossedOutline = false;
          let dy = y + 1;
          let steps = 0;
          while (dy < height && steps < 2 && foreground[dy * width + x] && thinOutline[dy * width + x]) {
            crossedOutline = true;
            dy++;
            steps++;
          }
          if (dy < height) {
            const di = dy * width + x;
            if (foreground[di] && !thinOutline[di] && compMap[di] === cid) {
              const dc = labels[di];
              if (dc >= 0 && dc < clusterCount && dc !== c && !clusterIsOutline[dc]) {
                if (crossedOutline && lastBelowSeamCol[c] !== x) {
                  lastBelowSeamCol[c] = x;
                  belowSeamCols[c]++;
                }
                belowLumSum[c] += clusterMeanLum[dc];
                belowLSum[c] += clusterMeanL[dc];
                belowASum[c] += clusterMeanA[dc];
                belowBSum[c] += clusterMeanB[dc];
                belowLumWeight[c]++;
                const lo = c < dc ? c : dc;
                const hi = c < dc ? dc : c;
                addEdge(vertEdgeMap, lo, hi, crossedOutline);
              }
            }
          }
        }

        if (x + 1 < width && foreground[i + 1]) {
          const sameRight = !thinOutline[i + 1] && labels[i + 1] === c;
          if (!sameRight) {
            let crossedOutline = false;
            let rx = x + 1;
            let steps = 0;
            while (rx < width && steps < 2 && foreground[y * width + rx] && thinOutline[y * width + rx]) {
              crossedOutline = true;
              rx++;
              steps++;
            }
            if (rx < width) {
              const ri = y * width + rx;
              if (foreground[ri] && !thinOutline[ri] && compMap[ri] === cid) {
                const rc = labels[ri];
                if (rc >= 0 && rc < clusterCount && rc !== c && !clusterIsOutline[rc]) {
                  const lo = c < rc ? c : rc;
                  const hi = c < rc ? rc : c;
                  addEdge(horizEdgeMap, lo, hi, crossedOutline);
                  if (
                    clusterMeanLum[rc] < clusterMeanLum[c] - 0.10 &&
                    Math.abs(clusterMeanGeomNy[rc]) < 0.22
                  ) {
                    hasDarkerRight[c] = 1;
                  }
                  if (
                    clusterMeanLum[c] < clusterMeanLum[rc] - 0.10 &&
                    Math.abs(clusterMeanGeomNy[c]) < 0.22
                  ) {
                    hasDarkerLeft[rc] = 1;
                  }
                }
              }
            }
          }
        }
      }
    }

    for (const [key, rec] of vertEdgeMap) {
      const a = Math.floor(key / stride);
      const b = key - a * stride;
      neighbors[a].push({ to: b, shared: rec.shared, seamed: rec.seamed, vertical: true });
      neighbors[b].push({ to: a, shared: rec.shared, seamed: rec.seamed, vertical: true });
    }
    for (const [key, rec] of horizEdgeMap) {
      const a = Math.floor(key / stride);
      const b = key - a * stride;
      neighbors[a].push({ to: b, shared: rec.shared, seamed: rec.seamed, vertical: false });
      neighbors[b].push({ to: a, shared: rec.shared, seamed: rec.seamed, vertical: false });
    }

    for (let c = 0; c < clusterCount; c++) {
      if (clusterArea[c] === 0 || clusterIsOutline[c]) continue;
      const spanX = Math.max(1, clusterMaxX[c] - clusterMinX[c] + 1);
      clusterTopSkyFrac[c] = Math.min(1, skyCols[c] / spanX);
      clusterAboveSeamFrac[c] = Math.min(1, aboveSeamCols[c] / spanX);
      clusterBelowSeamFrac[c] = Math.min(1, belowSeamCols[c] / spanX);
      if (aboveLumWeight[c] > 0) clusterAboveMeanLum[c] = aboveLumSum[c] / aboveLumWeight[c];
      if (belowLumWeight[c] > 0) clusterBelowMeanLum[c] = belowLumSum[c] / belowLumWeight[c];
      const cid = clusterCompId[c];
      const compW = cid >= 0 ? Math.max(1, compMaxX[cid] - compMinX[cid] + 1) : width;
      let sameWallAboveAndBelow = true;
      if (aboveLumWeight[c] > 0 && belowLumWeight[c] > 0) {
        const aL = aboveLSum[c] / aboveLumWeight[c];
        const aA = aboveASum[c] / aboveLumWeight[c];
        const aB = aboveBSum[c] / aboveLumWeight[c];
        const bL = belowLSum[c] / belowLumWeight[c];
        const bA = belowASum[c] / belowLumWeight[c];
        const bB = belowBSum[c] / belowLumWeight[c];
        const abOklabDist = Math.sqrt(0.35 * (aL - bL) ** 2 + (aA - bA) ** 2 + (aB - bB) ** 2);
        if (abOklabDist >= 0.055) {
          sameWallAboveAndBelow = false;
        }
      }
      if (
        clusterTopSkyFrac[c] === 0 &&
        hasDarkerLeft[c] === 1 &&
        hasDarkerRight[c] === 1 &&
        sameWallAboveAndBelow &&
        spanX < compW * 0.58
      ) {
        clusterEnclosedInset[c] = 1;
      }
    }
  }

  return {
    clusterCount,
    clusterCompId,
    clusterArea,
    clusterIsOutline,
    clusterMinX,
    clusterMaxX,
    clusterMinY,
    clusterMaxY,
    clusterMeanL,
    clusterMeanA,
    clusterMeanB,
    clusterMeanLum,
    clusterMeanGeomNy,
    clusterTopSkyFrac,
    clusterAboveSeamFrac,
    clusterBelowSeamFrac,
    clusterAboveMeanLum,
    clusterBelowMeanLum,
    clusterEnclosedInset,
    neighbors,
  };
}
