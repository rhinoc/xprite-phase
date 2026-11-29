import {
  assertPixelBuffer,
  LightingMapRegionMode,
  segmentLightingMapSource,
} from "@xprite/lighter";
import { LayerRole, type PixelBuffer, type SceneLayerInput } from "../base/types/index.js";
import { rgbToOklab } from "../base/oklab-math.js";

/**
 * Normalize single-image or multi-layer scene inputs:
 * - Multi-layer input: validated and preserved verbatim.
 * - Single transparent-background image (Tier 2): passed directly as a `LayerRole.Prop`.
 * - Single opaque image with `LayerRole.Auto` (Tier 3 conservative simple-background fallback):
 *   1. Pass 1 (Exact raw-RGBA border flood-fill): isolates a border-connected exact flat-color backdrop
 *      of ANY hue/brightness (even when foreground albedo is close in Oklab, e.g. light grey on cream!).
 *   2. Pass 2 (Smooth gradient border flood-fill): handles smooth dithered/gradient backdrops (e.g. night sky)
 *      without crossing sharp raw-pixel color edges or textured pixel art, 100% hue-agnostic.
 *   Separated backdrops become `LayerRole.Backdrop` (preserved visual background, zero snow blanket) and
 *   foreground subjects become `LayerRole.Prop`, preserving original per-pixel alpha verbatim (including
 *   semi-transparent edges and internal transparent holes). If no clear simple backdrop exists, degrades
 *   conservatively to a single `LayerRole.Prop`.
 */
export function normalizeSceneLayerInputs(
  inputs: PixelBuffer | readonly SceneLayerInput[],
): SceneLayerInput[] {
  if (Array.isArray(inputs)) {
    if (inputs.length === 0) {
      throw new RangeError("At least one SceneLayerInput is required");
    }
    const first = inputs[0].pixels;
    assertPixelBuffer(first, "layers[0].pixels");
    for (let i = 1; i < inputs.length; i++) {
      assertPixelBuffer(inputs[i].pixels, `layers[${i}].pixels`);
      if (
        inputs[i].pixels.width !== first.width ||
        inputs[i].pixels.height !== first.height
      ) {
        throw new RangeError("All layers in a scene must share identical width and height");
      }
    }
    if (inputs.length === 1 && (inputs[0].role === undefined || inputs[0].role === LayerRole.Auto)) {
      return decomposeSingleImageIfSimpleBackground(inputs[0]);
    }
    return [...inputs];
  }
  const single = inputs as PixelBuffer;
  assertPixelBuffer(single, "image");
  return decomposeSingleImageIfSimpleBackground({
    id: "layer-0",
    name: "Main",
    role: LayerRole.Auto,
    pixels: single,
  });
}

function splitByBackdropMask(
  input: SceneLayerInput,
  bgMask: Uint8Array,
): SceneLayerInput[] {
  const { width, height, data } = input.pixels;
  const count = width * height;
  const backdropData = new Uint8ClampedArray(data.length);
  const propData = new Uint8ClampedArray(data.length);
  for (let i = 0; i < count; i++) {
    const at = i * 4;
    const alpha = data[at + 3];
    if (alpha === 0) continue;
    if (bgMask[i]) {
      backdropData[at] = data[at];
      backdropData[at + 1] = data[at + 1];
      backdropData[at + 2] = data[at + 2];
      backdropData[at + 3] = alpha;
    } else {
      propData[at] = data[at];
      propData[at + 1] = data[at + 1];
      propData[at + 2] = data[at + 2];
      propData[at + 3] = alpha;
    }
  }

  return [
    {
      id: `${input.id}-backdrop`,
      name: "Auto Backdrop",
      role: LayerRole.Backdrop,
      zIndex: 0,
      visible: input.visible ?? true,
      phaseMask: input.phaseMask,
      pixels: { width, height, data: backdropData },
    },
    {
      id: `${input.id}-props`,
      name: "Auto Foreground",
      role: LayerRole.Prop,
      zIndex: 1,
      visible: input.visible ?? true,
      grounded: input.grounded,
      paintedLightAngle: input.paintedLightAngle,
      paintedLightInfluence: input.paintedLightInfluence,
      phaseMask: input.phaseMask,
      pixels: { width, height, data: propData },
    },
  ];
}

function decomposeSingleImageIfSimpleBackground(
  input: SceneLayerInput,
): SceneLayerInput[] {
  const image = input.pixels;
  const { width, height, data } = image;
  const count = width * height;
  let opaqueCount = 0;
  for (let i = 0; i < count; i++) {
    if (data[i * 4 + 3] > 16) opaqueCount++;
  }

  // Tier 2: Single transparent-background sprite or sprite sheet
  if (opaqueCount < count * 0.94) {
    return [
      {
        id: input.id,
        name: input.name ?? "Sprite",
        role: LayerRole.Prop,
        zIndex: input.zIndex ?? 1,
        visible: input.visible ?? true,
        grounded: input.grounded,
        paintedLightAngle: input.paintedLightAngle,
        paintedLightInfluence: input.paintedLightInfluence,
        phaseMask: input.phaseMask,
        pixels: image,
      },
    ];
  }

  // Pass 1: Exact raw-RGBA border-connected flat-color backdrop detection.
  // Works reliably even when foreground color is perceptually close to background color
  // (e.g. light grey [217,217,217] on cream [236,230,206]), without relying on perceptual Oklab merges!
  const borderColorCounts = new Map<number, number>();
  let domRgb = -1;
  let domBorderCount = 0;
  const totalBorderPx = Math.max(1, 2 * width + 2 * height - 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (x !== 0 && x !== width - 1 && y !== 0 && y !== height - 1) continue;
      const at = (y * width + x) * 4;
      if (data[at + 3] !== 255) continue;
      const key = (data[at] << 16) | (data[at + 1] << 8) | data[at + 2];
      const next = (borderColorCounts.get(key) ?? 0) + 1;
      borderColorCounts.set(key, next);
      if (next > domBorderCount) {
        domBorderCount = next;
        domRgb = key;
      }
    }
  }

  if (domRgb >= 0 && domBorderCount >= Math.max(8, totalBorderPx * 0.5)) {
    const r0 = (domRgb >>> 16) & 255;
    const g0 = (domRgb >>> 8) & 255;
    const b0 = domRgb & 255;
    const isExactBg = (idx: number): boolean => {
      const at = idx * 4;
      return (
        data[at + 3] === 255 &&
        data[at] === r0 &&
        data[at + 1] === g0 &&
        data[at + 2] === b0
      );
    };
    // Require a genuine flat border backdrop covering >= 60% on at least 3 of the 4 canvas edges
    // (distinguishes flat solid-color frames from vertical multi-band gradient skies that happen to
    // share one dark color on top & bottom borders while left/right edges carry a smooth gradient!)
    let topM = 0, botM = 0, leftM = 0, rightM = 0;
    for (let x = 0; x < width; x++) {
      if (isExactBg(x)) topM++;
      if (isExactBg((height - 1) * width + x)) botM++;
    }
    for (let y = 0; y < height; y++) {
      if (isExactBg(y * width)) leftM++;
      if (isExactBg(y * width + (width - 1))) rightM++;
    }
    const solidEdges =
      (topM >= width * 0.6 ? 1 : 0) +
      (botM >= width * 0.6 ? 1 : 0) +
      (leftM >= height * 0.6 ? 1 : 0) +
      (rightM >= height * 0.6 ? 1 : 0);

    if (solidEdges >= 3) {
      const exactMask = new Uint8Array(count);
      const queue = new Int32Array(count);
      let qHead = 0;
      let qTail = 0;

      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          if (x !== 0 && x !== width - 1 && y !== 0 && y !== height - 1) continue;
          const i = y * width + x;
          if (!exactMask[i] && isExactBg(i)) {
            exactMask[i] = 1;
            queue[qTail++] = i;
          }
        }
      }
      while (qHead < qTail) {
        const cur = queue[qHead++];
        const cx = cur % width;
        const cy = (cur / width) | 0;
        if (cx > 0 && !exactMask[cur - 1] && isExactBg(cur - 1)) {
          exactMask[cur - 1] = 1;
          queue[qTail++] = cur - 1;
        }
        if (cx < width - 1 && !exactMask[cur + 1] && isExactBg(cur + 1)) {
          exactMask[cur + 1] = 1;
          queue[qTail++] = cur + 1;
        }
        if (cy > 0 && !exactMask[cur - width] && isExactBg(cur - width)) {
          exactMask[cur - width] = 1;
          queue[qTail++] = cur - width;
        }
        if (cy < height - 1 && !exactMask[cur + width] && isExactBg(cur + width)) {
          exactMask[cur + width] = 1;
          queue[qTail++] = cur + width;
        }
      }

      const bgRatio = qTail / Math.max(1, count);
      let fgVisibleCount = 0;
      for (let i = 0; i < count; i++) {
        if (!exactMask[i] && data[i * 4 + 3] > 0) fgVisibleCount++;
      }
      if (bgRatio >= 0.14 && bgRatio <= 0.98 && fgVisibleCount >= 24) {
        return splitByBackdropMask(input, exactMask);
      }
    }
  }

  // Pass 2: Smooth perceptual gradient backdrop fallback (e.g. dithered/gradient sky or studio sweep).
  // Strictly hue-agnostic (zero blue=water or grey=paver guessing) and respects sharp raw-RGB edges.
  const seg = segmentLightingMapSource(image, LightingMapRegionMode.Perceptual);
  const numClusters = seg.clusters.length;
  const clusterMeanL = new Float32Array(numClusters);
  const clusterMeanA = new Float32Array(numClusters);
  const clusterMeanB = new Float32Array(numClusters);
  const clusterGrad = new Float32Array(numClusters);
  const clusterBorderPx = new Int32Array(numClusters);

  for (let cid = 0; cid < numClusters; cid++) {
    const cluster = seg.clusters[cid];
    const len = cluster.pixels.length;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let gradSum = 0;
    let gradPairs = 0;
    let bPx = 0;
    for (const p of cluster.pixels) {
      const x = p % width;
      const y = (p / width) | 0;
      if (x === 0 || x === width - 1 || y === 0 || y === height - 1) bPx++;
      const at = p * 4;
      sumR += data[at];
      sumG += data[at + 1];
      sumB += data[at + 2];
      for (const nb of seg.adjacent(p)) {
        if (seg.labels[nb] === cid) {
          const nbAt = nb * 4;
          gradSum +=
            Math.abs(data[at] - data[nbAt]) +
            Math.abs(data[at + 1] - data[nbAt + 1]) +
            Math.abs(data[at + 2] - data[nbAt + 2]);
          gradPairs++;
        }
      }
    }
    const [okL, okA, okB] = rgbToOklab(sumR / len, sumG / len, sumB / len);
    clusterMeanL[cid] = okL;
    clusterMeanA[cid] = okA;
    clusterMeanB[cid] = okB;
    clusterGrad[cid] = gradPairs > 0 ? gradSum / gradPairs : 0;
    clusterBorderPx[cid] = bPx;
  }

  let domCid = -1;
  let domScore = -1;
  for (let cid = 0; cid < numClusters; cid++) {
    const len = seg.clusters[cid].pixels.length;
    if (clusterBorderPx[cid] < 4 || clusterGrad[cid] > 18) continue;
    const score = len * (1 + clusterBorderPx[cid] / Math.max(1, width + height));
    if (score > domScore) {
      domScore = score;
      domCid = cid;
    }
  }

  if (domCid < 0) {
    return [
      {
        id: input.id,
        name: input.name ?? "Main",
        role: LayerRole.Prop,
        zIndex: input.zIndex ?? 0,
        visible: input.visible ?? true,
        grounded: input.grounded,
        paintedLightAngle: input.paintedLightAngle,
        paintedLightInfluence: input.paintedLightInfluence,
        phaseMask: input.phaseMask,
        pixels: image,
      },
    ];
  }

  const domL = clusterMeanL[domCid];
  const domA = clusterMeanA[domCid];
  const domB = clusterMeanB[domCid];

  const bgMask = new Uint8Array(count);
  const queue = new Int32Array(count);
  let qHead = 0;
  let qTail = 0;

  const matchesSeed = (cid: number): boolean => {
    if (clusterGrad[cid] > 20) return false;
    const dL = clusterMeanL[cid] - domL;
    const dA = clusterMeanA[cid] - domA;
    const dB = clusterMeanB[cid] - domB;
    return Math.sqrt(0.35 * dL * dL + dA * dA + dB * dB) <= 0.065;
  };
  const matchesSmoothGradientStep = (fromCid: number, toCid: number): boolean => {
    if (toCid === fromCid) return true;
    if (clusterGrad[toCid] > 16) return false;
    const stepL = clusterMeanL[toCid] - clusterMeanL[fromCid];
    const stepA = clusterMeanA[toCid] - clusterMeanA[fromCid];
    const stepB = clusterMeanB[toCid] - clusterMeanB[fromCid];
    const stepDist = Math.sqrt(0.4 * stepL * stepL + stepA * stepA + stepB * stepB);
    if (stepDist > 0.045) return false;
    const totalL = clusterMeanL[toCid] - domL;
    const totalA = clusterMeanA[toCid] - domA;
    const totalB = clusterMeanB[toCid] - domB;
    return Math.sqrt(0.35 * totalL * totalL + totalA * totalA + totalB * totalB) <= 0.14;
  };

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (x !== 0 && x !== width - 1 && y !== 0 && y !== height - 1) continue;
      const i = y * width + x;
      const cid = seg.labels[i];
      if (cid >= 0 && data[i * 4 + 3] === 255 && matchesSeed(cid) && !bgMask[i]) {
        bgMask[i] = 1;
        queue[qTail++] = i;
      }
    }
  }
  while (qHead < qTail) {
    const cur = queue[qHead++];
    const cx = cur % width;
    const cy = (cur / width) | 0;
    const curCid = seg.labels[cur];
    const tryVisit = (nb: number) => {
      if (bgMask[nb] || data[nb * 4 + 3] !== 255) return;
      const nbCid = seg.labels[nb];
      if (nbCid >= 0 && (matchesSeed(nbCid) || matchesSmoothGradientStep(curCid, nbCid))) {
        bgMask[nb] = 1;
        queue[qTail++] = nb;
      }
    };
    if (cx > 0) tryVisit(cur - 1);
    if (cx < width - 1) tryVisit(cur + 1);
    if (cy > 0) tryVisit(cur - width);
    if (cy < height - 1) tryVisit(cur + width);
  }

  const bgRatio = qTail / Math.max(1, count);
  let fgCount = 0;
  for (let i = 0; i < count; i++) {
    if (!bgMask[i] && data[i * 4 + 3] > 0) fgCount++;
  }
  if (bgRatio < 0.14 || fgCount < 24 || bgRatio > 0.98) {
    return [
      {
        id: input.id,
        name: input.name ?? "Main",
        role: LayerRole.Prop,
        zIndex: input.zIndex ?? 0,
        visible: input.visible ?? true,
        grounded: input.grounded,
        paintedLightAngle: input.paintedLightAngle,
        paintedLightInfluence: input.paintedLightInfluence,
        phaseMask: input.phaseMask,
        pixels: image,
      },
    ];
  }

  return splitByBackdropMask(input, bgMask);
}
