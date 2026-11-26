import {
  assertPixelBuffer,
  LightingMapRegionMode,
  segmentLightingMapSource,
} from "@xprite/lighter";
import { LayerRole, type PixelBuffer, type SceneLayerInput } from "../base/types.js";

/**
 * Tier-3 Graceful Degradation:
 * When the caller provides only a single flattened opaque image (no layers, no alpha channel),
 * automatically decompose it into semantic pseudo-layers (`ground`, optional `water`, and `prop`)
 * using perceptual cluster statistics, blue/cyan basin detection, and dark-outline enclosure.
 * If the single image already has a transparent background (Tier-2 sprite), keep it as a `Prop` layer.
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
      return decomposeSingleImageIfOpaque(inputs[0].pixels, inputs[0].id, inputs[0].name);
    }
    return [...inputs];
  }
  const single = inputs as PixelBuffer;
  assertPixelBuffer(single, "image");
  return decomposeSingleImageIfOpaque(single, "layer-0", "Main");
}

function decomposeSingleImageIfOpaque(
  image: PixelBuffer,
  id: string,
  name?: string,
): SceneLayerInput[] {
  const { width, height, data } = image;
  const count = width * height;
  let opaqueCount = 0;
  for (let i = 0; i < count; i++) {
    if (data[i * 4 + 3] > 16) opaqueCount++;
  }

  // Tier 2: Single transparent-background sprite or prop
  if (opaqueCount < count * 0.94) {
    return [
      {
        id,
        name: name ?? "Sprite",
        role: LayerRole.Prop,
        zIndex: 1,
        visible: true,
        pixels: image,
      },
    ];
  }

  // Tier 3: Opaque flattened image -> Oklab mode-background + dark-outline enclosure pseudo-layering
  // into Auto Ground, Auto Water, and Auto Props (with internal highlight hole-filling!)
  const seg = segmentLightingMapSource(image, LightingMapRegionMode.Perceptual);
  const groundData = new Uint8ClampedArray(data.length);
  const waterData = new Uint8ClampedArray(data.length);
  const propData = new Uint8ClampedArray(data.length);
  let waterPixels = 0;
  let propPixels = 0;

  // 1. Find the dominant background terrain color `(domR, domG, domB)` using an 8x8x8 RGB color histogram
  // across the entire image (so grass/terrain patches separated by roads or walls all share the dominant terrain color!)
  const clusterIsWater = new Uint8Array(seg.clusters.length);
  const clusterIsGround = new Uint8Array(seg.clusters.length);
  const clusterIsProp = new Uint8Array(seg.clusters.length);
  const clusterMeanR = new Float32Array(seg.clusters.length);
  const clusterMeanG = new Float32Array(seg.clusters.length);
  const clusterMeanB = new Float32Array(seg.clusters.length);

  const histArea = new Int32Array(512);
  const histR = new Float64Array(512);
  const histG = new Float64Array(512);
  const histB = new Float64Array(512);
  let bestBin = 0;
  let bestBinArea = -1;

  for (let cid = 0; cid < seg.clusters.length; cid++) {
    const cluster = seg.clusters[cid];
    const len = cluster.pixels.length;
    let sumR = 0,
      sumG = 0,
      sumB = 0;
    for (const p of cluster.pixels) {
      const at = p * 4;
      sumR += data[at];
      sumG += data[at + 1];
      sumB += data[at + 2];
    }
    const meanR = sumR / len;
    const meanG = sumG / len;
    const meanB = sumB / len;
    clusterMeanR[cid] = meanR;
    clusterMeanG[cid] = meanG;
    clusterMeanB[cid] = meanB;

    const isWaterLike =
      len >= 24 &&
      meanB > meanR + 16 &&
      meanB >= meanG - 14 &&
      meanG > meanR + 6;
    if (isWaterLike) {
      clusterIsWater[cid] = 1;
      continue;
    }

    if (cluster.value > seg.lo + (seg.hi - seg.lo) * 0.16) {
      const bIdx = ((meanR >> 5) << 6) | ((meanG >> 5) << 3) | (meanB >> 5);
      histArea[bIdx] += len;
      histR[bIdx] += sumR;
      histG[bIdx] += sumG;
      histB[bIdx] += sumB;
      if (histArea[bIdx] > bestBinArea) {
        bestBinArea = histArea[bIdx];
        bestBin = bIdx;
      }
    }
  }

  const domR = bestBinArea > 0 ? histR[bestBin] / bestBinArea : 100;
  const domG = bestBinArea > 0 ? histG[bestBin] / bestBinArea : 140;
  const domB = bestBinArea > 0 ? histB[bestBin] / bestBinArea : 60;
  const valRange = Math.max(1e-5, seg.hi - seg.lo);

  // Precompute per-cluster dark-outline contact and darker-neighbor border ratios
  const clusterDarkOutlineRatio = new Float32Array(seg.clusters.length);
  const clusterDarkerNeighborRatio = new Float32Array(seg.clusters.length);
  for (let cid = 0; cid < seg.clusters.length; cid++) {
    const cluster = seg.clusters[cid];
    let darkOutlineBorder = 0;
    let darkerNeighborBorder = 0;
    let totalBorder = 0;
    for (const p of cluster.pixels) {
      for (const nb of seg.adjacent(p)) {
        const nbCid = seg.labels[nb];
        if (nbCid !== cid) {
          totalBorder++;
          const nbNorm = (seg.lum[nb] - seg.lo) / valRange;
          if (nbNorm < 0.29) {
            darkOutlineBorder++;
          }
          if (seg.lum[nb] < cluster.value - 0.06 || nbNorm < 0.34) {
            darkerNeighborBorder++;
          }
        }
      }
    }
    clusterDarkOutlineRatio[cid] = totalBorder > 0 ? darkOutlineBorder / totalBorder : 0;
    clusterDarkerNeighborRatio[cid] = totalBorder > 0 ? darkerNeighborBorder / totalBorder : 0;
  }

  // 2. Seed Auto Ground with:
  //    (a) Dominant background terrain expanses (and flat terrain flecks without dark foliage shadows),
  //    (b) Large un-outlined flat pavement / cobblestone mortar / road expanses.
  for (let cid = 0; cid < seg.clusters.length; cid++) {
    if (clusterIsWater[cid]) continue;
    const cluster = seg.clusters[cid];
    const len = cluster.pixels.length;
    const normVal = (cluster.value - seg.lo) / valRange;
    const distDom = Math.hypot(
      clusterMeanR[cid] - domR,
      clusterMeanG[cid] - domG,
      clusterMeanB[cid] - domB,
    );

    if (
      distDom <= 34 &&
      normVal >= 0.34 &&
      (len >= 1100 ||
        (clusterDarkerNeighborRatio[cid] < 0.08 && clusterDarkOutlineRatio[cid] < 0.04))
    ) {
      clusterIsGround[cid] = 1;
      continue;
    }

    // Flat un-outlined pavement / cobblestone / dirt road clusters:
    // Flat cobblestone pavers & mortar have normVal >= 0.44, low chroma (max-min RGB <= 26), and near-zero dark-outline contact (< 0.04),
    // whereas 3D stone walls/pillars/statues have dark slate bricks (normVal < 0.40) and high dark-outline contact (> 0.25)!
    const maxC = Math.max(clusterMeanR[cid], clusterMeanG[cid], clusterMeanB[cid]);
    const minC = Math.min(clusterMeanR[cid], clusterMeanG[cid], clusterMeanB[cid]);
    const isNeutralPaver =
      maxC - minC <= 26 &&
      normVal >= 0.44 &&
      clusterDarkOutlineRatio[cid] < 0.04;
    if (
      isNeutralPaver ||
      (len >= 420 && normVal >= 0.34 && clusterDarkOutlineRatio[cid] < 0.08)
    ) {
      clusterIsGround[cid] = 1;
    }
  }

  // 3. Absorb flat un-outlined neutral cobblestone pavers & mortar seams enclosed by Auto Ground / Water
  //    (Flat cobblestones and their mortar seams have low saturation `maxC - minC <= 28`, normVal >= 0.30, and
  //     darkOutlineRatio < 0.08, whereas tree foliage highlights have `maxC - minC > 60` and stone-wall bricks have darkOutlineRatio > 0.40!)
  for (let pass = 0; pass < 6; pass++) {
    for (let cid = 0; cid < seg.clusters.length; cid++) {
      if (clusterIsGround[cid] || clusterIsWater[cid]) continue;
      const cluster = seg.clusters[cid];
      const normVal = (cluster.value - seg.lo) / valRange;
      const maxC = Math.max(clusterMeanR[cid], clusterMeanG[cid], clusterMeanB[cid]);
      const minC = Math.min(clusterMeanR[cid], clusterMeanG[cid], clusterMeanB[cid]);
      if (maxC - minC > 28 || normVal < 0.30 || clusterDarkOutlineRatio[cid] >= 0.08) {
        continue;
      }

      let borderFlat = 0;
      let borderTotal = 0;
      for (const p of cluster.pixels) {
        for (const nb of seg.adjacent(p)) {
          const nbCid = seg.labels[nb];
          if (nbCid !== cid) {
            borderTotal++;
            if (clusterIsGround[nbCid] || clusterIsWater[nbCid]) borderFlat++;
          }
        }
      }
      const flatContact = borderTotal > 0 ? borderFlat / borderTotal : 0;
      if (flatContact >= 0.38) {
        clusterIsGround[cid] = 1;
      }
    }
  }

  // 4. All remaining non-Water, non-Ground clusters belong to raised 3D Props / Canopy
  for (let cid = 0; cid < seg.clusters.length; cid++) {
    if (!clusterIsGround[cid] && !clusterIsWater[cid]) {
      clusterIsProp[cid] = 1;
    }
  }

  // 5. Topological enclosure cleanup:
  //    - Any Ground cluster (< 1100px and >= 24% welded to Props, e.g. sunlit leaf crown highlight that matched grass hue) becomes Prop.
  //    - Any small un-outlined Prop paver (< 260px with darkOutlineRatio < 0.08 and >= 50% enclosed by Ground/Water) becomes Ground.
  for (let pass = 0; pass < 3; pass++) {
    for (let cid = 0; cid < seg.clusters.length; cid++) {
      if (clusterIsWater[cid]) continue;
      const cluster = seg.clusters[cid];
      const len = cluster.pixels.length;
      const normVal = (cluster.value - seg.lo) / valRange;

      let propBorder = 0;
      let flatBorder = 0;
      let totalBorder = 0;
      for (const p of cluster.pixels) {
        for (const nb of seg.adjacent(p)) {
          const nbCid = seg.labels[nb];
          if (nbCid !== cid) {
            totalBorder++;
            if (clusterIsProp[nbCid]) propBorder++;
            else if (clusterIsGround[nbCid] || clusterIsWater[nbCid]) flatBorder++;
          }
        }
      }
      if (totalBorder === 0) continue;

      const maxC = Math.max(clusterMeanR[cid], clusterMeanG[cid], clusterMeanB[cid]);
      const minC = Math.min(clusterMeanR[cid], clusterMeanG[cid], clusterMeanB[cid]);
      const distDom = Math.hypot(
        clusterMeanR[cid] - domR,
        clusterMeanG[cid] - domG,
        clusterMeanB[cid] - domB,
      );
      if (clusterIsGround[cid] && len < 1100 && propBorder / totalBorder >= 0.24) {
        clusterIsGround[cid] = 0;
        clusterIsProp[cid] = 1;
      } else if (
        clusterIsProp[cid] &&
        clusterDarkOutlineRatio[cid] < 0.08 &&
        ((len < 260 &&
          maxC - minC <= 28 &&
          normVal >= 0.30 &&
          flatBorder / totalBorder >= 0.50) ||
          (len < 60 && distDom <= 36 && normVal >= 0.26 && flatBorder / totalBorder >= 0.74))
      ) {
        clusterIsProp[cid] = 0;
        clusterIsGround[cid] = 1;
      }
    }
  }

  for (let cid = 0; cid < seg.clusters.length; cid++) {
    const cluster = seg.clusters[cid];
    const isW = clusterIsWater[cid] === 1;
    const isP = clusterIsProp[cid] === 1;
    for (const p of cluster.pixels) {
      const at = p * 4;
      if (isW) {
        waterData[at] = data[at];
        waterData[at + 1] = data[at + 1];
        waterData[at + 2] = data[at + 2];
        waterData[at + 3] = 255;
        waterPixels++;
      } else if (isP) {
        propData[at] = data[at];
        propData[at + 1] = data[at + 1];
        propData[at + 2] = data[at + 2];
        propData[at + 3] = 255;
        propPixels++;
      } else {
        groundData[at] = data[at];
        groundData[at + 1] = data[at + 1];
        groundData[at + 2] = data[at + 2];
        groundData[at + 3] = 255;
      }
    }
  }

  // 6. Pixel-level High-Texture Foliage Extraction for Outline-Free Painterly Trees on Same-Hue Grass:
  //    When an outline-free painterly tree crown (e.g. Cainos TX Plant) shares the dominant olive-green hue
  //    with the background grass meadow, perceptual clustering can merge the tree's sunlit outer leaf rim
  //    into the background grass cluster.
  //    However, flat grass tiles have near-zero intra-hue neighbor gradient (<= 2.5 RGB units/px), whereas
  //    painterly tree foliage has high intra-hue 5x5 texture gradient (> 8.5 RGB units/px) connected to the
  //    tree's dark foliage shadow core!
  const isDomHue = new Uint8Array(count);
  const pixDistDom = new Float32Array(count);
  const isDarkFoliage = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    const at = i * 4;
    const dDom = Math.hypot(data[at] - domR, data[at + 1] - domG, data[at + 2] - domB);
    pixDistDom[i] = dDom;
    if (dDom <= 48) {
      isDomHue[i] = 1;
    }
    const normL = (seg.lum[i] - seg.lo) / valRange;
    if (
      normL < 0.36 &&
      propData[at + 3] > 0 &&
      data[at + 1] >= data[at] - 6 &&
      data[at + 1] > data[at + 2] + 10
    ) {
      isDarkFoliage[i] = 1;
    }
  }

  const promotedToProp = new Uint8Array(count);
  for (let y = 2; y < height - 2; y++) {
    for (let x = 2; x < width - 2; x++) {
      const i = y * width + x;
      if (groundData[i * 4 + 3] === 0 || !isDomHue[i]) continue;

      let gsum = 0;
      let pairs = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const ry = (y + dy) * width;
        for (let dx = -2; dx <= 2; dx++) {
          const p = ry + (x + dx);
          if (!isDomHue[p]) continue;
          const p4 = p * 4;
          if (x + dx + 1 < width && isDomHue[p + 1]) {
            const r4 = (p + 1) * 4;
            gsum +=
              Math.abs(data[p4] - data[r4]) +
              Math.abs(data[p4 + 1] - data[r4 + 1]) +
              Math.abs(data[p4 + 2] - data[r4 + 2]);
            pairs++;
          }
          if (y + dy + 1 < height && isDomHue[p + width]) {
            const b4 = (p + width) * 4;
            gsum +=
              Math.abs(data[p4] - data[b4]) +
              Math.abs(data[p4 + 1] - data[b4 + 1]) +
              Math.abs(data[p4 + 2] - data[b4 + 2]);
            pairs++;
          }
        }
      }
      const intraGrad = pairs > 0 ? gsum / pairs : 0;
      if (intraGrad <= 5.5 && pixDistDom[i] <= 21.5) continue;

      // Also verify proximity (within radius 9) to dark foliage shadow clusters so open grass is never promoted
      let darkNear = 0;
      const y0 = Math.max(0, y - 9);
      const y1 = Math.min(height - 1, y + 9);
      const x0 = Math.max(0, x - 9);
      const x1 = Math.min(width - 1, x + 9);
      for (let ny = y0; ny <= y1 && darkNear < 2; ny++) {
        const nrow = ny * width;
        for (let nx = x0; nx <= x1; nx++) {
          if (isDarkFoliage[nrow + nx]) {
            darkNear++;
            if (darkNear >= 2) break;
          }
        }
      }
      if (darkNear >= 2) {
        promotedToProp[i] = 1;
      }
    }
  }

  // Keep only high-gradient foliage regions that are 4-connected to existing Auto Props (dark foliage core/trunk)
  // and have component size >= 16px, then close enclosed interior holes (< 180px) inside Auto Props!
  const visited = new Uint8Array(count);
  const queue = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    if (!promotedToProp[i] || visited[i]) continue;
    let head = 0;
    let tail = 0;
    let touchesPropCore = false;
    queue[tail++] = i;
    visited[i] = 1;
    while (head < tail) {
      const curr = queue[head++];
      const cx = curr % width;
      const cy = (curr / width) | 0;
      const nbs = [
        cx > 0 ? curr - 1 : -1,
        cx < width - 1 ? curr + 1 : -1,
        cy > 0 ? curr - width : -1,
        cy < height - 1 ? curr + width : -1,
      ];
      for (const nb of nbs) {
        if (nb < 0) continue;
        if (propData[nb * 4 + 3] > 0) {
          touchesPropCore = true;
        }
        if (promotedToProp[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }
    if (touchesPropCore && tail >= 16) {
      for (let k = 0; k < tail; k++) {
        const p = queue[k];
        const at = p * 4;
        propData[at] = data[at];
        propData[at + 1] = data[at + 1];
        propData[at + 2] = data[at + 2];
        propData[at + 3] = 255;
        groundData[at + 3] = 0;
        propPixels++;
      }
    }
  }

  // Fill any small enclosed dominant-hue Ground islands (< 140px) surrounded by Auto Props so tree crowns have 0 internal holes!
  const groundVisited = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    if (groundData[i * 4 + 3] === 0 || groundVisited[i]) continue;
    let head = 0;
    let tail = 0;
    let touchesBorderOrWater = false;
    let domCount = 0;
    queue[tail++] = i;
    groundVisited[i] = 1;
    while (head < tail) {
      const curr = queue[head++];
      if (isDomHue[curr]) domCount++;
      const cx = curr % width;
      const cy = (curr / width) | 0;
      if (cx === 0 || cx === width - 1 || cy === 0 || cy === height - 1) {
        touchesBorderOrWater = true;
      }
      const nbs = [
        cx > 0 ? curr - 1 : -1,
        cx < width - 1 ? curr + 1 : -1,
        cy > 0 ? curr - width : -1,
        cy < height - 1 ? curr + width : -1,
      ];
      for (const nb of nbs) {
        if (nb < 0) continue;
        if (waterData[nb * 4 + 3] > 0) touchesBorderOrWater = true;
        if (groundData[nb * 4 + 3] > 0 && !groundVisited[nb]) {
          groundVisited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }
    if (!touchesBorderOrWater && tail < 140 && domCount > tail * 0.5) {
      for (let k = 0; k < tail; k++) {
        const p = queue[k];
        const at = p * 4;
        propData[at] = data[at];
        propData[at + 1] = data[at + 1];
        propData[at + 2] = data[at + 2];
        propData[at + 3] = 255;
        groundData[at + 3] = 0;
        propPixels++;
      }
    }
  }

  // 2-pass 5x5 morphological majority closing on dominant-hue rim pixels so sunlit tree crown tips have 0 concave bites!
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 2; y < height - 2; y++) {
      for (let x = 2; x < width - 2; x++) {
        const i = y * width + x;
        if (groundData[i * 4 + 3] === 0 || !isDomHue[i]) continue;
        let propNbs = 0;
        for (let dy = -2; dy <= 2; dy++) {
          const nrow = (y + dy) * width;
          for (let dx = -2; dx <= 2; dx++) {
            if (dx === 0 && dy === 0) continue;
            if (propData[(nrow + x + dx) * 4 + 3] > 0) propNbs++;
          }
        }
        if (propNbs >= 14) {
          const at = i * 4;
          propData[at] = data[at];
          propData[at + 1] = data[at + 1];
          propData[at + 2] = data[at + 2];
          propData[at + 3] = 255;
          groundData[at + 3] = 0;
          propPixels++;
        }
      }
    }
  }

  // Return any small isolated dominant-hue grass tufts (< 160px) in Auto Props back to Auto Ground
  // (true bushes are >= 250px and trees are >= 1100px).
  const domPropVisited = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    if (propData[i * 4 + 3] === 0 || !isDomHue[i] || domPropVisited[i]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    domPropVisited[i] = 1;
    while (head < tail) {
      const curr = queue[head++];
      const cx = curr % width;
      const cy = (curr / width) | 0;
      const nbs = [
        cx > 0 ? curr - 1 : -1,
        cx < width - 1 ? curr + 1 : -1,
        cy > 0 ? curr - width : -1,
        cy < height - 1 ? curr + width : -1,
      ];
      for (const nb of nbs) {
        if (
          nb >= 0 &&
          propData[nb * 4 + 3] > 0 &&
          (isDomHue[nb] || isDarkFoliage[nb]) &&
          !domPropVisited[nb]
        ) {
          domPropVisited[nb] = 1;
          queue[tail++] = nb;
        }
      }
    }
    if (tail < 160) {
      for (let k = 0; k < tail; k++) {
        const p = queue[k];
        const at = p * 4;
        groundData[at] = data[at];
        groundData[at + 1] = data[at + 1];
        groundData[at + 2] = data[at + 2];
        groundData[at + 3] = 255;
        propData[at + 3] = 0;
        propPixels--;
      }
    }
  }

  const out: SceneLayerInput[] = [
    {
      id: `${id}-ground`,
      name: "Auto Ground",
      role: LayerRole.Ground,
      zIndex: 0,
      visible: true,
      pixels: { width, height, data: groundData },
    },
  ];
  if (waterPixels >= 32) {
    out.push({
      id: `${id}-water`,
      name: "Auto Water",
      role: LayerRole.Water,
      zIndex: 1,
      visible: true,
      pixels: { width, height, data: waterData },
    });
  }
  if (propPixels >= 16) {
    out.push({
      id: `${id}-props`,
      name: "Auto Props",
      role: LayerRole.Prop,
      zIndex: 2,
      visible: true,
      pixels: { width, height, data: propData },
    });
  }
  return out;
}
