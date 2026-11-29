import {
  hashU,
  LayerRole,
  type PixelBuffer,
  type SceneLayerInput,
} from "../index.js";

export function createTestSprite(width: number, height: number): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  const setPx = (x: number, y: number, r: number, g: number, b: number, a = 255) => {
    if (x < 0 || x >= width || y < 0 || y >= height) return;
    const at = (y * width + x) * 4;
    data[at] = r;
    data[at + 1] = g;
    data[at + 2] = b;
    data[at + 3] = a;
  };

  // Draw a 2-clump tree/armor sprite with a 1px dark outline (#20222e) and a dark iron helmet block
  for (let y = 4; y <= 26; y++) {
    for (let x = 6; x <= 25; x++) {
      const inUpperClump = Math.hypot((x - 15.5) / 7.5, (y - 10) / 5.5) <= 1.0;
      const inLowerClump = Math.hypot((x - 15.5) / 8.5, (y - 18) / 6.5) <= 1.0;
      if (!inUpperClump && !inLowerClump) continue;

      const onOutline =
        Math.hypot((x - 15.5) / 7.5, (y - 10) / 5.5) > 0.84 && !inLowerClump ||
        Math.hypot((x - 15.5) / 8.5, (y - 18) / 6.5) > 0.86 && !inUpperClump;

      if (onOutline) {
        setPx(x, y, 32, 34, 46);
      } else if (inUpperClump) {
        // Upper clump: lit at top, darker at bottom of upper clump
        const shade = y < 10 ? 185 : y < 13 ? 135 : 70;
        setPx(x, y, Math.round(shade * 0.55), shade, Math.round(shade * 0.45));
      } else {
        // Lower clump: bright jump at y=14..15 right below the dark bottom of upper clump!
        const shade = y < 16 ? 190 : y < 21 ? 140 : 80;
        setPx(x, y, Math.round(shade * 0.55), shade, Math.round(shade * 0.45));
      }
    }
  }
  return { width, height, data };
}

export function createDarkArmorSprite(width: number, height: number): PixelBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 6; y <= 24; y++) {
    for (let x = 6; x <= 24; x++) {
      const dist = Math.hypot(x - 15, y - 15);
      if (dist > 8.5) continue;
      const at = (y * width + x) * 4;
      if (dist > 7.4) {
        // 1px black outline
        data[at] = 18;
        data[at + 1] = 20;
        data[at + 2] = 26;
        data[at + 3] = 255;
      } else {
        // Dark metallic iron helmet (low absolute RGB < 70, but with top-left painted light!)
        const lit = Math.max(0, (15 - x) * 1.8 + (15 - y) * 2.4);
        const v = Math.min(72, Math.max(28, Math.round(42 + lit)));
        data[at] = v;
        data[at + 1] = v + 2;
        data[at + 2] = v + 6;
        data[at + 3] = 255;
      }
    }
  }
  return { width, height, data };
}

export function createLayeredTestScene(): SceneLayerInput[] {
  const width = 48;
  const height = 48;

  // L0: Ground (full grass)
  const groundData = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const n = hashU(i % width, (i / width) | 0, 1);
    groundData[i * 4] = 86;
    groundData[i * 4 + 1] = n > 0.7 ? 168 : 152;
    groundData[i * 4 + 2] = 74;
    groundData[i * 4 + 3] = 255;
  }

  // L1: Water pond in lower-left (x: 4..26, y: 22..44)
  const waterData = new Uint8ClampedArray(width * height * 4);
  for (let y = 22; y <= 44; y++) {
    for (let x = 4; x <= 26; x++) {
      const idx = (y * width + x) * 4;
      waterData[idx] = 56;
      waterData[idx + 1] = 132;
      waterData[idx + 2] = 176;
      waterData[idx + 3] = 255;
    }
  }

  // L2: WaterProp (Stone island / Frog Shrine right in the center of the pond: x: 13..17, y: 31..35)
  const waterPropData = new Uint8ClampedArray(width * height * 4);
  for (let y = 31; y <= 35; y++) {
    for (let x = 13; x <= 17; x++) {
      const idx = (y * width + x) * 4;
      const isTop = y <= 32;
      waterPropData[idx] = isTop ? 160 : 110;
      waterPropData[idx + 1] = isTop ? 175 : 120;
      waterPropData[idx + 2] = isTop ? 140 : 100;
      waterPropData[idx + 3] = 255;
    }
  }

  // L3: Canopy tree overhanging upper-right (x: 16..42, y: 4..32)
  const treeSprite = createTestSprite(width, height);

  return [
    { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: { width, height, data: groundData } },
    { id: "water", role: LayerRole.Water, zIndex: 1, pixels: { width, height, data: waterData } },
    { id: "water_prop", role: LayerRole.WaterProp, zIndex: 2, pixels: { width, height, data: waterPropData } },
    { id: "canopy", role: LayerRole.Canopy, zIndex: 3, pixels: treeSprite },
  ];
}
