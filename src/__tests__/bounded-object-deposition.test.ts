import { describe, expect, it } from "vitest";
import {
  bakeScenePhase,
  LayerRole,
  PhasePresetId,
  PhaseMaskHint,
  SceneProjection,
  type PhaseBakeOptions,
  type PixelBuffer,
} from "../index.js";

type Color = readonly [number, number, number];

const ink = [28, 25, 30] as const;
const wood = [118, 91, 61] as const;
const woodLight = [156, 119, 78] as const;
const stone = [112, 116, 126] as const;
const stoneLight = [161, 167, 177] as const;
const plaster = [196, 173, 134] as const;

function fixture(width: number, height: number) {
  const data = new Uint8ClampedArray(width * height * 4);
  return {
    pixels: { width, height, data },
    fill(left: number, top: number, right: number, bottom: number, color: Color) {
      for (let y = top; y < bottom; y++) {
        for (let x = left; x < right; x++) {
          data.set([...color, 255], (y * width + x) * 4);
        }
      }
    },
  };
}

function solve(
  pixels: PixelBuffer,
  role = LayerRole.Prop,
  options: PhaseBakeOptions = {},
  phaseMask?: Uint8Array,
) {
  const scene = bakeScenePhase([{ id: "object", role, pixels, phaseMask }], {
    preset: PhasePresetId.WinterSnow,
    windAngle: 135,
    windStrength: 0.35,
    ...options,
  });
  const bake = scene.bakes[0];
  const index = (x: number, y: number) => y * pixels.width + x;
  const snowAt = (x: number, y: number) => {
    const i = index(x, y);
    return bake.stageMap[i] > 0 && bake.continuousRank[i] / 254 <= 0.85;
  };
  const snowIn = (left: number, top: number, right: number, bottom: number) => {
    let coverage = 0;
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        if (snowAt(x, y)) coverage++;
      }
    }
    return coverage;
  };
  return { snowAt, snowIn, stageMap: bake.stageMap };
}

describe("bounded 2.5D object snow deposition", () => {
  it.each([4, 6, 9])("keeps a seamed shop canopy independent of its painted pattern at depth %i", (depth) => {
    const counts: number[] = [];
    for (const pattern of ["stripes", "two bands", "monochrome"]) {
      const { pixels, fill } = fixture(90, 92);
      fill(8, 5, 77, 26, [77, 144, 67]);
      fill(10, 24, 75, 38, ink);
      fill(10, 38, 75, 83, plaster);
      // A bevel, two painted shadow ends and an unrelated shoulder on the same row.
      fill(10, 38, 12, 80, stone);
      fill(75, 45, 85, 83, plaster);
      fill(29, 39, 37, 45, wood);
      fill(48, 39, 57, 45, wood);
      for (let x = 19; x < 67; x++) {
        const dark = pattern === "stripes" ? (x - 19) % 6 >= 3 : pattern === "two bands" && x >= 43;
        fill(x, 26, x + 1, 26 + depth, dark ? [141, 72, 56] : [207, 129, 93]);
      }
      const { snowIn } = solve(pixels);
      expect(snowIn(19, 26, 67, 27)).toBeGreaterThanOrEqual(44);
      counts.push(snowIn(19, 26, 67, 26 + depth));
      expect(counts.at(-1)).toBeGreaterThanOrEqual(depth * 48 * 0.4);
      expect(snowIn(19, 26 + depth, 67, 39)).toBe(0);
      expect(snowIn(20, 40, 66, 77)).toBe(0);
      expect(snowIn(76, 45, 84, 49)).toBeGreaterThan(3);
    }
    expect(Math.min(...counts) / Math.max(...counts)).toBeGreaterThan(0.9);
  });

  it.each([
    PhasePresetId.WinterSnow,
    PhasePresetId.VolcanicAsh,
    PhasePresetId.DesertSand,
  ])("transports %s across a slanted painted face and stops at its return edge", (preset) => {
    const counts: number[] = [];
    for (const pattern of ["plain", "diagonal", "bands", "brick"]) {
      const { pixels, fill } = fixture(92, 83);
      for (let x = 10; x < 82; x++) {
        const y = 24 + Math.floor((x - 10) / 7);
        fill(x, 8, x + 1, y - 2, [79, 116, 87]);
        fill(x, y - 2, x + 1, y, ink);
        for (let dy = 0; dy < 7; dy++) {
          const dark =
            pattern === "diagonal"
              ? (x + dy) % 6 < 3
              : pattern === "brick"
                ? (x + 3 * Math.floor(dy / 3)) % 8 === 0 || dy % 3 === 0
                : pattern === "bands" && dy >= 4;
          fill(x, y + dy, x + 1, y + dy + 1, dark ? wood : woodLight);
        }
        fill(x, y + 7, x + 1, y + 9, ink);
        fill(x, y + 9, x + 1, 76, plaster);
      }
      const { snowIn } = solve(pixels, LayerRole.Prop, { preset, windAngle: 90 });
      let cap = 0,
        wall = 0;
      for (let x = 13; x < 79; x++) {
        const y = 24 + Math.floor((x - 10) / 7);
        cap += snowIn(x, y, x + 1, y + 7);
        wall += snowIn(x, y + 7, x + 1, y + 20);
      }
      expect(cap).toBeGreaterThan(150);
      expect(wall).toBe(0);
      counts.push(cap);
    }
    expect(Math.min(...counts) / Math.max(...counts)).toBeGreaterThan(0.85);
  });

  it("keeps a bevelled deck continuous above a contrasting doorway", () => {
    const { pixels, fill } = fixture(96, 86);
    fill(9, 10, 87, 72, ink);
    fill(10, 11, 86, 43, plaster);
    fill(12, 13, 84, 41, woodLight);
    fill(14, 15, 82, 39, plaster);
    fill(10, 43, 86, 71, woodLight);
    fill(10, 45, 86, 69, plaster);
    fill(38, 44, 58, 70, ink);
    fill(40, 46, 56, 70, wood);
    const { snowIn } = solve(pixels, LayerRole.Prop, { windAngle: 90 });
    const center = snowIn(40, 16, 56, 31);
    const side = snowIn(16, 16, 32, 31);
    expect(Math.min(center, side)).toBeGreaterThan(100);
    expect(Math.min(center, side) / Math.max(center, side)).toBeGreaterThan(0.85);
    expect(snowIn(16, 50, 32, 67)).toBe(0);
  });

  it("retains exposed single-pixel shelves and leaves painted wall stripes dry", () => {
    const { pixels, fill } = fixture(67, 62);
    fill(13, 7, 49, 55, stone);
    fill(5, 25, 13, 26, ink);
    fill(49, 37, 60, 38, ink);
    fill(19, 24, 41, 27, plaster);
    fill(19, 42, 41, 45, wood);
    const { snowIn } = solve(pixels, LayerRole.Prop, { windAngle: 90 });
    expect(snowIn(5, 25, 13, 26)).toBe(8);
    expect(snowIn(49, 37, 60, 38)).toBe(11);
    expect(snowIn(19, 22, 41, 47)).toBe(0);
  });

  it("separates an arched roof from its facade and retains a continuous grounded dome", () => {
    const draw = (separate: boolean) => {
      const { pixels, fill } = fixture(90, 82);
      const centerX = 45;
      const top = 8;
      const base = 72;
      for (let y = top; y < base; y++) {
        const rise = Math.min(1, (y - top) / 47);
        const halfWidth = Math.round(8 + 23 * Math.sin((rise * Math.PI) / 2));
        let color: Color;
        if (separate) {
          color = y < 29 ? [197, 121, 60] : [110, 80, 101];
        } else {
          color = y < 30 ? stoneLight : y < 47 ? [139, 144, 153] : stone;
        }
        fill(centerX - halfWidth, y, centerX + halfWidth + 1, y + 1, color);
      }
      if (separate) {
        fill(32, 30, 35, 59, [136, 98, 119]);
        fill(49, 32, 53, 59, [137, 104, 124]);
        fill(42, 30, 47, 44, [65, 142, 58]);
        fill(37, 36, 45, 40, [65, 142, 58]);
      } else {
        for (let y = 55; y < base; y++) {
          const halfWidth = Math.min(8, 4 + y - 55);
          fill(centerX - halfWidth, y, centerX + halfWidth + 1, y + 1, ink);
        }
      }
      return solve(pixels);
    };

    const roof = draw(true);
    expect(roof.snowIn(36, 10, 55, 19)).toBeGreaterThan(90);
    expect(roof.snowIn(32, 34, 56, 58)).toBe(0);

    const dome = draw(false);
    expect(dome.snowIn(26, 30, 37, 44)).toBeGreaterThan(90);
    expect(dome.snowIn(41, 57, 50, 68)).toBe(0);
  });

  it.each([
    [9, 9, true, 1],
    [9, 9, false, 1],
    [13, 7, false, 1],
    [13, 7, false, 2],
    [9, 9, true, 3],
  ] as const)("preserves the interior of a %ix%i front face (rings %s, scale %i)", (rx, ry, rings, scale) => {
    const { pixels, fill } = fixture(75 * scale, 70 * scale);
    fill(10 * scale, 20 * scale, 66 * scale, 64 * scale, stone);
    for (let y = 20 - ry; y <= 20 + ry; y++) {
      for (let x = 35 - rx; x <= 35 + rx; x++) {
        const distance = Math.hypot((x - 35) / rx, (y - 20) / ry);
        if (distance > 1) continue;
        const color = distance > 0.85 ? ink : rings && distance > 0.5 ? woodLight : wood;
        fill(x * scale, y * scale, (x + 1) * scale, (y + 1) * scale, color);
      }
    }

    const { snowIn } = solve(pixels);
    expect(snowIn(28 * scale, (20 - ry) * scale, 43 * scale, (24 - ry) * scale)).toBeGreaterThan(8);
    expect(snowIn(31 * scale, 18 * scale, 40 * scale, 25 * scale)).toBe(0);
  });

  it("rejects a light transition under a cast shadow in the middle of a facade", () => {
    const { pixels, fill } = fixture(104, 85);
    for (let y = 5; y < 34; y++) {
      const slope = Math.min(33, y);
      fill(41 - slope, y, 64 + slope, y + 1, [180, 128, 55]);
    }
    fill(8, 34, 96, 43, plaster);
    fill(4, 43, 100, 76, plaster);
    fill(27, 23, 77, 39, ink);
    fill(32, 39, 71, 48, plaster);

    const { snowIn } = solve(pixels);
    expect(snowIn(33, 39, 70, 45)).toBe(0);
    expect(snowIn(39, 5, 65, 12)).toBeGreaterThan(20);
  });

  it.each([
    LayerRole.Canopy,
    LayerRole.Prop,
    LayerRole.Auto,
  ])("preserves exposed lobes on an asymmetric crown across trunk placements in %s", (role) => {
    const crowns = [];
    for (const stems of [[41], [34], [34, 49], []]) {
      const { pixels, fill } = fixture(84, 85);
      const stemTop = 57;
      for (const cx of stems) fill(cx - 2, stemTop - 5, cx + 3, 78, wood);
      const lobes = [
        { x: 40, y: 21, rx: 15, ry: 12 },
        { x: 28, y: 29, rx: 13, ry: 7 },
        { x: 52, y: 30, rx: 13, ry: 7 },
        { x: 20, y: 40, rx: 16, ry: 9 },
        { x: 57, y: 41, rx: 16, ry: 9 },
        { x: 42, y: 47, rx: 17, ry: 10 },
      ];

      for (const lobe of lobes) {
        for (let dy = -lobe.ry; dy <= lobe.ry; dy++) {
          const half = Math.floor(lobe.rx * Math.sqrt(1 - (dy / lobe.ry) ** 2));
          const color: Color = dy < -2 ? [168, 103, 146] : dy < 3 ? [141, 81, 130] : [97, 57, 93];
          fill(lobe.x - half, lobe.y + dy, lobe.x + half + 1, lobe.y + dy + 1, color);
        }
      }

      const { snowIn } = solve(pixels, role);
      expect(snowIn(22, 10, 59, 28)).toBeGreaterThan(20);
      expect(snowIn(8, 32, 33, 44)).toBeGreaterThan(15);
      expect(snowIn(52, 33, 72, 45)).toBeGreaterThan(10);
      for (const cx of stems) expect(snowIn(cx - 2, 59, cx + 3, 78)).toBe(0);
      crowns.push(snowIn(4, 9, 74, 55));
    }
    expect(Math.min(...crowns) / Math.max(...crowns)).toBeGreaterThan(0.95);
  });

  it.each(["plain", "bolts", "bevel"])("leaves vertical planks below a %s frame bare", (style) => {
    const { pixels, fill } = fixture(72, 63);
    const left = 15;
    const right = 49;
    const top = 12;
    const upperSeam = 16;
    const lowerSeam = 43;
    const bottom = 48;
    fill(left, top, right, bottom, ink);
    fill(left + 1, top + 1, right - 1, upperSeam, woodLight);
    fill(left + 1, lowerSeam + 1, right - 1, bottom - 1, wood);
    fill(left + 1, upperSeam + 1, left + 4, lowerSeam, wood);
    fill(right - 4, upperSeam + 1, right - 1, lowerSeam, wood);
    for (let x = left + 5; x < right - 4; x += 4) {
      fill(x, upperSeam + 1, x + 3, upperSeam + 3, wood);
      fill(x, upperSeam + 3, x + 3, lowerSeam, woodLight);
    }
    for (let y = upperSeam + 1; y < lowerSeam; y++) {
      const x = right - 5 - Math.floor((y - upperSeam) * 0.82);
      fill(x - 1, y, x + 3, y + 1, ink);
      fill(x, y, x + 2, y + 1, wood);
    }

    if (style === "bolts") {
      for (const x of [left + 2, right - 3])
        for (const y of [top + 2, lowerSeam + 2]) {
          fill(x, y, x + 1, y + 1, stone);
        }
    } else if (style === "bevel") {
      for (let y = upperSeam; y < bottom; y++) {
        const offset = Math.floor((y - top) / 7);
        fill(right - 1, y, right + offset, y + 1, wood);
        fill(right + offset, y, right + offset + 1, y + 1, ink);
      }
    }
    const { snowIn } = solve(pixels);
    expect(snowIn(left, top, right, upperSeam)).toBeGreaterThan(50);
    expect(snowIn(left + 2, upperSeam + 1, right - 2, bottom)).toBe(0);
  });

  it("catches each exposed tread on a stepped stone archway and leaves the piers bare", () => {
    const { pixels, fill } = fixture(78, 76);
    for (let j = 0; j < 4; j++) fill(28 - 6 * j, 7 + 6 * j, 49 + 6 * j, 35, stone);
    fill(10, 35, 22, 69, stone);
    fill(55, 35, 67, 69, stone);
    const { snowIn } = solve(pixels);
    for (let j = 1; j < 4; j++) {
      const x = 28 - 6 * j,
        y = 7 + 6 * j;
      expect(snowIn(x, y, x + 6, y + 1)).toBeGreaterThanOrEqual(5);
    }
    expect(snowIn(12, 45, 20, 65) + snowIn(56, 45, 65, 65)).toBe(0);
  });

  it("admits angled flux through an open side, with zero flux beneath a collimated shadow", () => {
    const { pixels, fill } = fixture(86, 80);
    fill(13, 8, 62, 15, stone);
    fill(13, 15, 18, 60, stone);
    fill(18, 50, 74, 59, wood);
    const coverage = (scatter: number) =>
      solve(pixels, LayerRole.Prop, { windAngle: 90, windScatter: scatter });
    const direct = coverage(0),
      diffuse = coverage(1);
    expect(direct.snowIn(24, 50, 61, 59)).toBe(0);
    expect(direct.snowIn(64, 50, 74, 52)).toBeGreaterThan(10);
    expect(diffuse.snowIn(45, 50, 61, 54)).toBeGreaterThan(10);
    fill(62, 8, 75, 51, stone);
    expect(coverage(1).snowIn(24, 50, 61, 59)).toBe(0);
  });

  it("keeps atlas islands independent and honors an explicit elevation view", () => {
    const { pixels, fill } = fixture(64, 70);
    fill(15, 45, 52, 60, stone);
    const sample = (projection: SceneProjection) =>
      solve(pixels, LayerRole.Auto, {
        windAngle: 90,
        windScatter: 0,
        projection,
      }).snowIn(20, 45, 44, 48);
    const exposed = sample(SceneProjection.Auto);
    expect(exposed).toBeGreaterThan(45);
    fill(10, 5, 57, 29, wood);
    expect(sample(SceneProjection.Auto)).toBe(exposed);
    expect(sample(SceneProjection.SideView)).toBe(0);
  });

  it("keeps a sealed one-pixel frame in shadow even with another island in the opening", () => {
    const { pixels, fill } = fixture(78, 70);
    fill(12, 8, 65, 9, stone);
    fill(12, 9, 13, 53, stone);
    fill(64, 9, 65, 53, stone);
    fill(12, 53, 65, 60, stone);
    fill(22, 22, 54, 27, wood);
    for (const windScatter of [0, 0.5, 1]) {
      const bake = solve(pixels, LayerRole.Auto, { windAngle: 135, windScatter });
      expect(bake.snowIn(17, 53, 60, 56)).toBe(0);
    }
  });

  it("lets authors mark a catch on a painted wall, subject to exclusion and visibility", () => {
    const { pixels, fill } = fixture(40, 60);
    fill(7, 9, 34, 48, stone);
    const mask = new Uint8Array(40 * 60).fill(PhaseMaskHint.Auto);
    const bake = () => solve(pixels, LayerRole.Prop, { windAngle: 90, windScatter: 0 }, mask);
    expect(bake().stageMap).toEqual(
      solve(pixels, LayerRole.Prop, { windAngle: 90, windScatter: 0 }).stageMap,
    );
    expect(bake().snowIn(12, 35, 29, 36)).toBe(0);
    mask.fill(PhaseMaskHint.Catch, 35 * 40 + 12, 35 * 40 + 29);
    mask[35 * 40 + 20] = PhaseMaskHint.Exclude;
    expect(bake().snowIn(12, 35, 29, 36)).toBe(16);
    fill(7, 3, 34, 5, wood);
    expect(bake().snowIn(12, 35, 29, 36)).toBe(0);
  });

  it.each(["conifer", "broadleaf"])(
    "collects snow on overlapping interior lobes of a %s",
    (shape) => {
      const { pixels, fill } = fixture(80, 78);
      // The shaft is off center and exits the crop. Paint overlapping lobes from
      // back to front, with the illuminated lip of each in front of its neighbor.
      fill(45, 44, 50, 78, wood);
      const tiers = [
        [37, 8, 13],
        [35, 18, 19],
        [38, 29, 24],
        [36, 41, 28],
      ];
      for (const [cx, top, radius] of tiers) {
        for (let x = cx - radius; x <= cx + radius; x++) {
          const u = Math.abs(x - cx) / radius;
          const crest =
            top + Math.round(shape === "conifer" ? u * 14 : 9 * (1 - Math.sqrt(1 - u * u)));
          const depth = Math.ceil(21 - 6 * u);
          fill(x, crest, x + 1, crest + 3, [168, 117, 155]);
          fill(x, crest + 3, x + 1, crest + 6, [138, 92, 130]);
          fill(x, crest + 6, x + 1, crest + depth, [83, 56, 91]);
        }
      }
      const bake = (tierSensitivity: number) =>
        bakeScenePhase([{ id: "a", role: LayerRole.Canopy, pixels }], {
          windAngle: 90,
          surface: { tierSensitivity },
        });
      const tiered = bake(0.85);
      const weak = bake(0.25);
      const interior = (scene: typeof tiered, progress: number, top: number) => {
        const { stageMap, continuousRank } = scene.bakes[0];
        let count = 0;
        for (let y = top; y < top + 7; y++)
          for (let x = 27; x < 48; x++) {
            const i = y * pixels.width + x;
            if (
              scene.layers[0].silhouetteDistance[i] > 5 &&
              stageMap[i] &&
              continuousRank[i] <= 254 * progress
            )
              count++;
          }
        return count;
      };
      for (const top of [29, 41]) {
        const late = interior(tiered, 0.85, top);
        expect(late).toBeGreaterThan(28);
        expect(late).toBeGreaterThan(interior(tiered, 0.5, top));
        expect(late).toBeGreaterThan(interior(weak, 0.85, top) + 12);
      }
      expect(solve(pixels, LayerRole.Canopy, { windAngle: 90 }).snowIn(45, 60, 50, 78)).toBe(0);
    },
  );

  it.each(["flecks", "shingles"])("carries snow to the eave across sloped %s", (texture) => {
    const { pixels, fill } = fixture(90, 74);
    const topAt = (x: number) => 8 + Math.floor(Math.abs(x - 42) / 2);
    for (let x = 8; x < 82; x++) {
      const top = topAt(x),
        end = top + 16;
      for (let y = top; y < end; y++) {
        const mark =
          texture === "flecks" ? (x * 7 + y * 11) % 19 < 3 : (x + 3 * Math.floor(y / 4)) % 9 < 2;
        const color = mark ? ink : (x + y) % 4 === 0 ? wood : woodLight;
        fill(x, y, x + 1, y + 1, color);
      }
      fill(x, end, x + 1, end + 2, ink);
      fill(x, end + 2, x + 1, 70, stone);
    }
    const { snowIn } = solve(pixels, LayerRole.Prop, { windAngle: 90 });
    let all = 0,
      nearEave = 0,
      wall = 0;
    for (let x = 12; x < 78; x++) {
      const top = topAt(x);
      all += snowIn(x, top, x + 1, top + 16);
      nearEave += snowIn(x, top + 12, x + 1, top + 16);
      wall += snowIn(x, top + 16, x + 1, 70);
    }
    expect(all).toBeGreaterThan(0.85 * 66 * 16);
    expect(nearEave).toBeGreaterThan(0.6 * 66 * 4);
    expect(wall).toBe(0);
  });

  it("admits the plane between two raised rims and leaves an identical panel in the shaft dry", () => {
    const { pixels, fill } = fixture(94, 94);
    fill(13, 13, 81, 86, stone);
    for (let x = 13; x < 81; x += 13) fill(x, 7, x + 6, 14, stone);
    fill(18, 19, 76, 38, ink);
    fill(19, 20, 75, 37, wood);
    for (let x = 19; x < 75; x += 13) fill(x, 32, x + 6, 38, stoneLight);
    fill(18, 61, 76, 80, ink);
    fill(19, 62, 75, 79, wood);
    const { snowIn } = solve(pixels, LayerRole.Prop, { windAngle: 90 });
    expect(snowIn(23, 22, 71, 32)).toBeGreaterThan(360);
    expect(snowIn(16, 43, 78, 85)).toBe(0);
  });

  it.each([LayerRole.Prop, LayerRole.Auto])(
    "requires a lobed horizon to seed an interior painted fold on %s",
    (role) => {
      const { pixels, fill } = fixture(126, 77);
      // Two objects carry the same pigment and the same internal light changes.
      // Only the left object has repeated lobes exposed to the sky.
      for (let x = 8; x < 53; x++) {
        const crest = 8 + Math.round(4 * (1 + Math.cos(((x - 8) * Math.PI) / 8)));
        fill(x, crest, x + 1, 61, wood);
        fill(x + 62, 9, x + 63, 61, wood);
      }
      for (const offset of [0, 62]) {
        for (let x = 11; x < 50; x++) {
          const relief = Math.round(2 * Math.cos((x * Math.PI) / 7));
          for (const y of [22, 34, 46]) {
            fill(offset + x, y + relief, offset + x + 1, y + relief + 5, woodLight);
          }
        }
      }
      const { snowIn } = solve(pixels, role, { windAngle: 90 });
      expect(snowIn(15, 22, 45, 40)).toBeGreaterThan(26);
      expect(snowIn(77, 22, 107, 54)).toBe(0);
    },
  );
});
