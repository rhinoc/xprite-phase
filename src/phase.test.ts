import { describe, expect, it } from "vitest";
import {
  bakeScenePhase,
  boxMeanSeparable,
  boxSumSeparable,
  computeCrossLayerCoupling,
  createOklabPaletteLut,
  createParticlePool,
  createScenePhaseBaker,
  evaluateCollidingParticles,
  evaluateSceneFrame,
  exactEuclideanDistanceTransform,
  ExtrudeKind,
  GroundPhaseMode,
  hashToroidal,
  hashU,
  LayerRole,
  ParticleKind,
  PHASE_PRESETS,
  PhaseMapFlag,
  PhasePresetId,
  PropPhaseMode,
  reconstructLayerGBuffer25D,
  rgbToOklab,
  oklabToRgb,
  SceneProjection,
  smoothJitter,
  WaterPhaseMode,
  type PhasePresetConfig,
  type PixelBuffer,
  type SceneLayerInput,
} from "./index.js";
import { normalizeNormalMapOptions } from "@xprite/lighter";
import { analyzePropTopology } from "./phase/prop-topology.js";
import { analyzePropCanopySurfaceIntrinsic } from "./phase/prop-surface.js";
import { analyzeGroundSurfaceIntrinsic } from "./phase/bake-ground.js";

function createTestSprite(width: number, height: number): PixelBuffer {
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

function createDarkArmorSprite(width: number, height: number): PixelBuffer {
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

function createLayeredTestScene(): SceneLayerInput[] {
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

describe("@xprite/phase O(N) mathematical primitives", () => {
  it("computes O(N) separable integral box sums matching naive 2D window summation", () => {
    const w = 16,
      h = 12,
      r = 2;
    const src = new Float32Array(w * h);
    for (let i = 0; i < src.length; i++) src[i] = hashU(i % w, (i / w) | 0, 7);

    const fast = boxSumSeparable(src, w, h, r, false);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let naive = 0;
        for (let dy = -r; dy <= r; dy++) {
          const yy = Math.max(0, Math.min(h - 1, y + dy));
          for (let dx = -r; dx <= r; dx++) {
            const xx = Math.max(0, Math.min(w - 1, x + dx));
            naive += src[yy * w + xx];
          }
        }
        expect(fast[y * w + x]).toBeCloseTo(naive, 4);
      }
    }

    const jitter = smoothJitter(32, 32, 19, 2, true);
    const mean = jitter.reduce((a, b) => a + b, 0) / jitter.length;
    expect(Math.abs(mean)).toBeLessThan(0.15);
    expect(hashToroidal(35, -2, 32, 32, 5)).toBe(hashToroidal(3, 30, 32, 32, 5));
  });

  it("computes O(N) Meijster exact Euclidean distance transform matching analytical distances", () => {
    const w = 20,
      h = 20;
    const seeds = [
      [4, 5],
      [15, 14],
    ];
    const edt = exactEuclideanDistanceTransform(w, h, (i) => {
      const x = i % w,
        y = (i / w) | 0;
      return seeds.some(([sx, sy]) => sx === x && sy === y);
    });

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const expected = Math.min(
          Math.hypot(x - 4, y - 5),
          Math.hypot(x - 15, y - 14),
        );
        expect(edt[y * w + x]).toBeCloseTo(expected, 4);
      }
    }
  });
});

describe("@xprite/phase 2.5D intrinsic fields and cross-layer coupling", () => {
  it("reconstructs 2.5D normals, curvature, thin outlines, and internal clump ledges", () => {
    const sprite = createTestSprite(32, 32);
    const gbuf = reconstructLayerGBuffer25D({
      id: "tree",
      role: LayerRole.Canopy,
      pixels: sprite,
    });

    expect(gbuf.foregroundArea).toBeGreaterThan(100);
    expect(gbuf.clusters.length).toBeGreaterThanOrEqual(2);
    // Top thin outline color should match #20222e ([32, 34, 46, 255])
    expect(gbuf.dominantOutlineColor[0]).toBeCloseTo(32, 0);
    expect(gbuf.dominantOutlineColor[1]).toBeCloseTo(34, 0);

    // Internal clump transition around y=14 should reset ledgeRows to 0 and mark collisionLedge
    let internalLedges = 0;
    for (let y = 12; y <= 17; y++) {
      for (let x = 10; x <= 20; x++) {
        const idx = y * 32 + x;
        if (gbuf.foreground[idx] && gbuf.collisionLedge[idx]) internalLedges++;
      }
    }
    expect(internalLedges).toBeGreaterThan(0);
  });

  it("projects cross-layer wind shelter and treats WaterProps as inner shorelines", () => {
    const layers = createLayeredTestScene().map((l, i) =>
      reconstructLayerGBuffer25D(l, i),
    );
    const coupled = computeCrossLayerCoupling(layers, 135, true, false);
    const uncoupled = computeCrossLayerCoupling(layers, 135, false, false);

    // Under the canopy tree's 2.5D ground footprint (around x=18, y=23), shelter must be high when coupled,
    // while behind the top crown tip (x=22, y=6), shelter is 0 (no fake ground shadow cast behind the tree top!)
    const underTreeFootprintIdx = 23 * 48 + 18;
    const behindTreeTopIdx = 6 * 48 + 22;
    expect(coupled.shelter[underTreeFootprintIdx]).toBeGreaterThan(0.45);
    expect(coupled.shelter[behindTreeTopIdx]).toBe(0);
    expect(uncoupled.shelter[underTreeFootprintIdx]).toBe(0);

    // Water pixel right next to the inner WaterProp (x=12, y=33) must have shoreDistance == 1 in coupled mode,
    // whereas in uncoupled mode its distance to the outer pond bank (x=4..26, y=22..44) is 9!
    const nearInnerRockIdx = 33 * 48 + 12;
    expect(coupled.shoreDistance[nearInnerRockIdx]).toBeCloseTo(1.0, 3);
    expect(uncoupled.shoreDistance[nearInnerRockIdx]).toBeGreaterThan(7.0);
  });
});

describe("@xprite/phase bake, morphology, Oklab palette conservation, and evaluation", () => {
  it("preserves every pixel identically at Stage 0 and frontProgress 0", () => {
    const sceneInputs = createLayeredTestScene();
    const baked = bakeScenePhase(sceneInputs, {
      preset: PhasePresetId.WinterSnow,
    });
    const baseline = evaluateSceneFrame(baked, {
      stage: 0,
      frontProgress: 0,
      time: 0,
      particles: false,
    });
    const stage3 = evaluateSceneFrame(baked, {
      stage: 3,
      frontProgress: 0.5,
      time: 0,
      particles: false,
    });

    // Verify Stage 0 + frontProgress 0 matches direct layer alpha over-compositing pixel-for-pixel
    const expected = new Uint8ClampedArray(baked.width * baked.height * 4);
    for (const layer of sceneInputs) {
      const d = layer.pixels.data;
      for (let i = 0; i < baked.width * baked.height; i++) {
        if (d[i * 4 + 3] > 0) {
          expected[i * 4] = d[i * 4];
          expected[i * 4 + 1] = d[i * 4 + 1];
          expected[i * 4 + 2] = d[i * 4 + 2];
          expected[i * 4 + 3] = d[i * 4 + 3];
        }
      }
    }
    expect(Array.from(baseline.data)).toEqual(Array.from(expected));
    // And Stage 3 must differ (snow & ice applied)
    expect(Array.from(stage3.data)).not.toEqual(Array.from(expected));
  });

  it("places snow on dark metallic armor via delighting signal and wraps closed lifted outlines", () => {
    const darkArmor = createDarkArmorSprite(32, 32);
    const ours = bakeScenePhase(
      [{ id: "armor", role: LayerRole.Prop, pixels: darkArmor }],
      { preset: PhasePresetId.WinterSnow, layeredCoupling: true, morphology: true },
    );
    const baseline1D = bakeScenePhase(
      [{ id: "armor", role: LayerRole.Prop, pixels: darkArmor }],
      { preset: PhasePresetId.WinterSnow, layeredCoupling: false, morphology: false },
    );

    const ourSnowCount = ours.bakes[0].stageMap.filter((s) => s > 0).length;
    const baseSnowCount = baseline1D.bakes[0].stageMap.filter((s) => s > 0).length;

    // Naive 1D RGB brightness threshold skips dark armor completely (0 pixels), while 2.5D delighting succeeds!
    expect(baseSnowCount).toBe(0);
    expect(ourSnowCount).toBeGreaterThan(15);

    // Verify morphological lifted outline pixels exist above the helmet
    const liftedOutlines = ours.bakes[0].extrudeKind.filter(
      (k) => k === ExtrudeKind.LiftedOutline,
    ).length;
    expect(liftedOutlines).toBeGreaterThan(0);
  });

  it("conserves palette cardinality via Oklab LUT and round-trips Oklab conversions", () => {
    const [L, a, b] = rgbToOklab(120, 180, 95);
    const rgb = oklabToRgb(L, a, b);
    expect(rgb[0]).toBeCloseTo(120, 0);
    expect(rgb[1]).toBeCloseTo(180, 0);
    expect(rgb[2]).toBeCloseTo(95, 0);

    const gbuf = reconstructLayerGBuffer25D({
      id: "tree",
      role: LayerRole.Canopy,
      pixels: createTestSprite(32, 32),
    });
    const uniqueIn = new Set<number>();
    for (let i = 0; i < gbuf.foreground.length; i++) {
      if (!gbuf.foreground[i]) continue;
      const at = i * 4;
      uniqueIn.add(
        (gbuf.pixels.data[at] << 16) |
          (gbuf.pixels.data[at + 1] << 8) |
          gbuf.pixels.data[at + 2],
      );
    }

    const lut = createOklabPaletteLut([gbuf], [-0.03, 0.65, -1.9, 0.5], 1.0, [255, 180, 80, 255]);
    const uniqueOut = new Set<number>();
    for (const c of uniqueIn) {
      uniqueOut.add(lut.gradeBase((c >>> 16) & 255, (c >>> 8) & 255, c & 255));
    }
    // Output base palette cardinality never exceeds input palette cardinality!
    expect(uniqueOut.size).toBeLessThanOrEqual(uniqueIn.size);
  });

  it("evaluates thermal torch melting and stateless 2.5D colliding particles", () => {
    const baked = bakeScenePhase(createLayeredTestScene(), {
      preset: PhasePresetId.WinterSnow,
    });
    const frozenFrame = evaluateSceneFrame(baked, {
      stage: 4,
      frontProgress: 1.0,
      particles: false,
    });
    const meltedFrame = evaluateSceneFrame(baked, {
      stage: 4,
      frontProgress: 1.0,
      particles: false,
      thermalSources: [{ x: 10, y: 10, meltRadius: 14, lightRadius: 28 }],
    });

    // At (10, 10), meltedFrame should revert to the grass color while frozenFrame has snow
    const at = (10 * 48 + 10) * 4;
    expect(meltedFrame.data[at + 1]).not.toBe(frozenFrame.data[at + 1]);

    // Stateless particles: 0 particles at t=0, active particles at t=2.0, 0 particles past loopDuration
    const pool = createParticlePool(48, 48, 4, 80);
    expect(evaluateCollidingParticles(pool, baked, 0).length).toBe(0);
    expect(evaluateCollidingParticles(pool, baked, 2.5).length).toBeGreaterThan(5);
    expect(evaluateCollidingParticles(pool, baked, 19.9, 20.0).length).toBe(0);
  });

  it("handles Tier-2 single transparent sprite sheets and Tier-3 single flattened opaque images automatically", () => {
    // Tier 2: Single transparent-background sprite sheet with role="auto"
    const tier2Sprite = createTestSprite(32, 32);
    const tier2Bake = bakeScenePhase([
      { id: "sheet", role: LayerRole.Auto, pixels: tier2Sprite },
    ]);
    expect(tier2Bake.layers.length).toBe(1);
    expect(tier2Bake.layers[0].role).toBe(LayerRole.Prop);

    // Tier 3: Single 100% opaque flattened image with grass, water pond, and outlined prop
    const w = 48,
      h = 48;
    const flatData = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const at = (y * w + x) * 4;
        // Dominant olive grass background
        flatData[at] = 114;
        flatData[at + 1] = 148;
        flatData[at + 2] = 62;
        flatData[at + 3] = 255;
        // Blue water basin in lower-left
        if (x >= 4 && x <= 18 && y >= 28 && y <= 42) {
          flatData[at] = 48;
          flatData[at + 1] = 132;
          flatData[at + 2] = 188;
        }
        // Dark-outlined stone prop in upper-right
        if (x >= 28 && x <= 40 && y >= 10 && y <= 24) {
          const isBorder = x === 28 || x === 40 || y === 10 || y === 24;
          flatData[at] = isBorder ? 28 : 130;
          flatData[at + 1] = isBorder ? 30 : 134;
          flatData[at + 2] = isBorder ? 36 : 142;
        }
      }
    }
    const tier3Bake = bakeScenePhase({ width: w, height: h, data: flatData });
    // Honest conservative simple-background separation: NEVER guesses Water from blue/cyan hue,
    // and preserves the smooth border backdrop as LayerRole.Backdrop (zero blanket snow on backdrop!)
    expect(tier3Bake.layers.length).toBe(2);
    expect(tier3Bake.layers.map((l) => l.role)).toEqual([
      LayerRole.Backdrop,
      LayerRole.Prop,
    ]);
    expect(tier3Bake.bakes[0].stageMap.every((s) => s === 0)).toBe(true);
  });

  it("supports customizable PhaseSurfaceConfig parameters, all 9 presets, and fast cached rebaking", () => {
    const baker = createScenePhaseBaker(createLayeredTestScene());
    const shallowBake = baker.bake({
      preset: PhasePresetId.WinterSnow,
      surface: {
        roofSlopeDepth: 0.25,
        gableArchSlope: 0.15,
        celBandContrast: 0.85,
        cliffDrape: 0.2,
        microReliefWeight: 0.8,
        roadClearance: 0.9,
      },
    });
    const deepBake = baker.bake({
      preset: PhasePresetId.WinterSnow,
      surface: {
        roofSlopeDepth: 0.85,
        gableArchSlope: 0.65,
        celBandContrast: 0.2,
        cliffDrape: 0.9,
        microReliefWeight: 0.2,
        roadClearance: 0.1,
      },
    });

    // Higher roadClearance increases arrival rank on the path/ground layer, leaving more cleared road at Stage 2
    const shallowFrame = evaluateSceneFrame(shallowBake, { stage: 2, particles: false });
    const deepFrame = evaluateSceneFrame(deepBake, { stage: 2, particles: false });
    expect(Array.from(shallowFrame.data)).not.toEqual(Array.from(deepFrame.data));

    // Verify all 9 built-in presets bake and evaluate cleanly
    const presets = Object.values(PHASE_PRESETS);
    expect(presets.length).toBeGreaterThanOrEqual(9);
    for (const p of presets) {
      const b = baker.bake({ preset: p });
      const f = evaluateSceneFrame(b, { stage: 3, frontProgress: 0.75, time: 1.0 });
      expect(f.width).toBe(48);
      expect(f.height).toBe(48);
    }

    // Verify 100% declarative custom PhasePresetConfig (mixing operators + MKFX micro-operators with zero engine code edits)
    const customCrystalBlightPreset: PhasePresetConfig = {
      id: "custom-crystal-blight",
      name: "Custom Amethyst Crystal Blight",
      operators: {
        groundMode: GroundPhaseMode.TephraCaldera,
        propMode: PropPhaseMode.EpiphyticMoss,
        waterMode: WaterPhaseMode.MagmaCrust,
        enableSurfaceTufts: true,
        enableTaperedDrips: true,
        enableFractureVeins: true,
        preserveWaterBaseHue: true,
      },
      affinity: {
        normalAlignment: 0.35,
        curvature: 0.25,
        cavity: 0.3,
        boundaryDistance: -0.2,
        exposure: 0.2,
      },
      overlayRamp: [
        [44, 24, 68, 255],
        [78, 42, 118, 255],
        [124, 72, 178, 255],
        [176, 122, 228, 255],
        [232, 198, 255, 255],
      ],
      waterRamp: [
        [28, 18, 44, 255],
        [168, 84, 242, 255],
        [52, 34, 78, 255],
        [136, 56, 204, 255],
        [236, 192, 255, 255],
      ],
      rimColor: [242, 214, 255, 255],
      overhangColor: [154, 96, 214, 255],
      baseOklabShift: [-0.04, 0.72, -1.1, 0.45],
      torchColor: [212, 120, 255, 255],
      particleKind: ParticleKind.Firefly,
      enableSandpileSlide: false,
      enableOverhangFilaments: true,
      erodeOnFinalStage: false,
    };

    const customBake = baker.bake({ preset: customCrystalBlightPreset });
    const customFrame = evaluateSceneFrame(customBake, {
      stage: 4,
      frontProgress: 0.85,
      time: 1.5,
    });
    expect(customFrame.width).toBe(48);
    expect(customFrame.height).toBe(48);
  });

  it("accumulates snow on secondary lower ledges of flat-top towers and fuller tiered conifer boughs", () => {
    // 1. Flat-top watchtower (56x80) with top deck (y=4..24), dark shaft (y=25..50),
    //    and a bright horizontal wooden doorway arch / palisade rim (y=52..54) above dark vertical wall (y=56..78)
    const w = 72,
      h = 88;
    const towerData = new Uint8ClampedArray(w * h * 4);
    const setPx = (buf: Uint8ClampedArray, x: number, y: number, r: number, g: number, b: number) => {
      const at = (y * w + x) * 4;
      buf[at] = r;
      buf[at + 1] = g;
      buf[at + 2] = b;
      buf[at + 3] = 255;
    };
    for (let y = 4; y <= 82; y++) {
      const x0 = y <= 26 ? 8 : y >= 50 ? 10 : 14;
      const x1 = y <= 26 ? 63 : y >= 50 ? 61 : 57;
      for (let x = x0; x <= x1; x++) {
        const isBorder = x === x0 || x === x1 || y === 4 || y === 82;
        if (isBorder || y === 26 || y === 51 || y === 55) {
          setPx(towerData, x, y, 28, 30, 42);
        } else if (y < 26) {
          setPx(towerData, x, y, 212, 178, 114); // Bright flat top deck
        } else if (y < 51) {
          setPx(towerData, x, y, 68, 92, 120); // Dark vertical stone shaft
        } else if (y >= 52 && y <= 54) {
          setPx(towerData, x, y, 218, 181, 112); // Bright lower horizontal palisade / arch rim
        } else {
          setPx(towerData, x, y, 96, 76, 62); // Vertical shaded planks below
        }
      }
    }
    const towerBake = bakeScenePhase([{ id: "tower", role: LayerRole.Prop, pixels: { width: w, height: h, data: towerData } }], {
      preset: PhasePresetId.WinterSnow,
    });
    let lowerLedgeSnow = 0;
    let verticalShaftSnow = 0;
    for (let x = 16; x <= 55; x++) {
      for (let y = 52; y <= 54; y++) {
        if (towerBake.bakes[0].stageMap[y * w + x] > 0) lowerLedgeSnow++;
      }
      for (let y = 34; y <= 46; y++) {
        if (towerBake.bakes[0].stageMap[y * w + x] > 0) verticalShaftSnow++;
      }
    }
    expect(lowerLedgeSnow).toBeGreaterThan(20);
    expect(verticalShaftSnow).toBe(0);

    // 2. Conical multi-tier pine tree (vertical brightness gradient: bright apex -> mid-green lower tiers + dark underside creases)
    const pineData = new Uint8ClampedArray(w * h * 4);
    for (let y = 6; y <= 76; y++) {
      const frac = (y - 6) / 70;
      const tierPhase = ((y - 6) % 12) / 12;
      const halfW = Math.max(1, Math.round(2 + frac * 24 + (tierPhase > 0.5 ? 2 : 0)));
      const x0 = 36 - halfW;
      const x1 = 36 + halfW;
      for (let x = x0; x <= x1; x++) {
        if (x === x0 || x === x1 || y === 6 || y === 76) {
          setPx(pineData, x, y, 26, 30, 38);
        } else {
          // Each tier has a lit upper band (tierPhase < 0.65) and a dark evergreen shadow underside (tierPhase >= 0.75)
          const isCrease = tierPhase >= 0.75;
          const baseG = isCrease ? 72 : Math.round(188 - frac * 52);
          setPx(pineData, x, y, Math.round(baseG * 0.42), baseG, Math.round(baseG * 0.46));
        }
      }
    }
    const pineBake = bakeScenePhase([{ id: "pine", role: LayerRole.Canopy, pixels: { width: w, height: h, data: pineData } }], {
      preset: PhasePresetId.WinterSnow,
    });
    let totalCrown = 0;
    let snowyCrown = 0;
    let lowerHalfSnow = 0;
    for (let y = 6; y <= 72; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (!pineBake.layers[0].foreground[idx]) continue;
        totalCrown++;
        if (pineBake.bakes[0].stageMap[idx] > 0) {
          snowyCrown++;
          if (y >= 42) lowerHalfSnow++;
        }
      }
    }
    const pineRatio = snowyCrown / Math.max(1, totalCrown);
    expect(pineRatio).toBeGreaterThan(0.33);
    expect(pineRatio).toBeLessThan(0.75);
    expect(lowerHalfSnow).toBeGreaterThan(80);
  });

  it("generalizes across scales (tiny 24x24 cottage, giant 200x180 castle), non-green fantasy trees, and declarative bridge erosion", () => {
    // 1. Tiny 24x24 RPG cottage (previously rejected by hardcoded >= 44px / >= 1350px)
    const cw = 64,
      ch = 64;
    const cottageData = new Uint8ClampedArray(cw * ch * 4);
    const put = (buf: Uint8ClampedArray, W: number, x: number, y: number, r: number, g: number, b: number) => {
      const at = (y * W + x) * 4;
      buf[at] = r;
      buf[at + 1] = g;
      buf[at + 2] = b;
      buf[at + 3] = 255;
    };
    for (let y = 16; y <= 40; y++) {
      const ry = y - 16;
      const halfW = ry < 10 ? 3 + ry : 12;
      for (let x = 32 - halfW; x <= 32 + halfW; x++) {
        const isOut = x === 32 - halfW || x === 32 + halfW || y === 16 || y === 40 || y === 28;
        if (isOut) put(cottageData, cw, x, y, 24, 24, 34);
        else if (y < 28) put(cottageData, cw, x, y, 185, 92, 68); // Red tiled roof
        else put(cottageData, cw, x, y, 210, 202, 184); // Cream wall
      }
    }
    const cottageBake = bakeScenePhase(
      [{ id: "mini-cottage", role: LayerRole.Prop, pixels: { width: cw, height: ch, data: cottageData } }],
      { preset: PhasePresetId.WinterSnow },
    );
    let roofSnow = 0,
      wallSnow = 0;
    for (let y = 17; y <= 27; y++) {
      for (let x = 20; x <= 44; x++) if (cottageBake.bakes[0].stageMap[y * cw + x] > 0) roofSnow++;
    }
    for (let y = 30; y <= 36; y++) {
      for (let x = 22; x <= 42; x++) if (cottageBake.bakes[0].stageMap[y * cw + x] > 0) wallSnow++;
    }
    expect(roofSnow).toBeGreaterThan(40);
    expect(wallSnow).toBe(0);

    // 2. Giant 200x180 castle on a 320x256 canvas (previously rejected by hardcoded <= 165px)
    const gw = 320,
      gh = 256;
    const castleData = new Uint8ClampedArray(gw * gh * 4);
    for (let y = 30; y <= 210; y++) {
      for (let x = 60; x <= 260; x++) {
        const isOut = x === 60 || x === 260 || y === 30 || y === 210 || y === 78;
        if (isOut) put(castleData, gw, x, y, 26, 28, 36);
        else if (y < 78) put(castleData, gw, x, y, 214, 186, 128); // Flat castle deck
        else put(castleData, gw, x, y, 88, 96, 114); // Tall stone curtain wall
      }
    }
    const castleBake = bakeScenePhase(
      [{ id: "giant-castle", role: LayerRole.Prop, pixels: { width: gw, height: gh, data: castleData } }],
      { preset: PhasePresetId.WinterSnow },
    );
    let castleDeckSnow = 0;
    for (let y = 34; y <= 74; y++) {
      for (let x = 70; x <= 250; x++) if (castleBake.bakes[0].stageMap[y * gw + x] > 0) castleDeckSnow++;
    }
    expect(castleDeckSnow).toBeGreaterThan(3000);

    // 3. Purple alien / fantasy tree (ZERO green pixels!) on BOTH Canopy & Prop layers
    const pw = 64,
      ph = 64;
    const purpleTree = new Uint8ClampedArray(pw * ph * 4);
    // Draw attached wooden trunk first (`y=38..54`), then draw purple foliage crown over it (`y=9..41`)
    for (let y = 38; y <= 54; y++) {
      for (let x = 28; x <= 36; x++) {
        if (x === 28 || x === 36 || y === 54) put(purpleTree, pw, x, y, 28, 22, 30);
        else put(purpleTree, pw, x, y, 122, 86, 56); // Warm brown trunk
      }
    }
    for (let y = 8; y <= 42; y++) {
      for (let x = 14; x <= 50; x++) {
        const d = Math.hypot((x - 32) / 17, (y - 25) / 16);
        if (d > 1.0) continue;
        if (d > 0.9) put(purpleTree, pw, x, y, 28, 22, 38);
        else {
          const lit = y < 22 ? 1.15 : y < 32 ? 0.92 : 0.68;
          put(purpleTree, pw, x, y, Math.min(255, Math.round(145 * lit)), Math.round(62 * lit), Math.min(255, Math.round(188 * lit)));
        }
      }
    }
    // On explicit LayerRole.Canopy with explicit caller-declared `phaseMask` (1 = foliage, 0 = trunk),
    // hue-agnostic foliage senescence transitions the full purple crown while preserving the trunk without
    // structural height/width stem guessing; on LayerRole.Prop, no tree-category guess occurs.
    const foliageMask = new Uint8Array(pw * ph);
    for (let y = 8; y <= 42; y++) {
      for (let x = 14; x <= 50; x++) {
        const d = Math.hypot((x - 32) / 17, (y - 25) / 16);
        if (d <= 1.0) foliageMask[y * pw + x] = 1;
      }
    }
    const canopySakura = bakeScenePhase(
      [
        {
          id: "purple-tree",
          role: LayerRole.Canopy,
          phaseMask: foliageMask,
          pixels: { width: pw, height: ph, data: purpleTree },
        },
      ],
      { preset: PhasePresetId.SpringSakura },
    );
    let crownTurned = 0,
      trunkTurned = 0;
    for (let y = 12; y <= 38; y++) {
      for (let x = 18; x <= 46; x++) {
        const i = y * pw + x;
        if (canopySakura.layers[0].foreground[i] && canopySakura.bakes[0].stageMap[i] > 0) crownTurned++;
      }
    }
    for (let y = 45; y <= 52; y++) {
      for (let x = 29; x <= 35; x++) {
        const i = y * pw + x;
        if (canopySakura.bakes[0].stageMap[i] > 0) trunkTurned++;
      }
    }
    expect(crownTurned).toBeGreaterThan(350);
    expect(trunkTurned).toBe(0);

    const propSakura = bakeScenePhase(
      [{ id: "purple-prop", role: LayerRole.Prop, pixels: { width: pw, height: ph, data: purpleTree } }],
      { preset: PhasePresetId.SpringSakura },
    );
    let propTopPetals = 0,
      propTrunkPetals = 0;
    for (let y = 10; y <= 24; y++) {
      for (let x = 18; x <= 46; x++) {
        if (propSakura.bakes[0].stageMap[y * pw + x] > 0) propTopPetals++;
      }
    }
    for (let y = 45; y <= 52; y++) {
      for (let x = 29; x <= 35; x++) {
        if (propSakura.bakes[0].stageMap[y * pw + x] > 0) propTrunkPetals++;
      }
    }
    expect(propTopPetals).toBeGreaterThan(5);
    expect(propTopPetals).toBeLessThan(200);
    expect(propTrunkPetals).toBe(0);

    // 4. Declarative `erodeElevatedPaths` dissolves over-water bridge at 100% EmberDissolve
    const bw = 48,
      bh = 48;
    const waterBuf = new Uint8ClampedArray(bw * bh * 4);
    const bridgeBuf = new Uint8ClampedArray(bw * bh * 4);
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        put(waterBuf, bw, x, y, 48, 120, 175);
        if (x >= 8 && x <= 40 && y >= 18 && y <= 28) {
          const isEdge = x === 8 || x === 40 || y === 18 || y === 28 || x % 4 === 0;
          put(bridgeBuf, bw, x, y, isEdge ? 32 : 148, isEdge ? 28 : 108, isEdge ? 26 : 68);
        }
      }
    }
    const emberBridgeBake = bakeScenePhase(
      [
        { id: "water", role: LayerRole.Water, zIndex: 0, pixels: { width: bw, height: bh, data: waterBuf } },
        { id: "bridge", role: LayerRole.Path, zIndex: 1, pixels: { width: bw, height: bh, data: bridgeBuf } },
      ],
      { preset: PhasePresetId.EmberDissolve },
    );
    const ember100 = evaluateSceneFrame(emberBridgeBake, { stage: 4, frontProgress: 1.0, particles: false });
    // At 100% progress, the wooden bridge must have dissolved into the scorched water (no surviving brown planks)
    let survivingWood = 0;
    for (let y = 19; y <= 27; y++) {
      for (let x = 10; x <= 38; x++) {
        const at = (y * bw + x) * 4;
        if (ember100.data[at] > 100 && ember100.data[at + 1] > 70 && ember100.data[at + 2] < 80) survivingWood++;
      }
    }
    expect(survivingWood).toBe(0);
  });

  it("avoids vertical trunk-touch leaks and horizontal compCrownMaxY cuts on merged multi-tree groves", () => {
    // Construct a single connected Canopy component containing 3 overlapping outlined round trees:
    // - Two wide upper trees side-by-side (y=8..36, x=16..108)
    // - One lower foreground tree (y=40..72, x=24..64) whose top outline touches the upper-left
    //   tree's brown trunk at y=37..39, making the grove 100px wide at the top and only 40px wide
    //   at the bottom (so global `compCrownMaxY` falls above the lower tree's lower dome!).
    const w = 128;
    const h = 96;
    const data = new Uint8ClampedArray(w * h * 4);
    const put = (x: number, y: number, r: number, g: number, b: number) => {
      if (x < 0 || x >= w || y < 0 || y >= h) return;
      const at = (y * w + x) * 4;
      data[at] = r;
      data[at + 1] = g;
      data[at + 2] = b;
      data[at + 3] = 255;
    };
    const drawTree = (cx: number, cy: number, rx: number, ry: number, trunkH: number) => {
      // Brown trunk below crown
      for (let y = cy + ry - 2; y <= cy + ry + trunkH; y++) {
        for (let x = cx - 4; x <= cx + 4; x++) {
          put(x, y, 138, 86, 62);
        }
      }
      // Outlined green foliage dome
      for (let y = cy - ry; y <= cy + ry; y++) {
        for (let x = cx - rx; x <= cx + rx; x++) {
          const d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
          if (d <= 1.0) {
            const isOutline = d > 0.84;
            if (isOutline) {
              put(x, y, 22, 26, 30);
            } else {
              const lit = y < cy + 2;
              put(x, y, lit ? 104 : 74, lit ? 168 : 124, lit ? 96 : 82);
            }
          }
        }
      }
    };
    // Upper-left tree (cx=44, cy=22, rx=20, ry=14 -> bottom crown y=36, trunk y=34..40)
    drawTree(44, 22, 20, 14, 4);
    // Upper-right tree touching upper-left (cx=80, cy=22, rx=20, ry=14)
    drawTree(80, 22, 20, 14, 4);
    // Lower foreground tree whose top outline (y=40) touches upper-left tree's trunk!
    drawTree(44, 54, 20, 14, 4);

    const bake = bakeScenePhase(
      [{ id: "grove", role: LayerRole.Canopy, pixels: { width: w, height: h, data } }],
      { preset: PhasePresetId.WinterSnow },
    );
    const stageMap = bake.bakes[0].stageMap;

    // 1. Upper-left tree's trunk (x=41..47, y=37..39) touching the lower tree must NOT receive vertical snow leak
    let trunkSnow = 0;
    for (let y = 37; y <= 39; y++) {
      for (let x = 41; x <= 47; x++) {
        if (stageMap[y * w + x] > 0) trunkSnow++;
      }
    }
    expect(trunkSnow).toBe(0);

    // 2. Lower foreground tree's foliage dome (y=43..55, x=30..58) must receive cohesive snow
    //    (not chopped off horizontally by global `compCrownMaxY`)
    let lowerDomeSnow = 0;
    for (let y = 43; y <= 55; y++) {
      for (let x = 30; x <= 58; x++) {
        if (stageMap[y * w + x] > 0) lowerDomeSnow++;
      }
    }
    expect(lowerDomeSnow).toBeGreaterThan(120);
  });

  it("generalizes without hardcoded assumptions: touching conifers, dual-biome ground, infinite declarative particles, and wind-tilted rain", () => {
    // 1. Two side-by-side touching outlined pine trees split topologically so both remain conical
    const w = 112;
    const h = 84;
    const pinesData = new Uint8ClampedArray(w * h * 4);
    const put = (buf: Uint8ClampedArray, W: number, x: number, y: number, r: number, g: number, b: number) => {
      if (x < 0 || x >= W || y < 0 || y >= h) return;
      const at = (y * W + x) * 4;
      buf[at] = r;
      buf[at + 1] = g;
      buf[at + 2] = b;
      buf[at + 3] = 255;
    };
    const drawPine = (cx: number) => {
      for (let y = 6; y <= 70; y++) {
        const frac = (y - 6) / 64;
        const tierPhase = ((y - 6) % 12) / 12;
        const halfW = Math.max(1, Math.round(2 + frac * 22 + (tierPhase > 0.5 ? 2 : 0)));
        for (let x = cx - halfW; x <= cx + halfW; x++) {
          if (x === cx - halfW || x === cx + halfW || y === 6 || y === 70) {
            put(pinesData, w, x, y, 22, 26, 34);
          } else {
            const gVal = tierPhase >= 0.75 ? 68 : Math.round(182 - frac * 48);
            put(pinesData, w, x, y, Math.round(gVal * 0.42), gVal, Math.round(gVal * 0.46));
          }
        }
      }
    };
    // Positioned so their lower skirts touch horizontally (cx=30 and cx=78 -> skirts meet at x=54!)
    drawPine(30);
    drawPine(78);
    const pinesBake = bakeScenePhase(
      [{ id: "touching-pines", role: LayerRole.Canopy, pixels: { width: w, height: h, data: pinesData } }],
      { preset: PhasePresetId.WinterSnow },
    );
    let leftLowerSnow = 0;
    let rightLowerSnow = 0;
    for (let y = 40; y <= 66; y++) {
      for (let x = 8; x <= 52; x++) if (pinesBake.bakes[0].stageMap[y * w + x] > 0) leftLowerSnow++;
      for (let x = 56; x <= 100; x++) if (pinesBake.bakes[0].stageMap[y * w + x] > 0) rightLowerSnow++;
    }
    expect(leftLowerSnow).toBeGreaterThan(45);
    expect(rightLowerSnow).toBeGreaterThan(45);

    // 2. Dual-biome ground (left half green grass, right half warm sand): neither biome should falsely trigger cliff penalties
    const gw = 96;
    const gh = 64;
    const dualGround = new Uint8ClampedArray(gw * gh * 4);
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        const at = (y * gw + x) * 4;
        const isSand = x >= gw / 2;
        dualGround[at] = isSand ? 214 : 112;
        dualGround[at + 1] = isSand ? 186 : 164;
        dualGround[at + 2] = isSand ? 124 : 78;
        dualGround[at + 3] = 255;
      }
    }
    const dualBake = bakeScenePhase(
      [{ id: "dual", role: LayerRole.Ground, pixels: { width: gw, height: gh, data: dualGround } }],
      { preset: PhasePresetId.WinterSnow },
    );
    const dualFrame = evaluateSceneFrame(dualBake, { stage: 3, frontProgress: 0.78, particles: false });
    let grassSnow = 0;
    let sandSnow = 0;
    for (let y = 4; y < gh - 4; y++) {
      for (let x = 4; x < gw - 4; x++) {
        const at = (y * gw + x) * 4;
        const isSnow = dualFrame.data[at] > 180 && dualFrame.data[at + 2] > 200;
        if (isSnow) {
          if (x < gw / 2 - 2) grassSnow++;
          else if (x > gw / 2 + 2) sandSnow++;
        }
      }
    }
    expect(grassSnow).toBeGreaterThan(200);
    expect(sandSnow).toBeGreaterThan(200);

    // 3. Particles never stop after t=17s and inherit custom preset overlayRamp colors declaratively
    const customPreset = {
      ...PHASE_PRESETS[PhasePresetId.WinterSnow],
      overlayRamp: [
        [40, 20, 60, 255],
        [80, 30, 120, 255],
        [200, 40, 220, 255],
        [235, 90, 245, 255],
        [255, 160, 255, 255],
      ] as const,
    };
    const darkBg = new Uint8ClampedArray(64 * 64 * 4);
    for (let i = 0; i < 64 * 64; i++) {
      darkBg[i * 4] = 20;
      darkBg[i * 4 + 1] = 24;
      darkBg[i * 4 + 2] = 30;
      darkBg[i * 4 + 3] = 255;
    }
    const customBake = bakeScenePhase(
      [{ id: "bg", role: LayerRole.Ground, pixels: { width: 64, height: 64, data: darkBg } }],
      { preset: customPreset },
    );
    const lateFrame = evaluateSceneFrame(customBake, { stage: 0, frontProgress: 0, time: 35.0, particles: true });
    let customMagentaParticles = 0;
    for (let i = 0; i < 64 * 64; i++) {
      const at = i * 4;
      if (lateFrame.data[at] >= 195 && lateFrame.data[at + 2] >= 215) {
        customMagentaParticles++;
      }
    }
    expect(customMagentaParticles).toBeGreaterThan(5);
  });

  it("keeps falling snow on upward tops and avoids bottom/wall seepage on floating transparent sprites", () => {
    const w = 64,
      h = 64;
    const crate = new Uint8ClampedArray(w * h * 4);
    const setPx = (x: number, y: number, r: number, g: number, b: number) => {
      const at = (y * w + x) * 4;
      crate[at] = r;
      crate[at + 1] = g;
      crate[at + 2] = b;
      crate[at + 3] = 255;
    };
    // 32x32 front-facing wooden crate on transparent background (no ground layer!)
    for (let y = 16; y < 48; y++) {
      for (let x = 16; x < 48; x++) {
        const isBorder = x === 16 || x === 47 || y === 16 || y === 47 || y === 21 || y === 42;
        if (isBorder) setPx(x, y, 36, 26, 30);
        else setPx(x, y, 162, 102, 74);
      }
    }
    const baked = bakeScenePhase(
      [{ id: "crate", role: LayerRole.Auto, pixels: { width: w, height: h, data: crate } }],
      { preset: PhasePresetId.WinterSnow },
    );
    let topSnow = 0;
    let midWallSnow = 0;
    let bottomSnow = 0;
    for (let x = 18; x < 46; x++) {
      for (let y = 16; y <= 20; y++) if (baked.bakes[0].stageMap[y * w + x] > 0) topSnow++;
      for (let y = 26; y <= 38; y++) if (baked.bakes[0].stageMap[y * w + x] > 0) midWallSnow++;
      for (let y = 44; y <= 47; y++) if (baked.bakes[0].stageMap[y * w + x] > 0) bottomSnow++;
    }
    expect(topSnow).toBeGreaterThan(40);
    expect(midWallSnow).toBe(0);
    expect(bottomSnow).toBe(0);
  });
});

describe("@xprite/phase causal counterfactuals, conservative entry points, and custom light GT", () => {
  it("gives identical positive top-edge snow on textureless flat solid rects regardless of dark/light/black albedo", () => {
    const w = 48;
    const h = 48;
    const counts: number[] = [];
    for (const v of [0, 48, 200]) {
      const data = new Uint8ClampedArray(w * h * 4);
      for (let y = 14; y < 34; y++) {
        for (let x = 10; x < 38; x++) {
          const at = (y * w + x) * 4;
          data[at] = v;
          data[at + 1] = v;
          data[at + 2] = v;
          data[at + 3] = 255;
        }
      }
      const baked = bakeScenePhase({ width: w, height: h, data }, { preset: PhasePresetId.WinterSnow });
      let top = 0;
      let bot = 0;
      for (let y = 14; y < 34; y++) {
        for (let x = 10; x < 38; x++) {
          if (baked.bakes[0].stageMap[y * w + x] > 0) {
            if (y < 22) top++;
            if (y >= 28) bot++;
          }
        }
      }
      expect(top).toBeGreaterThan(35);
      expect(bot).toBe(0);
      counts.push(top);
    }
    expect(counts[0]).toBe(counts[1]);
    expect(counts[1]).toBe(counts[2]);
  });

  it("never infers layer role from arbitrary layer IDs or names in Auto mode and preserves explicit Backdrop", () => {
    const w = 48;
    const h = 48;
    const bgData = new Uint8ClampedArray(w * h * 4);
    const propData = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      bgData[i * 4] = 36;
      bgData[i * 4 + 1] = 48;
      bgData[i * 4 + 2] = 88;
      bgData[i * 4 + 3] = 255;
    }
    for (let y = 16; y < 34; y++) {
      for (let x = 14; x < 34; x++) {
        const at = (y * w + x) * 4;
        propData[at] = 128;
        propData[at + 1] = 132;
        propData[at + 2] = 140;
        propData[at + 3] = 255;
      }
    }
    const bakeA = bakeScenePhase([
      { id: "sky", role: LayerRole.Backdrop, zIndex: 0, pixels: { width: w, height: h, data: bgData } },
      { id: "257", role: LayerRole.Auto, zIndex: 1, pixels: { width: w, height: h, data: propData } },
    ]);
    const bakeB = bakeScenePhase([
      { id: "sky", role: LayerRole.Backdrop, zIndex: 0, pixels: { width: w, height: h, data: bgData } },
      { id: "rainwater-tank", role: LayerRole.Auto, zIndex: 1, pixels: { width: w, height: h, data: propData } },
    ]);
    expect(bakeA.layers[0].role).toBe(LayerRole.Backdrop);
    expect(bakeA.bakes[0].stageMap.every((s) => s === 0)).toBe(true);
    expect(bakeA.layers[1].role).toBe(LayerRole.Prop);
    expect(bakeB.layers[1].role).toBe(LayerRole.Prop);
    expect(Array.from(bakeA.bakes[1].stageMap)).toEqual(Array.from(bakeB.bakes[1].stageMap));
    expect(Array.from(bakeA.bakes[1].continuousRank)).toEqual(Array.from(bakeB.bakes[1].continuousRank));

    // Multi-layer Auto full-canvas opaque scenic layers must NOT default to 100% Ground snow
    const scenicAuto = bakeScenePhase([
      { id: "back", role: LayerRole.Auto, zIndex: 0, pixels: { width: w, height: h, data: bgData } },
      { id: "front", role: LayerRole.Auto, zIndex: 1, pixels: { width: w, height: h, data: propData } },
    ]);
    expect(scenicAuto.layers[0].role).toBe(LayerRole.Prop);
    expect(scenicAuto.bakes[0].stageMap.filter((s) => s > 0).length).toBe(0);
  });

  it("treats identical Path slabs identically over Water vs over a dry empty gully", () => {
    const w = 64;
    const h = 48;
    const waterBuf = new Uint8ClampedArray(w * h * 4);
    const groundBuf = new Uint8ClampedArray(w * h * 4);
    const slabBuf = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const at = (y * w + x) * 4;
        if (x >= 16 && x < 48) {
          waterBuf[at] = 50;
          waterBuf[at + 1] = 130;
          waterBuf[at + 2] = 185;
          waterBuf[at + 3] = 255;
        } else {
          groundBuf[at] = 96;
          groundBuf[at + 1] = 148;
          groundBuf[at + 2] = 74;
          groundBuf[at + 3] = 255;
        }
        if (x >= 16 && x < 48 && y >= 18 && y <= 29) {
          const isEdge = y === 18 || y === 29 || x % 4 === 0;
          slabBuf[at] = isEdge ? 42 : 148;
          slabBuf[at + 1] = isEdge ? 32 : 112;
          slabBuf[at + 2] = isEdge ? 28 : 74;
          slabBuf[at + 3] = 255;
        }
      }
    }
    const overWater = bakeScenePhase([
      { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: { width: w, height: h, data: groundBuf } },
      { id: "water", role: LayerRole.Water, zIndex: 1, pixels: { width: w, height: h, data: waterBuf } },
      { id: "slab", role: LayerRole.Path, zIndex: 2, pixels: { width: w, height: h, data: slabBuf } },
    ]);
    const overDryGully = bakeScenePhase([
      { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: { width: w, height: h, data: groundBuf } },
      { id: "slab", role: LayerRole.Path, zIndex: 2, pixels: { width: w, height: h, data: slabBuf } },
    ]);
    expect(Array.from(overWater.bakes[2].stageMap)).toEqual(Array.from(overDryGully.bakes[1].stageMap));
    expect(Array.from(overWater.bakes[2].continuousRank)).toEqual(Array.from(overDryGully.bakes[1].continuousRank));
    expect(Array.from(overWater.bakes[2].toneMap)).toEqual(Array.from(overDryGully.bakes[1].toneMap));
  });

  it("blocks snow under same-layer L-overhangs and higher-Z occluders without shifting unoccluded regions", () => {
    const w = 64;
    const h = 64;
    // 1. Same-layer L-overhang vs open step (identical lower shelf geometry!)
    const drawShelf = (withOverhang: boolean) => {
      const data = new Uint8ClampedArray(w * h * 4);
      const fill = (x0: number, x1: number, y0: number, y1: number) => {
        for (let y = y0; y <= y1; y++)
          for (let x = x0; x <= x1; x++) {
            const at = (y * w + x) * 4;
            data[at] = 140;
            data[at + 1] = 142;
            data[at + 2] = 148;
            data[at + 3] = 255;
          }
      };
      // Vertical spine (x=10..17, y=12..50) + lower shelf (x=18..48, y=38..50)
      fill(10, 17, 12, 50);
      fill(18, 48, 38, 50);
      if (withOverhang) fill(18, 48, 12, 22);
      return { width: w, height: h, data };
    };
    const openBake = bakeScenePhase(drawShelf(false), { windAngle: 90 });
    const overhangBake = bakeScenePhase(drawShelf(true), { windAngle: 90 });
    let openShelfSnow = 0;
    let shelteredShelfSnow = 0;
    for (let y = 38; y <= 44; y++) {
      for (let x = 22; x <= 44; x++) {
        if (openBake.bakes[0].stageMap[y * w + x] > 0) openShelfSnow++;
        if (overhangBake.bakes[0].stageMap[y * w + x] > 0) shelteredShelfSnow++;
      }
    }
    expect(openShelfSnow).toBeGreaterThan(40);
    expect(shelteredShelfSnow).toBe(0);

    // 2. Higher-Z occluder over left half of a lower-Z prop must block left half without altering right half ranks!
    const propBuf = new Uint8ClampedArray(w * h * 4);
    const occBuf = new Uint8ClampedArray(w * h * 4);
    for (let y = 34; y <= 50; y++) {
      for (let x = 8; x <= 56; x++) {
        const at = (y * w + x) * 4;
        propBuf[at] = 150; propBuf[at + 1] = 150; propBuf[at + 2] = 155; propBuf[at + 3] = 255;
      }
    }
    for (let y = 14; y <= 22; y++) {
      for (let x = 6; x <= 30; x++) {
        const at = (y * w + x) * 4;
        occBuf[at] = 120; occBuf[at + 1] = 120; occBuf[at + 2] = 130; occBuf[at + 3] = 255;
      }
    }
    const clearProp = bakeScenePhase(
      [{ id: "box", role: LayerRole.Prop, zIndex: 1, pixels: { width: w, height: h, data: propBuf } }],
      { windAngle: 90 },
    );
    const occludedProp = bakeScenePhase(
      [
        { id: "box", role: LayerRole.Prop, zIndex: 1, pixels: { width: w, height: h, data: propBuf } },
        { id: "roof", role: LayerRole.Prop, zIndex: 2, pixels: { width: w, height: h, data: occBuf } },
      ],
      { windAngle: 90 },
    );
    let leftClear = 0, leftOcc = 0;
    for (let y = 34; y <= 38; y++) {
      for (let x = 10; x <= 26; x++) {
        if (clearProp.bakes[0].stageMap[y * w + x] > 0) leftClear++;
        if (occludedProp.bakes[0].stageMap[y * w + x] > 0) leftOcc++;
      }
      // Unoccluded right half must retain identical local arrival ranks (zero quantile leakage!)
      for (let x = 38; x <= 52; x++) {
        expect(occludedProp.bakes[0].continuousRank[y * w + x]).toBe(
          clearProp.bakes[0].continuousRank[y * w + x],
        );
      }
    }
    expect(leftClear).toBeGreaterThan(25);
    expect(leftOcc).toBe(0);
  });

  it("distinguishes floating projection overlap from explicit grounded contact", () => {
    const w = 48;
    const h = 48;
    const groundBuf = new Uint8ClampedArray(w * h * 4);
    const propBuf = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      groundBuf[i * 4] = 92; groundBuf[i * 4 + 1] = 148; groundBuf[i * 4 + 2] = 74; groundBuf[i * 4 + 3] = 255;
    }
    for (let y = 12; y <= 36; y++) {
      for (let x = 14; x <= 34; x++) {
        const at = (y * w + x) * 4;
        propBuf[at] = 140; propBuf[at + 1] = 140; propBuf[at + 2] = 144; propBuf[at + 3] = 255;
      }
    }
    const overlapOnly = bakeScenePhase([
      { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: { width: w, height: h, data: groundBuf } },
      { id: "crate", role: LayerRole.Prop, zIndex: 1, pixels: { width: w, height: h, data: propBuf } },
    ]);
    const groundedExplicit = bakeScenePhase([
      { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: { width: w, height: h, data: groundBuf } },
      { id: "crate", role: LayerRole.Prop, zIndex: 1, grounded: true, pixels: { width: w, height: h, data: propBuf } },
    ]);
    let botOverlap = 0;
    let botGrounded = 0;
    for (let x = 16; x <= 32; x++) {
      for (let y = 34; y <= 36; y++) {
        if (overlapOnly.bakes[1].stageMap[y * w + x] > 0) botOverlap++;
        if (groundedExplicit.bakes[1].stageMap[y * w + x] > 0) botGrounded++;
      }
    }
    expect(botOverlap).toBe(0);
    expect(botGrounded).toBeGreaterThan(20);
  });

  it("propagates custom paintedLightAngle GT through public baker cache independently of windAngle", () => {
    // Shaded sphere lit from top-left (135 deg) with known analytical Lambert shading
    const w = 48;
    const h = 48;
    const data = new Uint8ClampedArray(w * h * 4);
    const gtAngle = 135;
    const gtRad = (gtAngle * Math.PI) / 180;
    const lx = Math.cos(gtRad) * Math.cos(Math.PI / 4);
    const ly = Math.sin(gtRad) * Math.cos(Math.PI / 4);
    const lz = Math.sin(Math.PI / 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = (x - 23.5) / 16;
        const dy = (23.5 - y) / 16; // +Y up
        const r2 = dx * dx + dy * dy;
        if (r2 > 1) continue;
        const nz = Math.sqrt(1 - r2);
        const diff = Math.max(0, dx * lx + dy * ly + nz * lz);
        const v = Math.round(45 + 195 * diff);
        const at = (y * w + x) * 4;
        data[at] = v; data[at + 1] = v; data[at + 2] = v; data[at + 3] = 255;
      }
    }
    const baker = createScenePhaseBaker({ width: w, height: h, data });
    const autoBake = baker.bake({ windAngle: 90 });
    const gtBake = baker.bake({ windAngle: 90, paintedLightAngle: 135 });
    const oppBake = baker.bake({ windAngle: 90, paintedLightAngle: 315 });
    const windChangedBake = baker.bake({ windAngle: 45, paintedLightAngle: 135 });

    // Auto estimate should land close to 135 deg GT
    expect(autoBake.layers[0].estimatedLightAngle).not.toBeNull();
    const estErr = Math.abs((((autoBake.layers[0].estimatedLightAngle! - gtAngle + 540) % 360) - 180));
    expect(estErr).toBeLessThanOrEqual(15);

    // Baker cache must rebuild G-Buffer normals when paintedLightAngle changes (135 vs 315)
    expect(gtBake.layers[0].effectiveLightAngle).toBe(135);
    expect(oppBake.layers[0].effectiveLightAngle).toBe(315);
    expect(windChangedBake.layers[0].effectiveLightAngle).toBe(135);

    // Upper-left quadrant (lit at 135 deg) must have higher normalY under correct GT (135) than opposite (315)
    const sampleIdx = 14 * w + 16;
    expect(gtBake.layers[0].normalY[sampleIdx]).toBeGreaterThan(oppBake.layers[0].normalY[sampleIdx]);
    // Opposite paintedLightAngle must also shift snow placement / shading measurably
    expect(Array.from(gtBake.bakes[0].toneMap)).not.toEqual(Array.from(oppBake.bakes[0].toneMap));
  });

  it("enforces distance-invariant O(N) SideView occlusion across Prop/Ground/Path targets, Prop/Path occluders, and particles, without unbounded stripes in TopDown", () => {
    const w = 72;
    const h = 96;
    const paint = (x0: number, y0: number, x1: number, y1: number) => {
      const data = new Uint8ClampedArray(w * h * 4);
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const l = y - y0 < 4 ? 170 : x % 8 <= 1 ? 60 : 110;
          const at = (y * w + x) * 4;
          data[at] = l; data[at + 1] = l; data[at + 2] = l; data[at + 3] = 255;
        }
      }
      return { width: w, height: h, data };
    };
    const obj = paint(8, 55, 64, 72);
    for (const target of [LayerRole.Prop, LayerRole.Ground, LayerRole.Path]) {
      for (const roofRole of [LayerRole.Prop, LayerRole.Path]) {
        for (const gap of [2, 14, 18, 30, 45]) {
          const roof = paint(14, 49 - gap, 48, 55 - gap);
          const sc = bakeScenePhase(
            [
              { id: "slab", role: target, zIndex: 1, pixels: obj },
              { id: "upper", role: roofRole, zIndex: 2, pixels: roof },
            ],
            { windAngle: 90, seed: 31 },
          );
          expect(sc.coupling.projection).toBe(SceneProjection.SideView);
          let under = 0;
          let outside = 0;
          for (let y = 55; y < 59; y++) {
            for (let x = 20; x < 43; x++) if (sc.bakes[0].stageMap[y * w + x] > 0) under++;
            for (let x = 51; x < 61; x++) if (sc.bakes[0].stageMap[y * w + x] > 0) outside++;
          }
          expect(under).toBe(0);
          expect(outside).toBeGreaterThanOrEqual(20);
        }
      }
    }

    // Verify falling particles in SideView are intercepted by higher-Z solid roof (no particles under roof at zLayer=1.5)
    const roofWide = paint(10, 14, 62, 22);
    const sideScene = bakeScenePhase(
      [
        { id: "slab", role: LayerRole.Prop, zIndex: 1, pixels: obj },
        { id: "upper", role: LayerRole.Path, zIndex: 2, pixels: roofWide },
      ],
      { windAngle: 90, seed: 31 },
    );
    const pool = createParticlePool(w, h, 3, 200);
    const pts = evaluateCollidingParticles(pool, sideScene, 2.5);
    const leakedUnderRoof = pts.filter(
      (pt) => pt.zLayer < 2 && pt.x >= 14 && pt.x <= 58 && pt.y >= 26 && pt.y <= 54,
    );
    expect(leakedUnderRoof.length).toBe(0);

    // Verify TopDown map does NOT cast unbounded full-height vertical stripes onto distant southern ground
    const fullGround = paint(0, 0, w, h);
    const northTree = paint(20, 6, 44, 24);
    const topDown = bakeScenePhase(
      [
        { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: fullGround },
        { id: "tree", role: LayerRole.Canopy, zIndex: 1, pixels: northTree },
      ],
      { windAngle: 90 },
    );
    expect(topDown.coupling.projection).toBe(SceneProjection.TopDown);
    let farSouthSnow = 0;
    for (let y = 60; y < 90; y++) {
      for (let x = 24; x < 40; x++) {
        if (topDown.bakes[0].stageMap[y * w + x] > 0) farSouthSnow++;
      }
    }
    expect(farSouthSnow).toBeGreaterThan(400);
  });

  it("separates exact flat border backdrops even for close colors and preserves Porter-Duff alpha at Stage 0", () => {
    const w = 48;
    const h = 48;
    const data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const inside = x >= 10 && x < 38 && y >= 14 && y < 34;
        const c = inside ? [217, 217, 217] : [236, 230, 206];
        data.set([c[0], c[1], c[2], 255], (y * w + x) * 4);
      }
    }
    const flatBake = bakeScenePhase({ width: w, height: h, data }, { windAngle: 90, seed: 31 });
    expect(flatBake.layers.map((l) => l.role)).toEqual([LayerRole.Backdrop, LayerRole.Prop]);
    let top = 0, bot = 0, bgAny = 0;
    for (const bk of flatBake.bakes) {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          if (!bk.stageMap[y * w + x]) continue;
          if (x >= 10 && x < 38 && y >= 14 && y < 34) {
            if (y < 19) top++;
            if (y >= 30) bot++;
          } else bgAny++;
        }
      }
    }
    expect(top).toBeGreaterThan(40);
    expect(bot).toBe(0);
    expect(bgAny).toBe(0);

    // Semi-transparent edge (alpha=96) composited over opaque Backdrop must match Porter-Duff source-over at Stage 0
    const baseData = new Uint8ClampedArray(w * h * 4);
    const subjData = new Uint8ClampedArray(w * h * 4);
    const expected = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const at = (y * w + x) * 4;
        baseData.set([229, 225, 213, 255], at);
        if (x >= 10 && x < 38 && y >= 10 && y < 38) {
          const isEdge = x === 10 || x === 37 || y === 10 || y === 37;
          const sa = isEdge ? 96 : 255;
          subjData.set([214, 215, 216, sa], at);
          const a = sa / 255;
          expected.set(
            [
              Math.round(214 * a + 229 * (1 - a)),
              Math.round(215 * a + 225 * (1 - a)),
              Math.round(216 * a + 213 * (1 - a)),
              255,
            ],
            at,
          );
        } else {
          expected.set([229, 225, 213, 255], at);
        }
      }
    }
    const alphaBake = bakeScenePhase([
      { id: "base", role: LayerRole.Backdrop, zIndex: 0, pixels: { width: w, height: h, data: baseData } },
      { id: "subj", role: LayerRole.Prop, zIndex: 1, pixels: { width: w, height: h, data: subjData } },
    ]);
    const f0 = evaluateSceneFrame(alphaBake, { stage: 0, frontProgress: 0, particles: false });
    expect(Array.from(f0.data)).toEqual(Array.from(expected));
    const f4 = evaluateSceneFrame(alphaBake, { stage: 4, frontProgress: 1, particles: false });
    // Mid/full frames must never punch transparent holes in the opaque backdrop
    for (let i = 0; i < w * h; i++) expect(f4.data[i * 4 + 3]).toBe(255);
  });

  it("transitions diverse Canopy structures cleanly in FoliarSenescence without height/width stem heuristics and resolves fixed @xprite/lighter", () => {
    const w = 64;
    const h = 64;
    // 1. Hanging weeping willow whose narrow drooping foliage tendrils reach the very bottom (y=46..58)
    const willow = new Uint8ClampedArray(w * h * 4);
    for (let y = 10; y <= 58; y++) {
      const halfW = y < 30 ? 18 : Math.max(3, 18 - Math.floor((y - 30) * 0.55));
      for (let x = 32 - halfW; x <= 32 + halfW; x++) {
        const at = (y * w + x) * 4;
        // Distinct lower blossom tint (golden-green tips) to ensure chroma shift below 55% is NOT excluded as a trunk!
        const isTip = y >= 44;
        willow.set([isTip ? 175 : 74, isTip ? 156 : 158, isTip ? 64 : 82, 255], at);
      }
    }
    const willowBake = bakeScenePhase(
      [{ id: "willow", role: LayerRole.Canopy, pixels: { width: w, height: h, data: willow } }],
      { preset: PhasePresetId.SpringSakura },
    );
    let lowerTendrilActive = 0;
    let lowerTendrilTotal = 0;
    for (let y = 46; y <= 56; y++) {
      for (let x = 24; x <= 40; x++) {
        const i = y * w + x;
        if (!willowBake.layers[0].foreground[i]) continue;
        lowerTendrilTotal++;
        if (willowBake.bakes[0].stageMap[i] > 0) lowerTendrilActive++;
      }
    }
    expect(lowerTendrilActive).toBe(lowerTendrilTotal);

    // 2. Low wide flowering bush (wider at bottom than top, with distinct crimson blossoms at the bottom)
    const shrub = new Uint8ClampedArray(w * h * 4);
    for (let y = 30; y <= 56; y++) {
      const halfW = 8 + Math.floor((y - 30) * 0.7);
      for (let x = 32 - halfW; x <= 32 + halfW; x++) {
        const at = (y * w + x) * 4;
        const isFlower = y >= 48 && ((x + y) % 3 === 0);
        shrub.set([isFlower ? 196 : 68, isFlower ? 72 : 148, isFlower ? 88 : 66, 255], at);
      }
    }
    const shrubBake = bakeScenePhase(
      [{ id: "shrub", role: LayerRole.Canopy, pixels: { width: w, height: h, data: shrub } }],
      { preset: PhasePresetId.AutumnGolden },
    );
    let shrubActive = 0;
    let shrubInterior = 0;
    for (let i = 0; i < w * h; i++) {
      if (shrubBake.layers[0].foreground[i] && !shrubBake.layers[0].thinOutline[i]) {
        shrubInterior++;
        if (shrubBake.bakes[0].stageMap[i] > 0) shrubActive++;
      }
    }
    expect(shrubInterior).toBeGreaterThan(700);
    expect(shrubActive).toBe(shrubInterior);

    // 3. Verify `@xprite/lighter` resolved by `@xprite/phase` wraps circular paintedLightAngle cleanly
    expect(normalizeNormalMapOptions({ paintedLightAngle: -90 }).paintedLightAngle).toBe(270);
    expect(normalizeNormalMapOptions({ paintedLightAngle: 450 }).paintedLightAngle).toBe(90);
  });

  it("strictly respects explicit phaseMask exclusions across all roles, presets, morphology, and exports", () => {
    const w = 80;
    const h = 80;
    const data = new Uint8ClampedArray(w * h * 4);
    const mask = new Uint8Array(w * h);
    for (let y = 10; y < 70; y++) {
      for (let x = 10; x < 70; x++) {
        const i = y * w + x;
        data.set([140, 162, 139, 255], 4 * i);
        mask[i] = x < 40 ? 1 : 0;
      }
    }
    for (const role of [LayerRole.Ground, LayerRole.Path, LayerRole.Water, LayerRole.Canopy]) {
      for (const preset of Object.values(PhasePresetId)) {
        const baked = bakeScenePhase(
          [{ id: "masked", role, phaseMask: mask, pixels: { width: w, height: h, data } }],
          { preset },
        );
        const bk = baked.bakes[0];
        let excludedHits = 0;
        let excludedRanks = 0;
        for (let i = 0; i < w * h; i++) {
          if (!mask[i] && data[4 * i + 3] > 0) {
            if (bk.stageMap[i] > 0) excludedHits++;
            if (bk.continuousRank[i] > 0) excludedRanks++;
          }
        }
        expect(excludedHits).toBe(0);
        expect(excludedRanks).toBe(0);
      }
    }
  });

  it("keeps animated particle occlusion and compositing invariant to arbitrary sparse/negative/fractional/large zIndex values", () => {
    const w = 120;
    const h = 90;
    const rect = (x0: number, y0: number, x1: number, y1: number) => {
      const data = new Uint8ClampedArray(w * h * 4);
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          data.set([90 + 10 * (y % 3), 100 + (x % 15), 120, 255], 4 * (y * w + x));
        }
      }
      return { width: w, height: h, data };
    };
    const base = { id: "base", role: LayerRole.Ground, pixels: rect(0, 72, 120, 90) };
    const upper = { id: "roof", role: LayerRole.Path, pixels: rect(12, 10, 86, 18) };
    const zPairs: [number, number][] = [
      [0, 1],
      [100, 101],
      [0, 0.75],
      [0, 40000],
      [-50.5, -10.25],
    ];
    const bakes = zPairs.map(([z0, z1]) =>
      bakeScenePhase(
        [
          { ...base, zIndex: z0 },
          { ...upper, zIndex: z1 },
        ],
        { windAngle: 90, projection: SceneProjection.SideView },
      ),
    );

    // Every equivalent z-ordering must produce identical frames with and without particles
    for (const t of [1, 2, 3, 5]) {
      const refNoP = evaluateSceneFrame(bakes[0], { stage: 2, frontProgress: 0.5, time: t, particles: false }).data;
      const refWithP = evaluateSceneFrame(bakes[0], { stage: 2, frontProgress: 0.5, time: t, particles: true }).data;
      for (let k = 1; k < bakes.length; k++) {
        const curNoP = evaluateSceneFrame(bakes[k], { stage: 2, frontProgress: 0.5, time: t, particles: false }).data;
        const curWithP = evaluateSceneFrame(bakes[k], { stage: 2, frontProgress: 0.5, time: t, particles: true }).data;
        expect(Array.from(curNoP)).toEqual(Array.from(refNoP));
        expect(Array.from(curWithP)).toEqual(Array.from(refWithP));
      }
    }

    // Manually positioned particle strictly between base and upper roof must be occluded for ALL zIndex scales
    for (let k = 0; k < zPairs.length; k++) {
      const midZ = (zPairs[k][0] + zPairs[k][1]) * 0.5;
      const seed = [
        {
          id: 0,
          x0: 25,
          speed: 20,
          phase: 0,
          sway: 0,
          frequency: 0,
          startTime: 0,
          stopTime: Infinity,
          zLayer: midZ,
          size: 2 as const,
          defaultLandY: 80,
        },
      ];
      expect(evaluateCollidingParticles(seed, bakes[k], 2).length).toBe(0);
    }
  });

  it("unifies gravity cap and wind-driven side clinging with strict calm angle-invariance and symmetric shadowed flanks", () => {
    // 1. Tightly-framed 66x66 shaded sphere touching y=0 must form a full convex gravity cap in calm
    //    and tilt left/right symmetrically under left/right wind, with bit-for-bit calm angle invariance!
    const sw = 66,
      sh = 66;
    const spData = new Uint8ClampedArray(sw * sh * 4);
    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const dx = (x - 32.5) / 32.5;
        const dy = (32.5 - y) / 32.5;
        const r2 = dx * dx + dy * dy;
        if (r2 > 1) continue;
        const nz = Math.sqrt(1 - r2);
        const ndl = Math.max(0, dx * -0.45 + dy * 0.55 + nz * 0.70);
        const q = Math.round((0.30 + 0.65 * ndl) * 8) / 8;
        spData.set([Math.round(70 + 100 * q), Math.round(62 + 88 * q), Math.round(92 + 92 * q), 255], (y * sw + x) * 4);
      }
    }
    const spBaker = createScenePhaseBaker([{ id: "sphere", role: LayerRole.Prop, pixels: { width: sw, height: sh, data: spData } }]);
    const calm90 = spBaker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 90, windStrength: 0 });
    const calm45 = spBaker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 45, windStrength: 0 });
    const calm135 = spBaker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 135, windStrength: 0 });
    // Strict calm angle invariance (windStrength === 0 must be bit-for-bit identical across all windAngle values!)
    expect(Array.from(calm45.bakes[0].stageMap)).toEqual(Array.from(calm90.bakes[0].stageMap));
    expect(Array.from(calm135.bakes[0].stageMap)).toEqual(Array.from(calm90.bakes[0].stageMap));
    expect(Array.from(calm135.bakes[0].continuousRank)).toEqual(Array.from(calm90.bakes[0].continuousRank));

    let calmUpperCenter = 0;
    let calmTotal = 0;
    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        if (calm90.bakes[0].stageMap[y * sw + x] > 0) {
          calmTotal++;
          if (x >= 20 && x < 46 && y >= 4 && y < 20) calmUpperCenter++;
        }
      }
    }
    expect(calmTotal).toBeGreaterThan(400);
    expect(calmUpperCenter).toBeGreaterThan(140);

    // Strong left vs strong right wind on the 66px shaded sphere must shift snow onto left vs right curved flanks!
    const spLeft = spBaker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 155, windStrength: 0.9 });
    const spRight = spBaker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 25, windStrength: 0.9 });
    let spLeftFlankOnLeft = 0;
    let spRightFlankOnRight = 0;
    for (let y = 22; y < 46; y++) {
      for (let x = 2; x < 22; x++) if (spLeft.bakes[0].stageMap[y * sw + x] > 0) spLeftFlankOnLeft++;
      for (let x = 44; x < 64; x++) if (spRight.bakes[0].stageMap[y * sw + x] > 0) spRightFlankOnRight++;
    }
    expect(spLeftFlankOnLeft).toBeGreaterThan(80);
    expect(spRightFlankOnRight).toBeGreaterThan(60);

    // 2. 3-face isometric prism lit from top-left (bright top, mid left face, dark shadowed right face):
    //    Calm must keep both vertical faces dry; strong left wind hits left interior (>50) with right=0;
    //    strong right wind hits shadowed right interior (>50) with left=0!
    const pw = 64,
      ph = 64;
    const prData = new Uint8ClampedArray(pw * ph * 4);
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        const dx = Math.abs(x - 32);
        if (dx > 18) continue;
        const topE = 8 + (dx / 18) * 10;
        const midE = 28 - (dx / 18) * 10;
        const botE = midE + 34;
        if (y < Math.round(topE) || y > Math.round(botE)) continue;
        const at = (y * pw + x) * 4;
        if (y <= Math.round(midE)) prData.set([150, 128, 158, 255], at);
        else if (x < 32) prData.set([108, 92, 124, 255], at);
        else prData.set([76, 66, 90, 255], at);
      }
    }
    const prBaker = createScenePhaseBaker([{ id: "prism", role: LayerRole.Prop, pixels: { width: pw, height: ph, data: prData } }]);
    const prCalm = prBaker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 90, windStrength: 0 });
    const prLeft = prBaker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 155, windStrength: 0.9 });
    const prRight = prBaker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 25, windStrength: 0.9 });

    const countBox = (st: Uint8Array, x0: number, x1: number, y0: number, y1: number) => {
      let c = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (st[y * pw + x] > 0) c++;
      return c;
    };
    expect(countBox(prCalm.bakes[0].stageMap, 17, 30, 30, 50)).toBe(0);
    expect(countBox(prCalm.bakes[0].stageMap, 34, 47, 30, 50)).toBe(0);
    expect(countBox(prLeft.bakes[0].stageMap, 17, 30, 30, 50)).toBeGreaterThan(50);
    expect(countBox(prLeft.bakes[0].stageMap, 34, 47, 30, 50)).toBe(0);
    expect(countBox(prRight.bakes[0].stageMap, 34, 47, 30, 50)).toBeGreaterThan(50);
    expect(countBox(prRight.bakes[0].stageMap, 17, 30, 30, 50)).toBe(0);
  });

  it("models diffuse snowfall with prevailing wind bias (both roof slopes snowy) and responsive primitive parameters", () => {
    // Symmetric gable roof house (red roof over beige wall): under default diffuse breeze from top-left (135 deg),
    // BOTH left (windward) and right (leeward) roof slopes must catch substantial snow while windward >= leeward,
    // and the vertical wall below the eave must stay clean (no one-sided wall paint blob!).
    const w = 64,
      h = 64;
    const house = new Uint8ClampedArray(w * h * 4);
    const put = (x: number, y: number, r: number, g: number, b: number) => {
      const at = (y * w + x) * 4;
      house[at] = r;
      house[at + 1] = g;
      house[at + 2] = b;
      house[at + 3] = 255;
    };
    for (let y = 6; y <= 56; y++) {
      const halfW = y < 29 ? 2 + (y - 6) : 25;
      for (let x = 32 - halfW; x <= 32 + halfW; x++) {
        const isOut = x === 32 - halfW || x === 32 + halfW || y === 6 || y === 56 || y === 29;
        if (isOut) put(x, y, 24, 22, 30);
        else if (y < 29) put(x, y, 178, 76, 64); // Sloped wedge roof
        else put(x, y, 198, 192, 174); // Vertical lower wall
      }
    }
    const baker = createScenePhaseBaker([{ id: "gable", role: LayerRole.Prop, pixels: { width: w, height: h, data: house } }]);
    const defBake = baker.bake({ preset: PhasePresetId.WinterSnow, windAngle: 135 });
    const thinBake = baker.bake({
      preset: PhasePresetId.WinterSnow,
      windAngle: 135,
      surface: { roofSlopeDepth: 0.10, tierSensitivity: 0 },
    });
    let leftRoof = 0,
      rightRoof = 0,
      defRoof = 0,
      leftRankSum = 0,
      rightRankSum = 0,
      wallSnow = 0,
      thinRoof = 0;
    for (let y = 7; y <= 28; y++) {
      for (let x = 8; x <= 56; x++) {
        const idx = y * w + x;
        if (defBake.bakes[0].stageMap[idx] > 0) {
          defRoof++;
          if (x < 32) {
            leftRoof++;
            leftRankSum += defBake.bakes[0].continuousRank[idx];
          } else if (x > 32) {
            rightRoof++;
            rightRankSum += defBake.bakes[0].continuousRank[idx];
          }
        }
        if (thinBake.bakes[0].stageMap[idx] > 0) thinRoof++;
      }
    }
    for (let y = 32; y <= 52; y++) {
      for (let x = 9; x <= 55; x++) {
        if (defBake.bakes[0].stageMap[y * w + x] > 0) wallSnow++;
      }
    }
    // Diffuse snowfall: BOTH slopes must be generously snowy (leeward never stripped bare!),
    // windward arrives earlier (lower mean rank) or thicker than leeward, vertical wall stays clean,
    // and roofSlopeDepth directly controls drape depth!
    expect(leftRoof).toBeGreaterThan(140);
    expect(rightRoof).toBeGreaterThan(140);
    expect(leftRankSum / leftRoof).toBeLessThanOrEqual(rightRankSum / rightRoof + 2);
    expect(wallSnow).toBe(0);
    expect(defRoof).toBeGreaterThan(thinRoof + 40);
  });

  it("enforces order-invariant Z coupling, calm Rain/Sand invariance, receiver-scoped modes, custom light color, and packed extrusion metadata", () => {
    const w = 64;
    const h = 64;
    const solid = (x0: number, y0: number, x1: number, y1: number, r: number, g: number, b: number): PixelBuffer => {
      const data = new Uint8ClampedArray(w * h * 4);
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          data.set([r, g, b, 255], (y * w + x) * 4);
        }
      }
      return { width: w, height: h, data };
    };

    // 1. Order-invariant Z coupling for overlapping Path & Ground/Water layers + zero contactAo for grounded:false
    const waterL: SceneLayerInput = { id: "water", role: LayerRole.Water, zIndex: 0, pixels: solid(0, 0, w, h, 40, 120, 180) };
    const groundLow: SceneLayerInput = { id: "gLow", role: LayerRole.Ground, zIndex: -1, pixels: solid(0, 0, 32, h, 80, 140, 70) };
    const groundHigh: SceneLayerInput = { id: "gHigh", role: LayerRole.Ground, zIndex: 1, pixels: solid(32, 0, w, h, 80, 140, 70) };
    const pathA: SceneLayerInput = { id: "pA", role: LayerRole.Path, zIndex: 2, pixels: solid(8, 20, 44, 34, 150, 120, 90) };
    const pathB: SceneLayerInput = { id: "pB", role: LayerRole.Path, zIndex: 3, pixels: solid(24, 24, 56, 38, 150, 120, 90) };
    const floatProp: SceneLayerInput = { id: "float", role: LayerRole.Prop, zIndex: 4, grounded: false, pixels: solid(16, 8, 36, 20, 160, 150, 140) };

    const ord1 = bakeScenePhase([waterL, groundLow, groundHigh, pathA, pathB, floatProp]);
    const ord2 = bakeScenePhase([floatProp, pathB, groundHigh, waterL, pathA, groundLow]);
    expect(Array.from(ord1.coupling.waterMask)).toEqual(Array.from(ord2.coupling.waterMask));
    expect(Array.from(ord1.coupling.pathMask)).toEqual(Array.from(ord2.coupling.pathMask));
    // Floating prop (`grounded: false`) must emit zero contact AO
    const onlyFloat = bakeScenePhase([groundHigh, floatProp]);
    expect(onlyFloat.coupling.contactAo.every((v) => v === 0)).toBe(true);

    // 2. NeonRain at stage=0, frontProgress=0 preserves water pixels verbatim; calm NeonRain & DesertSandstorm are windAngle-invariant
    const rain0 = bakeScenePhase([waterL], { preset: PhasePresetId.NeonRain, windAngle: 30, windStrength: 0 });
    const rain150 = bakeScenePhase([waterL], { preset: PhasePresetId.NeonRain, windAngle: 150, windStrength: 0 });
    const fRainZero = evaluateSceneFrame(rain0, { stage: 0, frontProgress: 0, particles: false });
    expect(Array.from(fRainZero.data)).toEqual(Array.from(waterL.pixels.data));
    const fRainCalmA = evaluateSceneFrame(rain0, { stage: 3, frontProgress: 0.8, time: 1.5, particles: true });
    const fRainCalmB = evaluateSceneFrame(rain150, { stage: 3, frontProgress: 0.8, time: 1.5, particles: true });
    expect(Array.from(fRainCalmA.data)).toEqual(Array.from(fRainCalmB.data));

    const sand30 = bakeScenePhase([groundHigh], { preset: PhasePresetId.DesertSandstorm, windAngle: 30, windStrength: 0 });
    const sand150 = bakeScenePhase([groundHigh], { preset: PhasePresetId.DesertSandstorm, windAngle: 150, windStrength: 0 });
    const fSandCalmA = evaluateSceneFrame(sand30, { stage: 3, frontProgress: 0.8, time: 1.5, particles: true });
    const fSandCalmB = evaluateSceneFrame(sand150, { stage: 3, frontProgress: 0.8, time: 1.5, particles: true });
    expect(Array.from(fSandCalmA.data)).toEqual(Array.from(fSandCalmB.data));

    // 3. Mixed preset (`PyrolysisWavefront` ground + `TopBlanket` prop) must NOT apply pyrolysis to the Prop layer
    const mixedPreset: PhasePresetConfig = {
      ...PHASE_PRESETS[PhasePresetId.WinterSnow],
      id: "mixed-test",
      operators: {
        ...PHASE_PRESETS[PhasePresetId.WinterSnow].operators,
        groundMode: GroundPhaseMode.PyrolysisWavefront,
        propMode: PropPhaseMode.TopBlanket,
      },
    };
    const pureSnow = bakeScenePhase([floatProp], { preset: PhasePresetId.WinterSnow, windAngle: 90, windStrength: 0 });
    const mixedSnow = bakeScenePhase([floatProp], { preset: mixedPreset, windAngle: 90, windStrength: 0 });
    const fPure = evaluateSceneFrame(pureSnow, { stage: 4, frontProgress: 1, particles: false });
    const fMixed = evaluateSceneFrame(mixedSnow, { stage: 4, frontProgress: 1, particles: false });
    expect(Array.from(fMixed.data)).toEqual(Array.from(fPure.data));

    // 4. Packed `phaseMapTexture` encodes nonzero stage & tone for exterior extruded pixels AND real Path outline/EDT
    const outlinedPath = solid(10, 20, 54, 40, 145, 115, 85);
    for (let x = 10; x < 54; x++) {
      outlinedPath.data.set([18, 12, 10, 255], (20 * w + x) * 4);
      outlinedPath.data.set([18, 12, 10, 255], (39 * w + x) * 4);
    }
    const bridgeBake = bakeScenePhase([{ id: "bridge", role: LayerRole.Path, zIndex: 1, pixels: outlinedPath }], {
      preset: PhasePresetId.WinterSnow,
    });
    expect(bridgeBake.layers[0].silhouetteDistance[30 * w + 30]).toBeGreaterThan(5);
    expect(bridgeBake.layers[0].dominantOutlineColor[0]).toBeLessThan(30);
    let packedExtrusions = 0;
    const pm = bridgeBake.bakes[0].phaseMapTexture.data;
    for (let i = 0; i < w * h; i++) {
      if (bridgeBake.bakes[0].extrudeKind[i] !== ExtrudeKind.None) {
        expect(pm[i * 4 + 2] & PhaseMapFlag.StageMask).toBeGreaterThan(0);
        packedExtrusions++;
      }
    }
    expect(packedExtrusions).toBeGreaterThan(0);

    // 5. Custom `ThermalLightSource.color` produces distinct Oklab illumination tint
    const litDefault = evaluateSceneFrame(pureSnow, {
      stage: 0,
      frontProgress: 0,
      particles: false,
      thermalSources: [{ x: 26, y: 14, lightRadius: 24, intensity: 1.2 }],
    });
    const litCyan = evaluateSceneFrame(pureSnow, {
      stage: 0,
      frontProgress: 0,
      particles: false,
      thermalSources: [{ x: 26, y: 14, lightRadius: 24, intensity: 1.2, color: [40, 220, 255, 255] }],
    });
    expect(Array.from(litCyan.data)).not.toEqual(Array.from(litDefault.data));

    // 6. Dual normals (`geomNormalX/Y/Z`), exact Euclidean `silhouetteDistance`, and continuous `extrudeRank` packing
    // A circular silhouette must produce exact fractional Euclidean distances (impossible under L1 Manhattan BFS!)
    const circData = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if ((x - 32) ** 2 + (y - 32) ** 2 <= 14 * 14) {
          circData.set([130, 145, 160, 255], (y * w + x) * 4);
        }
      }
    }
    const circBake = bakeScenePhase([{ id: "circ", role: LayerRole.Prop, pixels: { width: w, height: h, data: circData } }]);
    const gBuf = circBake.layers[0];
    let fractionalEdtCount = 0;
    for (let i = 0; i < w * h; i++) {
      if (gBuf.foreground[i] && Math.abs(gBuf.silhouetteDistance[i] - Math.round(gBuf.silhouetteDistance[i])) > 0.05) {
        fractionalEdtCount++;
      }
    }
    expect(fractionalEdtCount).toBeGreaterThan(50);
    const centerIdx = 26 * w + 32;
    const gLen = Math.hypot(gBuf.geomNormalX[centerIdx], gBuf.geomNormalY[centerIdx], gBuf.geomNormalZ[centerIdx]);
    expect(Math.abs(gLen - 1)).toBeLessThan(1e-4);
    // Exterior extruded pixels pack nonzero `extrudeRank` in `phaseMapTexture` R channel
    let packedExtRank = 0;
    for (let i = 0; i < w * h; i++) {
      if (bridgeBake.bakes[0].extrudeKind[i] !== ExtrudeKind.None) {
        expect(bridgeBake.bakes[0].extrudeRank[i]).toBeGreaterThan(0);
        expect(pm[i * 4]).toBe(bridgeBake.bakes[0].extrudeRank[i]);
        packedExtRank++;
      }
    }
    expect(packedExtRank).toBeGreaterThan(0);

    // 7. Continuous `shelter` windStrength scaling (no jump at 0 -> 0.01) & calm invariance on Modes B/C/D
    const groundFull = solid(0, 0, w, h, 88, 145, 76);
    const treeProp = solid(24, 16, 40, 40, 48, 118, 66);
    const sh0 = bakeScenePhase(
      [
        { id: "g", role: LayerRole.Ground, zIndex: 0, pixels: groundFull },
        { id: "t", role: LayerRole.Canopy, zIndex: 1, pixels: treeProp },
      ],
      { windAngle: 135, windStrength: 0 },
    ).coupling.shelter;
    const shTiny = bakeScenePhase(
      [
        { id: "g", role: LayerRole.Ground, zIndex: 0, pixels: groundFull },
        { id: "t", role: LayerRole.Canopy, zIndex: 1, pixels: treeProp },
      ],
      { windAngle: 135, windStrength: 0.01 },
    ).coupling.shelter;
    let maxTinyDiff = 0;
    for (let i = 0; i < w * h; i++) {
      const d = Math.abs(shTiny[i] - sh0[i]);
      if (d > maxTinyDiff) maxTinyDiff = d;
    }
    expect(maxTinyDiff).toBeLessThan(0.12);

    for (const calmPreset of [PhasePresetId.CavityMoss, PhasePresetId.NeonRain, PhasePresetId.AutumnGolden]) {
      const cA = bakeScenePhase(
        [{ id: "prop", role: LayerRole.Prop, pixels: { width: w, height: h, data: circData } }],
        {
          preset: calmPreset,
          windAngle: 35,
          windStrength: 0,
        },
      );
      const cB = bakeScenePhase(
        [{ id: "prop", role: LayerRole.Prop, pixels: { width: w, height: h, data: circData } }],
        {
          preset: calmPreset,
          windAngle: 145,
          windStrength: 0,
        },
      );
      expect(Array.from(cA.bakes[0].stageMap)).toEqual(Array.from(cB.bakes[0].stageMap));
    }

    // 8. Multi-biome ground cliff detection:
    //    (a) cliff dropping onto a secondary biome (sand) is detected,
    //    (b) flat dark soil bordering bright sand is NOT falsely flagged as a cliff,
    //    (c) elevated stone plateau above a same-hue textured stone cliff stays intact.
    const mgW = 128;
    const mgH = 128;
    const fillRect = (buf: Uint8ClampedArray, x0: number, y0: number, x1: number, y1: number, r: number, g: number, b: number) => {
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const at = (y * mgW + x) * 4;
          buf[at] = r;
          buf[at + 1] = g;
          buf[at + 2] = b;
          buf[at + 3] = 255;
        }
      }
    };
    // Case (a)+(c): grass bottom-left (primary), sand bottom-right (secondary), stone plateau top, textured stone cliff across full width
    const multiCliffData = new Uint8ClampedArray(mgW * mgH * 4);
    fillRect(multiCliffData, 0, 0, mgW, 56, 152, 168, 178); // upper stone plateau (matches stone hue)
    for (let y = 56; y < 74; y++) {
      for (let x = 0; x < mgW; x++) {
        const at = (y * mgW + x) * 4;
        const seam = y % 6 === 0 || x % 12 === 0;
        const lit = y % 6 === 1;
        multiCliffData[at] = seam ? 64 : lit ? 148 : 102;
        multiCliffData[at + 1] = seam ? 72 : lit ? 162 : 114;
        multiCliffData[at + 2] = seam ? 80 : lit ? 172 : 124;
        multiCliffData[at + 3] = 255;
      }
    }
    fillRect(multiCliffData, 0, 74, 72, mgH, 108, 168, 74); // primary grass biome
    fillRect(multiCliffData, 72, 74, mgW, mgH, 214, 188, 130); // secondary sand biome
    const multiCliffBake = bakeScenePhase(
      [{ id: "g", role: LayerRole.Ground, pixels: { width: mgW, height: mgH, data: multiCliffData } }],
      { preset: PhasePresetId.WinterSnow },
    );
    const multiCliffFrame = evaluateSceneFrame(multiCliffBake, { stage: 3.0, frontProgress: 0.72, particles: false });
    // Cliff face above grass AND above secondary sand should stay rockier (delayed arrival) than flat grass/sand below
    let cliffRankGrass = 0;
    let cliffRankSand = 0;
    let flatRankGrass = 0;
    let flatRankSand = 0;
    for (let y = 62; y < 72; y++) {
      for (let x = 10; x < 60; x++) cliffRankGrass += multiCliffBake.bakes[0].continuousRank[y * mgW + x];
      for (let x = 80; x < 120; x++) cliffRankSand += multiCliffBake.bakes[0].continuousRank[y * mgW + x];
    }
    for (let y = 90; y < 100; y++) {
      for (let x = 10; x < 60; x++) flatRankGrass += multiCliffBake.bakes[0].continuousRank[y * mgW + x];
      for (let x = 80; x < 120; x++) flatRankSand += multiCliffBake.bakes[0].continuousRank[y * mgW + x];
    }
    expect(cliffRankGrass / 500).toBeGreaterThan(flatRankGrass / 500 + 25);
    expect(cliffRankSand / 400).toBeGreaterThan(flatRankSand / 400 + 25);
    expect(multiCliffFrame.data.length).toBe(mgW * mgH * 4);

    // Case (b): flat dark soil (top half) directly above flat bright sand (bottom half) -> ZERO false cliff pixels!
    const flatBiomesData = new Uint8ClampedArray(mgW * mgH * 4);
    fillRect(flatBiomesData, 0, 0, mgW, 60, 112, 92, 76); // flat dark soil
    fillRect(flatBiomesData, 0, 60, mgW, mgH, 214, 188, 130); // flat bright sand
    const flatBiomesBake = bakeScenePhase(
      [{ id: "g", role: LayerRole.Ground, pixels: { width: mgW, height: mgH, data: flatBiomesData } }],
      { preset: PhasePresetId.WinterSnow },
    );
    const flatBiomesIntrinsic = analyzeGroundSurfaceIntrinsic(
      flatBiomesBake.layers[0],
      flatBiomesBake.coupling,
    );
    let falseCliffPx = 0;
    for (let i = 0; i < mgW * mgH; i++) {
      if (flatBiomesIntrinsic.isVerticalCliffFace[i]) falseCliffPx++;
    }
    expect(falseCliffPx).toBe(0);
  });

  it("builds @xprite/lighter Cluster RAG for enclosed window rejection, framed lintels, hollow arches, and flat card guard", () => {
    const w = 72;
    const h = 72;
    const fill = (
      buf: Uint8ClampedArray,
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      r: number,
      g: number,
      b: number,
    ) => {
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          if (x < 0 || x >= w || y < 0 || y >= h) continue;
          const at = (y * w + x) * 4;
          buf[at] = r;
          buf[at + 1] = g;
          buf[at + 2] = b;
          buf[at + 3] = 255;
        }
      }
    };

    // 1. Outlined house wall with an enclosed bright window (x=30..41, y=38..46) — must NOT get false snow via RAG `clusterEnclosedInset`
    const houseData = new Uint8ClampedArray(w * h * 4);
    fill(houseData, 14, 10, 57, 62, 24, 26, 36); // dark outline border
    fill(houseData, 15, 11, 56, 24, 185, 118, 76); // upper roof deck
    fill(houseData, 15, 25, 56, 25, 24, 26, 36); // horizontal eave outline seam
    fill(houseData, 15, 26, 56, 61, 68, 76, 94); // dark vertical wall
    fill(houseData, 30, 38, 41, 46, 224, 214, 168); // bright enclosed window inside wall
    const houseGbuf = reconstructLayerGBuffer25D({
      id: "house",
      role: LayerRole.Prop,
      pixels: { width: w, height: h, data: houseData },
    });
    const houseTopo = analyzePropTopology(houseGbuf);
    expect(houseTopo.clusterRag.clusterCount).toBeGreaterThan(2);
    const winCluster = houseGbuf.labels[42 * w + 35];
    expect(winCluster).toBeGreaterThanOrEqual(0);
    expect(houseTopo.clusterRag.clusterEnclosedInset[winCluster]).toBe(1);
    const roofCluster = houseGbuf.labels[16 * w + 35];
    expect(houseTopo.clusterRag.clusterTopSkyFrac[roofCluster]).toBeGreaterThan(0.7);
    expect(houseTopo.clusterRag.clusterBelowSeamFrac[roofCluster]).toBeGreaterThan(0.7);

    const houseBake = bakeScenePhase(
      [{ id: "house", role: LayerRole.Prop, pixels: { width: w, height: h, data: houseData } }],
      { preset: PhasePresetId.WinterSnow },
    );
    let winSnow = 0;
    for (let y = 38; y <= 46; y++) {
      for (let x = 30; x <= 41; x++) {
        if (houseBake.bakes[0].stageMap[y * w + x] > 0) winSnow++;
      }
    }
    expect(winSnow).toBe(0);

    // 2. Hollow two-legged stone arch must NOT be misclassified as a solid `compIsGroundedDome`
    const archData = new Uint8ClampedArray(w * h * 4);
    for (let y = 14; y <= 62; y++) {
      const t = (y - 14) / 48;
      const halfW = Math.round(10 + 16 * Math.sin(Math.min(1, t * 1.4) * Math.PI * 0.5));
      for (let x = 36 - halfW; x <= 36 + halfW; x++) {
        if (y >= 34 && Math.abs(x - 36) <= 13) continue; // hollow arch opening between legs!
        const at = (y * w + x) * 4;
        archData[at] = 132;
        archData[at + 1] = 136;
        archData[at + 2] = 148;
        archData[at + 3] = 255;
      }
    }
    const archGbuf = reconstructLayerGBuffer25D({
      id: "arch",
      role: LayerRole.Prop,
      pixels: { width: w, height: h, data: archData },
    });
    const archSurf = analyzePropCanopySurfaceIntrinsic(archGbuf);
    const archCid = archSurf.compMap[20 * w + 36];
    expect(archCid).toBeGreaterThanOrEqual(0);
    expect(archSurf.compIsGroundedDome[archCid]).toBe(0);

    // 3. Flat 2D outlined card with an arbitrary dark mid-divider line and equal panel luminance must NOT become a 3D deck
    const cardData = new Uint8ClampedArray(w * h * 4);
    fill(cardData, 14, 10, 57, 62, 24, 26, 36);
    fill(cardData, 15, 11, 56, 35, 128, 134, 144); // tall upper panel (rH=25 > 30% of 53)
    fill(cardData, 15, 36, 56, 36, 24, 26, 36); // mid divider line
    fill(cardData, 15, 37, 56, 61, 128, 134, 144); // identical-luminance lower panel
    const cardGbuf = reconstructLayerGBuffer25D({
      id: "card",
      role: LayerRole.Prop,
      pixels: { width: w, height: h, data: cardData },
    });
    const cardSurf = analyzePropCanopySurfaceIntrinsic(cardGbuf);
    let deckFlagged = 0;
    for (let y = 11; y <= 35; y++) {
      for (let x = 15; x <= 56; x++) {
        if (cardSurf.hasLowerFacadeSeam[y * w + x]) deckFlagged++;
      }
    }
    expect(deckFlagged).toBe(0);

    // 4. Review regression checks:
    //    (a) Closed ring interior hole must have 0 RAG sky exposure; framed dark wall plaque gets 0 snow
    const ringData = new Uint8ClampedArray(w * h * 4);
    fill(ringData, 10, 10, 61, 61, 130, 135, 145);
    for (let y = 24; y <= 46; y++) {
      for (let x = 22; x <= 49; x++) {
        ringData[(y * w + x) * 4 + 3] = 0; // hollow interior hole
      }
    }
    fill(ringData, 22, 47, 49, 58, 170, 120, 90); // distinct band directly under the enclosed hole
    const ringGbuf = reconstructLayerGBuffer25D({
      id: "ring",
      role: LayerRole.Prop,
      pixels: { width: w, height: h, data: ringData },
    });
    const ringTopo = analyzePropTopology(ringGbuf);
    const holeBandCluster = ringGbuf.labels[50 * w + 35];
    expect(holeBandCluster).toBeGreaterThanOrEqual(0);
    expect(ringTopo.clusterRag.clusterTopSkyFrac[holeBandCluster]).toBe(0);

    // Framed 1px dark border plaque inside dark wall -> 0 snow
    const plaqueData = new Uint8ClampedArray(houseData);
    fill(plaqueData, 29, 37, 42, 47, 24, 26, 36); // 1px dark frame around plaque
    fill(plaqueData, 30, 38, 41, 40, 224, 214, 168); // 12x3 framed plaque
    fill(plaqueData, 30, 41, 41, 46, 68, 76, 94); // restore wall below
    const plaqueBake = bakeScenePhase(
      [{ id: "plaque", role: LayerRole.Prop, pixels: { width: w, height: h, data: plaqueData } }],
      { preset: PhasePresetId.WinterSnow },
    );
    let plaqueSnow = 0;
    for (let y = 38; y <= 40; y++) {
      for (let x = 30; x <= 41; x++) {
        if (plaqueBake.bakes[0].stageMap[y * w + x] > 0) plaqueSnow++;
      }
    }
    expect(plaqueSnow).toBe(0);

    //    (b) Synchronized water is strictly independent of `propMode`, and omitted `groundMode` preserves Path extrusion
    const waterOnly = new Uint8ClampedArray(32 * 32 * 4);
    for (let i = 0; i < 32 * 32; i++) {
      waterOnly[i * 4] = 48;
      waterOnly[i * 4 + 1] = 112;
      waterOnly[i * 4 + 2] = 172;
      waterOnly[i * 4 + 3] = 255;
    }
    const syncBase = {
      ...PHASE_PRESETS[PhasePresetId.GeodesicPetrify],
      operators: {
        ...PHASE_PRESETS[PhasePresetId.GeodesicPetrify].operators,
        propMode: PropPhaseMode.TopBlanket,
      },
    };
    const syncPyroProp = {
      ...syncBase,
      operators: {
        ...syncBase.operators,
        propMode: PropPhaseMode.UpwardPyrolysis,
      },
    };
    const wfA = evaluateSceneFrame(
      bakeScenePhase([{ id: "w", role: LayerRole.Water, pixels: { width: 32, height: 32, data: waterOnly } }], {
        preset: syncBase,
      }),
      { stage: 2.4, frontProgress: 0.6, particles: false },
    );
    const wfB = evaluateSceneFrame(
      bakeScenePhase([{ id: "w", role: LayerRole.Water, pixels: { width: 32, height: 32, data: waterOnly } }], {
        preset: syncPyroProp,
      }),
      { stage: 2.4, frontProgress: 0.6, particles: false },
    );
    expect(Array.from(wfA.data)).toEqual(Array.from(wfB.data));

    //    (c) WaterProp below Water Z does NOT cut inner shore; toroidal EDT wraps across seam; 32768-wide EDT stays exact
    const wpData = new Uint8ClampedArray(32 * 32 * 4);
    for (let y = 14; y <= 18; y++) {
      for (let x = 14; x <= 18; x++) {
        const at = (y * 32 + x) * 4;
        wpData[at] = 120;
        wpData[at + 1] = 120;
        wpData[at + 2] = 120;
        wpData[at + 3] = 255;
      }
    }
    const belowWaterCoupling = bakeScenePhase(
      [
        { id: "wp", role: LayerRole.WaterProp, zIndex: 0, pixels: { width: 32, height: 32, data: wpData } },
        { id: "water", role: LayerRole.Water, zIndex: 10, pixels: { width: 32, height: 32, data: waterOnly } },
      ],
      { preset: PhasePresetId.WinterSnow },
    ).coupling;
    expect(belowWaterCoupling.shoreDistance[16 * 32 + 19]).toBeGreaterThan(10);

    const toroEdt = exactEuclideanDistanceTransform(16, 3, (idx) => idx === 16, true);
    expect(toroEdt[16 + 15]).toBeCloseTo(1, 4);
    const wideEdt = exactEuclideanDistanceTransform(32768, 1, (idx) => idx === 0, false);
    expect(wideEdt[32767]).toBeCloseTo(32767, 1);

    //    (d) Auto pseudo-layering preserves `phaseMask` on the split backdrop layer
    const autoData = new Uint8ClampedArray(32 * 32 * 4);
    for (let i = 0; i < 32 * 32; i++) {
      autoData[i * 4] = 236;
      autoData[i * 4 + 1] = 230;
      autoData[i * 4 + 2] = 206;
      autoData[i * 4 + 3] = 255;
    }
    for (let y = 12; y < 20; y++) {
      for (let x = 12; x < 20; x++) {
        const at = (y * 32 + x) * 4;
        autoData[at] = 110;
        autoData[at + 1] = 115;
        autoData[at + 2] = 124;
      }
    }
    const zeroMask = new Uint8Array(32 * 32);
    const autoFrame = evaluateSceneFrame(
      bakeScenePhase(
        [{ id: "auto", role: LayerRole.Auto, phaseMask: zeroMask, pixels: { width: 32, height: 32, data: autoData } }],
        { preset: PhasePresetId.WinterSnow },
      ),
      { stage: 4, frontProgress: 1, particles: false },
    );
    expect(autoFrame.data[0]).toBe(236);
    expect(autoFrame.data[1]).toBe(230);
    expect(autoFrame.data[2]).toBe(206);

    //    (e) Smooth shelter across 270 deg windStrength 0.174 -> 0.176 (zero direction flip!)
    const g64 = new Uint8ClampedArray(64 * 64 * 4);
    const p64 = new Uint8ClampedArray(64 * 64 * 4);
    for (let i = 0; i < 64 * 64; i++) {
      g64[i * 4] = 90;
      g64[i * 4 + 1] = 140;
      g64[i * 4 + 2] = 75;
      g64[i * 4 + 3] = 255;
    }
    for (let y = 24; y < 40; y++) {
      for (let x = 28; x < 36; x++) {
        const at = (y * 64 + x) * 4;
        p64[at] = 120;
        p64[at + 1] = 120;
        p64[at + 2] = 130;
        p64[at + 3] = 255;
      }
    }
    const sh270a = bakeScenePhase(
      [
        { id: "g", role: LayerRole.Ground, zIndex: 0, pixels: { width: 64, height: 64, data: g64 } },
        { id: "p", role: LayerRole.Prop, zIndex: 1, pixels: { width: 64, height: 64, data: p64 } },
      ],
      { windAngle: 270, windStrength: 0.174 },
    ).coupling.shelter;
    const sh270b = bakeScenePhase(
      [
        { id: "g", role: LayerRole.Ground, zIndex: 0, pixels: { width: 64, height: 64, data: g64 } },
        { id: "p", role: LayerRole.Prop, zIndex: 1, pixels: { width: 64, height: 64, data: p64 } },
      ],
      { windAngle: 270, windStrength: 0.176 },
    ).coupling.shelter;
    let maxFlip270 = 0;
    for (let i = 0; i < 64 * 64; i++) {
      const d = Math.abs(sh270a[i] - sh270b[i]);
      if (d > maxFlip270) maxFlip270 = d;
    }
    expect(maxFlip270).toBeLessThan(0.02);

    //    (f) Firefly stops after finite loopDuration
    const ffBake = bakeScenePhase(
      [{ id: "g", role: LayerRole.Ground, pixels: { width: 32, height: 32, data: waterOnly } }],
      { preset: PhasePresetId.CavityMoss },
    );
    const ffPool = createParticlePool(32, 32, 0);
    const ffAfterLoop = evaluateCollidingParticles(ffPool, ffBake, 1.5, 1.0);
    expect(ffAfterLoop.length).toBe(0);
  });
});
