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
  PhasePresetId,
  PropPhaseMode,
  reconstructLayerGBuffer25D,
  rgbToOklab,
  oklabToRgb,
  smoothJitter,
  WaterPhaseMode,
  type PhasePresetConfig,
  type PixelBuffer,
  type SceneLayerInput,
} from "./index.js";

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
      windSway: false,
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
    expect(tier3Bake.layers.length).toBe(3);
    expect(tier3Bake.layers.map((l) => l.role)).toEqual([
      LayerRole.Ground,
      LayerRole.Water,
      LayerRole.Prop,
    ]);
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
      const b = baker.bake({ preset: p.id });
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
});
