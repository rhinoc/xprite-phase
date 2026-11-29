import { describe, expect, it } from "vitest";
import {
  bakeScenePhase,
  createOklabPaletteLut,
  createParticlePool,
  createScenePhaseBaker,
  evaluateCollidingParticles,
  evaluateSceneFrame,
  ExtrudeKind,
  GroundPhaseMode,
  LayerRole,
  oklabToRgb,
  ParticleKind,
  PHASE_PRESETS,
  PhasePresetId,
  PropPhaseMode,
  reconstructLayerGBuffer25D,
  rgbToOklab,
  WaterPhaseMode,
  type PhasePresetConfig,
  type PixelBuffer,
  type SceneLayerInput,
} from "../index.js";
import {
  createDarkArmorSprite,
  createLayeredTestScene,
  createTestSprite,
} from "./fixtures.js";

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

  it("places snow on dark metallic armor and renders lifted outlines with coupling disabled", () => {
    const darkArmor = createDarkArmorSprite(32, 32);
    const baked = bakeScenePhase(
      [{ id: "armor", role: LayerRole.Prop, pixels: darkArmor }],
      { preset: PhasePresetId.WinterSnow, layeredCoupling: false, morphology: true },
    );
    const { stageMap, extrudeKind } = baked.bakes[0];
    expect(stageMap.filter((stage) => stage > 0).length).toBeGreaterThan(15);

    const outlineIndex = extrudeKind.indexOf(ExtrudeKind.LiftedOutline);
    expect(outlineIndex).toBeGreaterThanOrEqual(0);
    expect(darkArmor.data[outlineIndex * 4 + 3]).toBe(0);

    const frame = evaluateSceneFrame(baked, { stage: 4, particles: false });
    expect(frame.data[outlineIndex * 4 + 3]).toBe(255);
  });

  it.each([
    { preset: PhasePresetId.WinterSnow, speed: 18, startY: -3 },
    { preset: PhasePresetId.NightRain, speed: 5, startY: -4 },
  ])("lands $preset particles on a ledge with coupling and morphology disabled", ({ preset, speed, startY }) => {
    const armor = createDarkArmorSprite(32, 32);
    const scene = bakeScenePhase(
      [{ id: "armor", role: LayerRole.Prop, pixels: armor, zIndex: 0 }],
      { preset, layeredCoupling: false, morphology: false, windStrength: 0 },
    );
    const ledgeIndex = scene.layers[0].collisionLedge.indexOf(1);
    expect(ledgeIndex).toBeGreaterThanOrEqual(0);
    const x = ledgeIndex % scene.width;
    const y = Math.floor(ledgeIndex / scene.width);
    const seed = {
      ...createParticlePool(scene.width, scene.height, [0], 1)[0],
      x0: x,
      startTime: 0,
      speed,
      sway: 0,
      defaultLandY: scene.height - 2,
    };
    const fallSpeed = 18;
    const time = (y - startY + 1.5) / fallSpeed;
    expect(evaluateCollidingParticles([seed], scene, time)).toMatchObject([{ x, y, size: 1 }]);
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

  it("evaluates stateless 2.5D colliding particles", () => {
    const layers = createLayeredTestScene();
    const baked = bakeScenePhase(layers, {
      preset: PhasePresetId.WinterSnow,
    });
    // Stateless particles: 0 particles at t=0, active particles at t=2.0, 0 particles past loopDuration
    const pool = createParticlePool(48, 48, 4, 80);
    expect(evaluateCollidingParticles(pool, baked, 0).length).toBe(0);
    expect(evaluateCollidingParticles(pool, baked, 2.5).length).toBeGreaterThan(5);
    expect(evaluateCollidingParticles(pool, baked, 19.9, 20.0).length).toBe(0);

    const emberBake = bakeScenePhase(layers, { preset: PhasePresetId.EmberDissolve });
    const embers = evaluateCollidingParticles(pool, emberBake, 2.5);
    expect(embers.some((ember) => ember.color === emberBake.preset.glowColor)).toBe(true);
    expect(embers.some((ember) => ember.isLightSource)).toBe(false);
  });

  it("lights scene pixels near firefly particles", () => {
    const baked = bakeScenePhase(createLayeredTestScene(), { preset: PhasePresetId.ForestMoss });
    const { width, height, layers, preset } = baked;
    const options = { stage: 0, frontProgress: 0, time: 2.5 };
    const pool = createParticlePool(width, height, layers.map((layer) => layer.zIndex));
    const fireflies = evaluateCollidingParticles(pool, baked, options.time);
    expect(fireflies.length).toBeGreaterThan(0);
    for (const firefly of fireflies) {
      expect(firefly.color).toEqual(preset.glowColor);
      expect(firefly.isLightSource).toBe(true);
    }

    const baseline = evaluateSceneFrame(baked, { ...options, particles: false });
    const lit = evaluateSceneFrame(baked, options);
    const bodies = new Set(fireflies.map(({ x, y }) => y * width + x));
    const hasLitNeighbor = fireflies.some(({ x, y }) =>
      [x - 1, x + 1].some((nearX) => {
        const index = y * width + nearX;
        if (nearX < 0 || nearX >= width || bodies.has(index)) return false;
        const offset = index * 4;
        return baseline.data[offset + 3] === 255 && (
          lit.data[offset] !== baseline.data[offset] ||
          lit.data[offset + 1] !== baseline.data[offset + 1] ||
          lit.data[offset + 2] !== baseline.data[offset + 2]
        );
      }),
    );
    expect(hasLitNeighbor).toBe(true);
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

  it("supports customizable PhaseSurfaceConfig parameters, all 8 presets, and fast cached rebaking", () => {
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

    // Verify all 8 built-in presets bake and evaluate cleanly
    const presets = Object.values(PHASE_PRESETS);
    expect(presets.length).toBe(8);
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
      glowColor: [212, 120, 255, 255],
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
      { preset: PhasePresetId.AutumnLeaves },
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
      { preset: PhasePresetId.AutumnLeaves },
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
