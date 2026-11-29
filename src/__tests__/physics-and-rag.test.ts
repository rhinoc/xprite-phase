import { describe, expect, it } from "vitest";
import {
  bakeScenePhase,
  computeCrossLayerCoupling,
  createParticlePool,
  createScenePhaseBaker,
  evaluateCollidingParticles,
  evaluateSceneFrame,
  exactEuclideanDistanceTransform,
  ExtrudeKind,
  GroundPhaseMode,
  LayerRole,
  PHASE_PRESETS,
  PhaseMapFlag,
  PhasePresetId,
  PropPhaseMode,
  reconstructLayerGBuffer25D,
  SceneProjection,
  WaterPhaseMode,
  type PhasePresetConfig,
  type PixelBuffer,
  type SceneLayerInput,
} from "../index.js";
import { analyzeGroundSurfaceIntrinsic } from "../phase/terrain/index.js";
import {
  analyzePropTopology,
} from "../phase/object/index.js";

describe("@xprite/phase unified gravity-wind physics, Z coupling, and Cluster RAG", () => {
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

    // 2. NightRain at stage=0, frontProgress=0 preserves water pixels verbatim; calm NightRain & DesertSand are windAngle-invariant
    const rain0 = bakeScenePhase([waterL], { preset: PhasePresetId.NightRain, windAngle: 30, windStrength: 0 });
    const rain150 = bakeScenePhase([waterL], { preset: PhasePresetId.NightRain, windAngle: 150, windStrength: 0 });
    const fRainZero = evaluateSceneFrame(rain0, { stage: 0, frontProgress: 0, particles: false });
    expect(Array.from(fRainZero.data)).toEqual(Array.from(waterL.pixels.data));
    const fRainCalmA = evaluateSceneFrame(rain0, { stage: 3, frontProgress: 0.8, time: 1.5, particles: true });
    const fRainCalmB = evaluateSceneFrame(rain150, { stage: 3, frontProgress: 0.8, time: 1.5, particles: true });
    expect(Array.from(fRainCalmA.data)).toEqual(Array.from(fRainCalmB.data));

    const sand30 = bakeScenePhase([groundHigh], { preset: PhasePresetId.DesertSand, windAngle: 30, windStrength: 0 });
    const sand150 = bakeScenePhase([groundHigh], { preset: PhasePresetId.DesertSand, windAngle: 150, windStrength: 0 });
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

    // 5. Dual normals (`geomNormalX/Y/Z`), exact Euclidean `silhouetteDistance`, and continuous `extrudeRank` packing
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

    // 6. Continuous `shelter` windStrength scaling (no jump at 0 -> 0.01) & calm invariance on Modes B/C/D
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

    for (const calmPreset of [PhasePresetId.ForestMoss, PhasePresetId.NightRain, PhasePresetId.AutumnLeaves]) {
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

    // 7. Multi-biome ground cliff detection:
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

    // 2. Hollow two-legged stone arch keeps the lower piers bare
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
    const arch = bakeScenePhase([{ id: "arch", role: LayerRole.Prop, pixels: { width: w, height: h, data: archData } }]).bakes[0];
    expect(arch.stageMap[16 * w + 36]).toBeGreaterThan(0);
    for (let y = 48; y < 60; y++) {
      expect(arch.stageMap[y * w + 17]).toBe(0);
      expect(arch.stageMap[y * w + 55]).toBe(0);
    }

    // 3. Flat 2D outlined card with an arbitrary dark mid-divider line and equal panel luminance must NOT become a 3D deck
    const cardData = new Uint8ClampedArray(w * h * 4);
    fill(cardData, 14, 10, 57, 62, 24, 26, 36);
    fill(cardData, 15, 11, 56, 35, 128, 134, 144); // tall upper panel (rH=25 > 30% of 53)
    fill(cardData, 15, 36, 56, 36, 24, 26, 36); // mid divider line
    fill(cardData, 15, 37, 56, 61, 128, 134, 144); // identical-luminance lower panel
    const card = bakeScenePhase([{ id: "card", role: LayerRole.Prop, pixels: { width: w, height: h, data: cardData } }]).bakes[0];
    for (let y = 20; y <= 50; y++) {
      for (let x = 15; x <= 56; x++) expect(card.stageMap[y * w + x]).toBe(0);
    }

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
      ...PHASE_PRESETS[PhasePresetId.StonePetrify],
      operators: {
        ...PHASE_PRESETS[PhasePresetId.StonePetrify].operators,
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
      { preset: PhasePresetId.ForestMoss },
    );
    const ffPool = createParticlePool(32, 32, 0);
    const ffAfterLoop = evaluateCollidingParticles(ffPool, ffBake, 1.5, 1.0);
    expect(ffAfterLoop.length).toBe(0);
  });
});

