import { normalizeNormalMapOptions } from "@xprite/lighter";
import { describe, expect, it } from "vitest";
import {
  bakeScenePhase,
  createParticlePool,
  createScenePhaseBaker,
  evaluateCollidingParticles,
  evaluateSceneFrame,
  ExtrudeKind,
  LayerRole,
  PhasePresetId,
  SceneProjection,
  type PixelBuffer,
  type SceneLayerInput,
} from "../index.js";
import { createLayeredTestScene } from "./fixtures.js";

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
    const openBake = bakeScenePhase(drawShelf(false), { windAngle: 90, windScatter: 0 });
    const overhangBake = bakeScenePhase(drawShelf(true), { windAngle: 90, windScatter: 0 });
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
      { preset: PhasePresetId.AutumnLeaves },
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
      { preset: PhasePresetId.AutumnLeaves },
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
});
