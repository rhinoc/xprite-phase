import { describe, expect, it } from "vitest";
import {
  bakeScenePhase,
  computeCrossLayerCoupling,
  LayerRole,
  PhasePresetId,
  reconstructLayerGBuffer25D,
} from "../index.js";
import { createLayeredTestScene, createTestSprite } from "./fixtures.js";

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

  it("projects split elevated Canopy umbrella shelter onto visible ground around its lower-Z Prop trunk and delays snow there", () => {
    const w = 96;
    const h = 96;
    const groundData = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      groundData[i * 4] = 92;
      groundData[i * 4 + 1] = 146;
      groundData[i * 4 + 2] = 74;
      groundData[i * 4 + 3] = 255;
    }

    // Separate lower-Z Prop trunk (x=44..52, y=42..66) supporting an elevated Canopy crown (x=28..68, y=10..48)
    const propData = new Uint8ClampedArray(w * h * 4);
    for (let y = 42; y <= 66; y++) {
      for (let x = 44; x <= 52; x++) {
        const at = (y * w + x) * 4;
        propData[at] = 108;
        propData[at + 1] = 78;
        propData[at + 2] = 54;
        propData[at + 3] = 255;
      }
    }

    const canopyData = new Uint8ClampedArray(w * h * 4);
    for (let y = 10; y <= 48; y++) {
      for (let x = 28; x <= 68; x++) {
        const dx = (x - 48) / 20;
        const dy = (y - 29) / 19;
        if (dx * dx + dy * dy <= 1.0) {
          const at = (y * w + x) * 4;
          canopyData[at] = 64;
          canopyData[at + 1] = 128;
          canopyData[at + 2] = 52;
          canopyData[at + 3] = 255;
        }
      }
    }

    const trunkOnly = bakeScenePhase(
      [
        { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: { width: w, height: h, data: groundData } },
        { id: "trunk", role: LayerRole.Prop, zIndex: 1, pixels: { width: w, height: h, data: propData } },
      ],
      { preset: PhasePresetId.WinterSnow, windAngle: 135, windStrength: 0.35 },
    );
    const withCanopy = bakeScenePhase(
      [
        { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: { width: w, height: h, data: groundData } },
        { id: "trunk", role: LayerRole.Prop, zIndex: 1, pixels: { width: w, height: h, data: propData } },
        { id: "canopy", role: LayerRole.Canopy, zIndex: 2, pixels: { width: w, height: h, data: canopyData } },
      ],
      { preset: PhasePresetId.WinterSnow, windAngle: 135, windStrength: 0.35 },
    );

    // Causal counterfactual on the exact same visible grass beside the trunk (x=38..43, y=52..62):
    // adding the elevated Canopy crown must project umbrella shelter down around the trunk and
    // substantially delay WinterSnow arrival there without affecting distant open grass (x=4..20).
    let underSh = 0;
    let underShTrunkOnly = 0;
    let underRank = 0;
    let underRankTrunkOnly = 0;
    let underN = 0;
    let openSh = 0;
    let openN = 0;
    for (let y = 52; y <= 62; y++) {
      for (let x = 38; x <= 43; x++) {
        const i = y * w + x;
        underSh += withCanopy.coupling.shelter[i];
        underShTrunkOnly += trunkOnly.coupling.shelter[i];
        underRank += withCanopy.bakes[0].continuousRank[i] / 254;
        underRankTrunkOnly += trunkOnly.bakes[0].continuousRank[i] / 254;
        underN++;
      }
      for (let x = 4; x <= 20; x++) {
        const i = y * w + x;
        openSh += withCanopy.coupling.shelter[i];
        openN++;
      }
    }

    expect(underSh / underN).toBeGreaterThan(0.5);
    expect(underSh / underN - underShTrunkOnly / underN).toBeGreaterThan(0.45);
    expect(openSh / openN).toBeLessThan(0.05);
    expect(underRank / underN - underRankTrunkOnly / underN).toBeGreaterThan(0.25);
  });
});
