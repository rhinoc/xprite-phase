import { performance } from "node:perf_hooks";
import {
  createScenePhaseBaker,
  evaluateSceneFrame,
  hashU,
  LayerRole,
  PhasePresetId,
} from "../dist/index.js";

const W = 352;
const H = 256;

const PALETTE = [
  [86, 152, 74], [104, 172, 84], [64, 128, 60], [48, 114, 158],
  [74, 148, 184], [184, 220, 229], [164, 132, 98], [138, 106, 76],
  [92, 88, 102], [128, 124, 138], [172, 168, 182], [32, 34, 46],
  [186, 112, 68], [142, 78, 46], [56, 108, 52], [132, 184, 88],
];

function makeLayer(seed, density) {
  const data = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const h = hashU(x >> 3, y >> 3, seed);
      if (h > density) continue;
      const at = (y * W + x) * 4;
      const c = PALETTE[((x >> 2) + (y >> 2) * 3 + seed) % PALETTE.length];
      data[at] = c[0];
      data[at + 1] = c[1];
      data[at + 2] = c[2];
      data[at + 3] = 255;
    }
  }
  return { width: W, height: H, data };
}

const layers = [
  { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: makeLayer(1, 1.0) },
  { id: "water", role: LayerRole.Water, zIndex: 1, pixels: makeLayer(2, 0.25) },
  { id: "path", role: LayerRole.Path, zIndex: 2, pixels: makeLayer(3, 0.2) },
  { id: "water_prop", role: LayerRole.WaterProp, zIndex: 3, pixels: makeLayer(4, 0.08) },
  { id: "buildings", role: LayerRole.Prop, zIndex: 4, pixels: makeLayer(5, 0.3) },
  { id: "canopy", role: LayerRole.Canopy, zIndex: 5, pixels: makeLayer(6, 0.35) },
];

// Warmup
createScenePhaseBaker(layers);

const tInit0 = performance.now();
const baker = createScenePhaseBaker(layers);
const initMs = performance.now() - tInit0;

const warmBake = baker.bake({ preset: PhasePresetId.WinterSnow });
evaluateSceneFrame(warmBake, { stage: 3, frontProgress: 0.78, time: 1.0 });

const t0 = performance.now();
const baked = baker.bake({
  preset: PhasePresetId.WinterSnow,
  windAngle: 135,
  layeredCoupling: true,
  morphology: true,
});
const bakeMs = performance.now() - t0;

const t1 = performance.now();
const frame = evaluateSceneFrame(baked, {
  stage: 3,
  frontProgress: 0.78,
  time: 3.2,
  thermalSources: [{ x: 160, y: 120, meltRadius: 26, lightRadius: 56 }],
});
const evalMs = performance.now() - t1;

console.log(
  `[@xprite/phase bench] ${W}x${H} (6 layers = ${(W * H * 6).toLocaleString()} px): ` +
    `init25D=${initMs.toFixed(2)} ms | interactiveBake=${bakeMs.toFixed(2)} ms | evaluateFrame=${evalMs.toFixed(2)} ms`,
);
