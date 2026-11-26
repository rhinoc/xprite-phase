# `@xprite/phase`

**2.5D Layered Intrinsic Geometry, Discrete Phase-Field Weathering, Palette-Preserving Relighting, and Surface-Colliding Particles for 2D Pixel Art.**

`@xprite/phase` brings 3D-style **Smart Masks** and **Discrete Phase-Field Transport** to 2D pixel art while strictly honoring pixel-art aesthetics:
- **Discrete step evolution** (zero continuous alpha fades or blurry gradients)
- **Oklab palette conservation** (zero non-palette stray colors)
- **Outline & cluster topology** (closed 1px outline lifting, cellular sandpile repose sliding, valley bridging, and overhang filaments)
- **Cross-layer 2.5D coupling** (automatic wind-shelter raymarching and inner/outer shoreline Exact EDT without hand-drawn `mask.png` files)

---

## Architecture

```text
[SceneLayerInput[] or Single PixelBuffer]
        │
        ▼
1. Intrinsic 2.5D Layer G-Buffer (src/intrinsic/, powered by @xprite/lighter)
   ├── Perceptual Oklab/CIELAB 4-connected clusters & thin dark outline mask
   ├── O(N) Meijster Exact Euclidean Distance Transform (silhouette SDF)
   ├── Faceted 2.5D Surface Normals N = (nx, ny, nz) & Height Field H(x, y)
   ├── Mean Curvature κ = div(N), Cavity Occlusion C(x, y), & Delighting Signal Lp(x, y)
   └── Scale-Adaptive Cap Depth d_max & 2.5D Particle Collision Ledges
        │
        ▼
2. Cross-Layer 2.5D Spatial Coupling (src/coupling/)
   ├── 2.5D Horizon Raymarched Wind/Sun Shelter Field (Canopy/Props → Ground/Lower Props)
   ├── Cross-Layer Vertical Contact Ambient Occlusion (Contact AO)
   └── Joint Inner & Outer Shoreline Exact EDT (Water + intersecting WaterProps)
        │
        ▼
3. Universal Phase-Field Solver & Cellular Sandpile Morphology (src/phase/)
   ├── Geometric Affinity: G(x,y) = w_N(N·ω) + w_κ·κ + w_C·C + w_D·f(D) + w_E·(1 - Shelter)
   ├── Anisotropic Seed Nucleation + O(N) Separable Integral Image Jitter + Texture Hysteresis Holes
   ├── Cellular Sandpile Repose Sliding + 1px Valley Bridging + Closed-Outline Extrusion + Overhang Icicles/Vines
   └── Quantile Normalization → Compact RGBA8 PhaseMap (R=Rank, G=Tone, B=Flags|Stage, A=Cracks)
        │
        ▼
4. Oklab Palette-Preserving Evaluator & Stateless 2.5D Particles (src/palette/, src/dynamics/)
   ├── Oklab Chromatic Adaptation & Quantized 2.5D Point-Light LUT (100% palette cardinality preserved)
   ├── Interactive Thermal Light Sources (real-time 2.5D normal lighting + localized discrete melting)
   └── Stateless Analytical 2.5D Particles (Snow, Sakura, Fireflies, Embers, Rain) colliding with 2.5D Ledges
```

---

## Quick Start

```ts
import {
  bakeScenePhase,
  evaluateSceneFrame,
  LayerRole,
  PhasePresetId,
} from "@xprite/phase";

// 1. Bake once at load (typically < 10 ms for a 6-layer scene)
const baked = bakeScenePhase(
  [
    { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: groundPng },
    { id: "water", role: LayerRole.Water, zIndex: 1, pixels: waterPng },
    { id: "shrine", role: LayerRole.WaterProp, zIndex: 2, pixels: shrinePng },
    { id: "houses", role: LayerRole.Prop, zIndex: 3, pixels: housesPng },
    { id: "canopy", role: LayerRole.Canopy, zIndex: 4, pixels: treesPng },
  ],
  {
    preset: PhasePresetId.WinterSnow,
    windAngle: 135,
    layeredCoupling: true,
    morphology: true,
  },
);

// 2. Evaluate any discrete stage, freeze front, timestamp, or thermal torch position
const frame = evaluateSceneFrame(baked, {
  stage: 3,
  frontProgress: 0.8,
  time: 4.5,
  preservePalette: true,
  thermalSources: [{ x: 120, y: 85, meltRadius: 26, lightRadius: 56 }],
});
```

## License

MIT
