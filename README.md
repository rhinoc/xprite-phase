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
   ├── Shared Operators (src/phase/shared/): Geometric Affinity, Wavefront, Glare/Cracks, Morphology
   ├── 2D Terrain Pipeline (src/phase/terrain/): Ground/Path Intrinsic + GroundPhaseOperator Subclasses & Water Phase
   └── 2.5D Object Pipeline (src/phase/object/{topology,surface,deposition,operators}/):
       Cluster RAG, 2.5D Primitives, O(N) Incident Visibility & Polymorphic ObjectPhaseOperator Subclasses
        │
        ▼
4. Oklab Palette LUT, Frame Evaluator & Stateless 2.5D Particles (src/palette/, src/evaluate/, src/dynamics/)
   ├── Oklab Chromatic Adaptation & Quantized 2.5D Point-Light LUT (100% palette cardinality preserved)
   ├── Modular Frame Compositor (src/evaluate/): Water/Surface Shaders, Erosion & Firefly Micro-Glow
   └── Stateless Analytical 2.5D Particles (Snow, Autumn Leaves, Fireflies, Embers, Rain) colliding with 2.5D Ledges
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

// 2. Evaluate a stage, freeze front, and animation timestamp
const frame = evaluateSceneFrame(baked, {
  stage: 3,
  frontProgress: 0.8,
  time: 4.5,
  preservePalette: true,
});
```

`layeredCoupling` controls shelter, contact AO, inner shorelines, and incident occlusion between layers.
`morphology` controls per-layer effects such as outline lift and overhangs. Particles can land on per-layer ledges with either setting disabled.

## License

MIT
