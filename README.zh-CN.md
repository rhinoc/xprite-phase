# @xprite/phase

[![npm](https://img.shields.io/npm/v/@xprite/phase)](https://www.npmjs.com/package/@xprite/phase)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](https://github.com/rhinoc/xprite-phase/blob/main/README.md) | 简体中文

面向 2D 像素画的 2.5D 多层内禀几何重建、离散相场风化演算、调色板守恒重光照与表面碰撞粒子引擎。支持浏览器与 Node 运行，内置 WebGL2 渲染器与 Godot 4 着色器，基于 [@xprite/lighter](https://github.com/rhinoc/xprite-lighter) 构建，服务于 [Xprite](https://xprite.cc) 像素编辑器。

> **在线演示与原理文章：** [给像素场景做程序化天气与环境演化](https://outtascope.com/zh/writing/pixel-art-phase/) | [打开 Xprite 编辑器](https://xprite.cc) | [全部 Xprite 项目](#xprite-生态)

| 冬日积雪 | 夜雨湿润 | 余烬消融 |
| :---: | :---: | :---: |
| ![冬日积雪演进](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/fortress-snow.gif) | ![夜雨湿润演进](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/fortress-rain.gif) | ![余烬消融演进](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/fortress-ember.gif) |

*示例场景素材：[Tiny Swords](https://pixelfrog-assets.itch.io/tiny-swords) by Pixel Frog（CC0）。*

- **离散像素风演进**：支持积雪、落叶、风沙、夜雨、火山灰、苔藓、石化、余烬消融 8 种预设，杜绝半透明渐变模糊。
- **Oklab 调色板守恒**：色度适应与 2.5D 法线分阶着色，保持像素画色板克制与干净。
- **尺度无关的 2.5D 物体沉积**：基于连续几何场、Oklab 光度场、区域邻接图（Cluster RAG）与结构接缝分析，不含针对特定素材的物件模板或颜色硬编码。
- **跨图层 2.5D 空间耦合**：自动计算风场与树冠遮蔽、贴地接触 AO、跨层方向性遮挡与内外岸线精确欧氏距离场（Exact EDT），无需手绘遮罩图。
- **游戏引擎导出**：每个图层可导出紧凑的 RGBA8 `phaseMapTexture`，可直接接入 WebGL2 与 Godot 4。

## 安装

```bash
npm install @xprite/phase
```

## 快速开始

输入图像格式为 `{ width, height, data: Uint8ClampedArray }`（非预乘 RGBA）。

### 多图层场景

```ts
import {
  createScenePhaseBaker,
  evaluateSceneFrame,
  LayerRole,
  PhasePresetId,
} from "@xprite/phase";

// 1. 重建一次 2.5D 图层 G-Buffer
const baker = createScenePhaseBaker([
  { id: "ground", role: LayerRole.Ground, zIndex: 0, pixels: groundRgba },
  { id: "water", role: LayerRole.Water, zIndex: 1, pixels: waterRgba },
  { id: "path", role: LayerRole.Path, zIndex: 2, pixels: bridgeRgba },
  { id: "shrine", role: LayerRole.WaterProp, zIndex: 3, pixels: shrineRgba },
  { id: "houses", role: LayerRole.Prop, zIndex: 4, grounded: true, pixels: housesRgba },
  { id: "canopy", role: LayerRole.Canopy, zIndex: 5, pixels: canopyRgba },
]);

// 2. 烘焙相场贴图（切换预设或风向时复用几何缓存）
const baked = baker.bake({
  preset: PhasePresetId.WinterSnow,
  windAngle: 135,
  windStrength: 0.35,
  layeredCoupling: true,
  morphology: true,
  adaptiveRamp: true,
});

// 3. 按阶段、前沿进度与时间戳实时求值
const frame = evaluateSceneFrame(baked, {
  stage: 3.12,
  frontProgress: 0.78,
  time: 4.5,
  particles: true,
  preservePalette: true,
});
```

### 单张精灵图

直接传入单个 `PixelBuffer` 即可，引擎会自动分离边缘纯色或渐变背景（不做色相猜测），并将互不连通的精灵作为独立物体分别演算。

```ts
import { bakeScenePhase, evaluateSceneFrame, PhasePresetId } from "@xprite/phase";

const baked = bakeScenePhase(spriteRgba, {
  preset: PhasePresetId.WinterSnow,
  windAngle: 135,
});
const frame = evaluateSceneFrame(baked, { stage: 3, frontProgress: 0.78, time: 0 });
```

### WebGL2 实时渲染

```ts
import { createPhaseWebGLRenderer } from "@xprite/phase/webgl";

const renderer = createPhaseWebGLRenderer(canvas);
renderer.uploadBake(baked);
renderer.render({ stage: 3.12, frontProgress: 0.78, time: 4.5, particles: true });
```

### Godot 4 着色器

[`shaders/godot/`](shaders/godot/) 目录下提供可直接消费 `phaseMapTexture` 的 Godot 4 `canvas_item` 着色器：

- [`phase_surface.gdshader`](shaders/godot/phase_surface.gdshader)：表面堆积、季节调色、顶缘描边抬升、外扩雪帽与檐下垂挂物。
- [`phase_water.gdshader`](shaders/godot/phase_water.gdshader)：岸线 SDF 结冰或退水前沿、前沿高光边与分叉冰裂纹。

## 内置预设

以下 8 种预设共享同一套 2.5D 几何特征与统一的 RGBA8 `phaseMapTexture` 协议：

| 冬日积雪 | 秋日落叶 | 沙漠风沙 | 夜雨湿润 |
| :---: | :---: | :---: | :---: |
| ![冬日积雪](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/preset-winter-snow.png) | ![秋日落叶](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/preset-autumn-leaves.png) | ![沙漠风沙](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/preset-desert-sand.png) | ![夜雨湿润](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/preset-night-rain.png) |
| **火山灰烬** | **森林苔藓** | **岩石石化** | **余烬消融** |
| ![火山灰烬](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/preset-volcanic-ash.png) | ![森林苔藓](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/preset-forest-moss.png) | ![岩石石化](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/preset-stone-petrify.png) | ![余烬消融](https://raw.githubusercontent.com/rhinoc/xprite-phase/main/docs/images/preset-ember-dissolve.png) |

| 预设 | 类型 | 表现特征 |
| --- | --- | --- |
| `PhasePresetId.WinterSnow` | 天气 | 2.5D 重力覆雪、迎风侧挂雪、水面结冰与冰裂纹、碰撞雪花粒子 |
| `PhasePresetId.AutumnLeaves` | 天气 | 树冠整冠秋色演替、地面与水面落叶堆积、飘落红叶 |
| `PhasePresetId.DesertSand` | 天气 | 迎风沙脊堆积、水域干涸退缩、风沙粒子 |
| `PhasePresetId.NightRain` | 天气 | 多孔湿润变暗、向上菲涅尔湿面高光、水面雨纹与飞溅雨滴 |
| `PhasePresetId.VolcanicAsh` | 异变 | 火山灰覆盖、水面冷却熔岩壳裂纹、上升余烬 |
| `PhasePresetId.ForestMoss` | 异变 | 缝隙附生苔藓、地表苔毯、岸边水草与萤火虫微光 |
| `PhasePresetId.StonePetrify` | 异变 | 跨地形、建筑与水域同步推进的测地波前石化 |
| `PhasePresetId.EmberDissolve` | 异变 | 同步热解波前与末阶段侵蚀消融 |

## 演示与基准测试

- `pnpm run build && pnpm run demo`：在 `http://localhost:8735/demo/` 启动浏览器交互演示，内置程序化生成的 6 图层 2.5D 像素场景，并支持拖入自定义 PNG/WebP 图片实时测试。
- `pnpm run bench`：测试 `352×256` 6 图层场景（`540,672` 像素）的几何重建、交互重烘焙与 CPU 帧求值耗时（Apple Silicon / Node 24 实测约 `init25D ≈ 270 ms`、`interactiveBake ≈ 85–100 ms`、`evaluateFrame ≈ 14 ms`）。
- `pnpm test`：运行全部 67 项单元测试与反事实测试（跨尺度泛化、调色板守恒、跨图层遮挡、无风角度不变性等）。

<!-- xprite-ecosystem:start -->
## Xprite 生态

| 项目 | 简介 | 链接 |
| :--- | :--- | :--- |
| [Xprite](https://github.com/rhinoc/xprite) | 浏览器里的像素画与动画编辑器 | [打开编辑器](https://xprite.cc) |
| [@xprite/pixelate](https://github.com/rhinoc/xprite-pixelate) | 还原 AI/放大像素画的真实网格，以及图片像素化 | [npm](https://www.npmjs.com/package/@xprite/pixelate)、[演示与原理](https://outtascope.com/zh/writing/pixel-art-restoration/)（[图片像素化](https://outtascope.com/zh/writing/image-to-pixel-art/)） |
| [@xprite/lighter](https://github.com/rhinoc/xprite-lighter) | 为像素画生成法线贴图、光照遮罩与重光照效果 | [npm](https://www.npmjs.com/package/@xprite/lighter)、[演示与原理](https://outtascope.com/zh/writing/pixel-art-lighting/) |
| **@xprite/phase**（当前仓库） | 面向 2D 像素画的 2.5D 几何、相场风化与粒子引擎 | [npm](https://www.npmjs.com/package/@xprite/phase)、[演示与原理](https://outtascope.com/zh/writing/pixel-art-phase/) |
<!-- xprite-ecosystem:end -->

## 许可证

MIT，详见 [`LICENSE`](LICENSE)。
