import { clamp, UINT8_MAX } from "@xprite/lighter";
import {
  ExtrudeKind,
  LayerRole,
  ParticleKind,
  WaterPhaseMode,
  type LayerGBuffer25D,
  type LayerPhaseBake,
  type PhaseEvaluateOptions,
  type PixelBuffer,
  type ScenePhaseBake,
} from "../base/types/index.js";
import {
  evaluateCollidingParticles,
  type EvaluatedParticle,
} from "../dynamics/colliding-particles.js";
import { getOrCreateFrameResources } from "./cache.js";
import { applyFireflyLightingPass } from "./firefly-lighting.js";
import { drawEvaluatedParticle } from "./particle-renderer.js";
import {
  evaluateSurfaceOverlayPixel,
  tryErodeDissolvablePixel,
  writeExtrudePixelToTarget,
} from "./surface-shader.js";
import { evaluateWaterPixel, type WaterShadeResult } from "./water-shader.js";

/**
 * Evaluate a baked 2.5D layered phase scene at a given stage, front progress, and timestamp.
 * Returns a straight-alpha RGBA PixelBuffer.
 */
export function evaluateSceneFrame(
  scene: ScenePhaseBake,
  options: PhaseEvaluateOptions = {},
): PixelBuffer {
  const { width, height, preset, layers, bakes } = scene;
  const count = width * height;
  const rawStage = clamp(options.stage ?? 3, 0, 4);
  const stage = Math.round(rawStage);
  const accumProgress = rawStage / 4.0;
  const frontProgress = clamp(options.frontProgress ?? 0.78, 0, 1);
  const time = options.time ?? 0;
  const preservePalette = options.preservePalette ?? true;
  const enableParticles = options.particles ?? true;

  const outData = new Uint8ClampedArray(count * 4);
  const compNx = new Float32Array(count);
  const compNy = new Float32Array(count);
  const compNz = new Float32Array(count).fill(1);
  const compPackedRgb = new Int32Array(count).fill(-1);

  const hasAnyPhase = rawStage > 0 || frontProgress > 0;
  const frameRes = getOrCreateFrameResources(
    scene,
    accumProgress,
    preservePalette,
    hasAnyPhase,
  );
  const lut = frameRes.lut!;
  const gradedLayers = frameRes.gradedLayers!;

  const particles: EvaluatedParticle[] =
    enableParticles && preset.particleKind !== ParticleKind.None
      ? evaluateCollidingParticles(
          frameRes.pool,
          scene,
          time,
          options.loopDuration,
        )
      : [];

  const waterMode = preset.operators?.waterMode ?? WaterPhaseMode.StefanFreeze;
  const isSynchronizedWavefront = waterMode === WaterPhaseMode.SynchronizedWavefront;
  const shadeOut: WaterShadeResult = { packed: 0, overlayNormalKind: 0 };

  function writeForegroundPixel(
    layer: LayerGBuffer25D,
    gradedBase: Int32Array,
    bake: LayerPhaseBake,
    idx: number,
  ): void {
    const st = bake.stageMap[idx];
    const rankNorm = bake.continuousRank[idx] / 254.0;
    const isGroundOrPath =
      layer.role === LayerRole.Ground || layer.role === LayerRole.Path;
    const inPhaseMask = !layer.phaseMask || layer.phaseMask[idx] !== 0;

    if (
      tryErodeDissolvablePixel(
        scene,
        layer,
        bake,
        idx,
        accumProgress,
        rankNorm,
        inPhaseMask,
        isGroundOrPath,
        outData,
        compPackedRgb,
      )
    ) {
      return;
    }

    let packed = gradedBase[idx];
    let overlayNormalKind: 0 | 1 | 2 = 0;

    if (inPhaseMask && layer.role === LayerRole.Water && !isSynchronizedWavefront) {
      evaluateWaterPixel(
        scene,
        bake,
        waterMode,
        idx,
        packed,
        stage,
        frontProgress,
        time,
        shadeOut,
      );
      packed = shadeOut.packed;
      overlayNormalKind = shadeOut.overlayNormalKind;
    } else if (
      inPhaseMask &&
      st > 0 &&
      bake.continuousRank[idx] < UINT8_MAX &&
      accumProgress > 0.001
    ) {
      evaluateSurfaceOverlayPixel(
        scene,
        layer,
        bake,
        idx,
        packed,
        accumProgress,
        rankNorm,
        isGroundOrPath,
        isSynchronizedWavefront,
        time,
        shadeOut,
      );
      packed = shadeOut.packed;
      overlayNormalKind = shadeOut.overlayNormalKind;
    }

    const dstAt = idx * 4;
    const srcR = (packed >>> 16) & UINT8_MAX;
    const srcG = (packed >>> 8) & UINT8_MAX;
    const srcB = packed & UINT8_MAX;
    const srcA = layer.pixels.data[dstAt + 3];
    const dstA = outData[dstAt + 3];

    if (srcA >= UINT8_MAX || dstA === 0) {
      outData[dstAt] = srcR;
      outData[dstAt + 1] = srcG;
      outData[dstAt + 2] = srcB;
      outData[dstAt + 3] = srcA;
      compPackedRgb[idx] = packed;
    } else if (srcA > 0) {
      const sa = srcA / UINT8_MAX;
      const da = dstA / UINT8_MAX;
      const outA = sa + da * (1 - sa);
      const outR =
        dstA >= UINT8_MAX
          ? Math.round(srcR * sa + outData[dstAt] * (1 - sa))
          : Math.round((srcR * sa + outData[dstAt] * da * (1 - sa)) / outA);
      const outG =
        dstA >= UINT8_MAX
          ? Math.round(srcG * sa + outData[dstAt + 1] * (1 - sa))
          : Math.round((srcG * sa + outData[dstAt + 1] * da * (1 - sa)) / outA);
      const outB =
        dstA >= UINT8_MAX
          ? Math.round(srcB * sa + outData[dstAt + 2] * (1 - sa))
          : Math.round((srcB * sa + outData[dstAt + 2] * da * (1 - sa)) / outA);
      outData[dstAt] = outR;
      outData[dstAt + 1] = outG;
      outData[dstAt + 2] = outB;
      outData[dstAt + 3] = dstA >= UINT8_MAX ? UINT8_MAX : Math.round(outA * UINT8_MAX);
      compPackedRgb[idx] = (outR << 16) | (outG << 8) | outB;
    }

    if (srcA >= 64 || dstA < 128) {
      if (overlayNormalKind === 2) {
        compNx[idx] = 0;
        compNy[idx] = 0;
        compNz[idx] = 1;
      } else if (overlayNormalKind === 1) {
        const bx = layer.normalX[idx] * 0.55;
        const by = layer.normalY[idx] * 0.55 + 0.16;
        const bz = layer.normalZ[idx] * 0.55 + 0.42;
        const bLen = Math.hypot(bx, by, bz) || 1;
        compNx[idx] = bx / bLen;
        compNy[idx] = by / bLen;
        compNz[idx] = bz / bLen;
      } else {
        compNx[idx] = layer.normalX[idx];
        compNy[idx] = layer.normalY[idx];
        compNz[idx] = layer.normalZ[idx];
      }
    }
  }

  // Composite layers in true ascending zIndex order and interleave 2.5D particles by exact Z interval
  const layerOrder = layers
    .map((_, idx) => idx)
    .sort((a, b) => layers[a].zIndex - layers[b].zIndex || a - b);

  if (layerOrder.length === 0) {
    for (const pt of particles) {
      drawEvaluatedParticle(scene, pt, time, outData, compPackedRgb);
    }
  } else {
    const firstZ = layers[layerOrder[0]].zIndex;
    for (const pt of particles) {
      if (pt.zLayer < firstZ) {
        drawEvaluatedParticle(scene, pt, time, outData, compPackedRgb);
      }
    }

    for (let oi = 0; oi < layerOrder.length; oi++) {
      const li = layerOrder[oi];
      const layer = layers[li];
      const bake = bakes[li];
      const gradedBase = gradedLayers[li];

      if (layer.visible) {
        for (let i = 0; i < count; i++) {
          if (!layer.foreground[i]) {
            if (bake.extrudeKind[i] !== ExtrudeKind.None) {
              writeExtrudePixelToTarget(
                scene,
                layer,
                bake,
                i,
                stage,
                accumProgress,
                outData,
                compPackedRgb,
                compNx,
                compNy,
                compNz,
              );
            }
          } else {
            writeForegroundPixel(layer, gradedBase, bake, i);
          }
        }
      }

      const curZ = layer.zIndex;
      const nextZ = oi + 1 < layerOrder.length ? layers[layerOrder[oi + 1]].zIndex : Infinity;
      if (nextZ > curZ) {
        for (const pt of particles) {
          if (pt.zLayer >= curZ && pt.zLayer < nextZ) {
            drawEvaluatedParticle(scene, pt, time, outData, compPackedRgb);
          }
        }
      }
    }
  }

  const fireflyLights = particles.filter((p) => p.isLightSource);
  applyFireflyLightingPass(
    width,
    height,
    fireflyLights,
    lut,
    compPackedRgb,
    compNx,
    compNy,
    compNz,
    outData,
  );

  return {
    width,
    height,
    data: outData,
  };
}
