import { boxMeanSeparable } from "../../../base/integral-image.js";
import {
  GroundPhaseMode,
  LayerRole,
  type CrossLayerCoupling,
  type LayerGBuffer25D,
  type PhasePresetConfig,
} from "../../../base/types/index.js";
import type { GroundSurfaceIntrinsic } from "./intrinsic.js";
import { resolveGroundOperator, type GroundPixelContext } from "./operators/index.js";

const RAD_PER_DEGREE = Math.PI / 180;

/**
 * Bake phenomenon-specific phase arrival thresholds and 5-tone shading for a `Ground` or `Path` layer
 * by dispatching each foreground pixel to its declarative `GroundPhaseOperator`.
 */
export function bakeGroundOrPathLayer(
  layer: LayerGBuffer25D,
  intrinsic: GroundSurfaceIntrinsic,
  coupling: CrossLayerCoupling,
  incidentOcclusion: Float32Array,
  preset: PhasePresetConfig,
  windAngleDeg: number,
  macroDrift: Float32Array,
  medDrift: Float32Array,
  jitter: Float32Array,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  toneMap: Uint8Array,
  salt: number,
  windStrength = 0.35,
): void {
  const {
    width,
    height,
    foreground,
    paintedLightSignal,
    luminance,
    minLuminance,
    luminanceRange,
  } = layer;
  const { isVerticalCliffFace, cliffTopDist, cliffBotDist } = intrinsic;
  const surface = preset.surface ?? {};
  const cliffDrape = surface.cliffDrape ?? 0.52;
  const microReliefWeight = surface.microReliefWeight ?? 0.48;
  const roadClearance = surface.roadClearance ?? 0.54;
  const ops = preset.operators ?? {};
  const groundMode = ops.groundMode ?? GroundPhaseMode.CryoBlanket;
  const operator = resolveGroundOperator(groundMode);

  const wRad = windAngleDeg * RAD_PER_DEGREE;
  const wx = Math.cos(wRad);
  const wy = Math.sin(wRad);
  const sceneScale = Math.max(0.6, Math.min(2.2, Math.sqrt((width * height) / (352 * 256))));
  const macroBoxR = Math.max(2, Math.min(8, Math.round(4 * sceneScale)));

  const smoothMacro = boxMeanSeparable(
    boxMeanSeparable(macroDrift, width, height, macroBoxR),
    width,
    height,
    macroBoxR,
  );

  // Reusable pixel context avoids per-pixel heap allocations across W * H iterations
  const ctx: { -readonly [K in keyof GroundPixelContext]: GroundPixelContext[K] } = {
    layer,
    intrinsic,
    x: 0,
    y: 0,
    i: 0,
    normL: 0,
    microRelief: 0,
    driftWave: 0,
    smoothMacroVal: 0,
    cliffTopBand: 0,
    cliffBotBand: 0,
    cliffPenalty: 0,
    sh: 0,
    ao: 0,
    path: 0,
    wx,
    wy,
    windStrength,
    sceneScale,
    microReliefWeight,
    roadClearance,
    multiToneLitter: ops.multiToneLitter ?? false,
    enableFractureVeins: ops.enableFractureVeins ?? false,
    salt,
    stageMap,
    continuousRank,
    toneMap,
  };

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i] || (layer.role === LayerRole.Ground && coupling.waterMask[i])) continue;
      if (layer.phaseMask && !layer.phaseMask[i]) continue;
      if (operator.blocksUnderOccluder && incidentOcclusion[i] >= 0.75) continue;

      const normL = Math.max(0, Math.min(0.999, (luminance[i] - minLuminance) / luminanceRange));
      const microRelief = Math.max(0, Math.min(1, 0.54 + paintedLightSignal[i] * 3.8));
      const driftWave = Math.max(
        0,
        Math.min(1, 0.5 + 0.22 * macroDrift[i] + 0.14 * medDrift[i] + 0.06 * jitter[i]),
      );

      const cliffTopBand = 1.8 + 2.0 * driftWave;
      const cliffBotBand = 1.0 + 1.8 * driftWave;

      let cliffPenalty = 0;
      if (isVerticalCliffFace[i]) {
        const dTop = cliffTopDist[i];
        const dBot = cliffBotDist[i];
        const drapeScale = 0.35 + 1.25 * cliffDrape;
        const overhangDepth =
          (3.0 + 4.4 * driftWave + 2.6 * microRelief + 1.2 * jitter[i]) * drapeScale;
        const topFactor = Math.max(
          0,
          Math.min(1, (dTop - overhangDepth * 0.35) / Math.max(1.2, overhangDepth * 0.65)),
        );
        const bankHeight =
          (1.8 + 3.4 * driftWave + 1.8 * microRelief + 1.0 * jitter[i]) * drapeScale;
        const botFactor = Math.max(
          0,
          Math.min(1, (dBot - bankHeight * 0.32) / Math.max(1.2, bankHeight * 0.68)),
        );
        const wallExposure = topFactor * botFactor;

        const localProtrusion = Math.max(
          0,
          Math.min(
            1.0,
            Math.max(0, paintedLightSignal[i] - 0.015) * 5.2 +
              Math.max(0, microRelief - 0.56) * 2.4 +
              Math.max(0, normL - 0.56) * 1.6,
          ),
        );
        const shelfSupport = Math.min(1.0, localProtrusion * Math.min(1.35, drapeScale));
        const creviceHold =
          paintedLightSignal[i] < -0.025 || layer.thinOutline[i] === 1 ? 0.14 : 0;
        cliffPenalty = wallExposure * Math.max(0.05, 0.78 - 0.73 * shelfSupport + creviceHold);
      }

      ctx.x = x;
      ctx.y = y;
      ctx.i = i;
      ctx.normL = normL;
      ctx.microRelief = microRelief;
      ctx.driftWave = driftWave;
      ctx.smoothMacroVal = smoothMacro[i];
      ctx.cliffTopBand = cliffTopBand;
      ctx.cliffBotBand = cliffBotBand;
      ctx.cliffPenalty = cliffPenalty;
      ctx.sh = coupling.shelter[i];
      ctx.ao = coupling.contactAo[i];
      ctx.path =
        layer.role === LayerRole.Path
          ? Math.max(0.28, coupling.pathMask[i])
          : coupling.pathMask[i];

      operator.evaluatePixel(ctx);
    }
  }
}
