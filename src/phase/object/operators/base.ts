import type {
  CrossLayerCoupling,
  LayerGBuffer25D,
  PhasePresetConfig,
} from "../../../base/types/index.js";
import type { PropCanopySurfaceIntrinsic } from "../surface/index.js";

const RAD_PER_DEGREE = Math.PI / 180;
const DEFAULT_SCENE_LIGHT_DEG = 105;

export interface ObjectBakeContext {
  readonly layer: LayerGBuffer25D;
  readonly intrinsic: PropCanopySurfaceIntrinsic;
  readonly independentSprites: boolean;
  readonly coupling: CrossLayerCoupling;
  readonly incidentOcclusion: Float32Array;
  readonly preset: PhasePresetConfig;
  readonly windAngleDeg: number;
  readonly effWindStrength: number;
  readonly effScatter: number;
  readonly wx: number;
  readonly wy: number;
  readonly jitter: Float32Array;
  readonly useMorphology: boolean;
  readonly isBasalDrift: Uint8Array;
  readonly stageMap: Uint8Array;
  readonly continuousRank: Uint8Array;
  readonly toneMap: Uint8Array;
  readonly salt: number;
  hasTrueGroundSupport(x: number, y: number, i: number, cid: number): boolean;
}

export interface ObjectPixelToneInput {
  x: number;
  y: number;
  i: number;
  nDotL: number;
  rnk: number;
  celBandContrast: number;
  isLowerCelBand: boolean;
  belowUncovered: boolean;
  aboveUncovered: boolean;
  aboveCovered: boolean;
  belowCovered: boolean;
}

/**
 * Base class for declarative 2.5D object phase-field operators (`Prop`, `Canopy`, `WaterProp`).
 * Each concrete subclass encapsulates both arrival/deposition computation and its 5-tone pixel shading.
 */
export abstract class ObjectPhaseOperator {
  bake(ctx: ObjectBakeContext): void {
    this.computeArrival(ctx);
    this.shadeTones(ctx);
  }

  protected abstract computeArrival(ctx: ObjectBakeContext): void;

  protected abstract shadePixel(ctx: ObjectBakeContext, p: ObjectPixelToneInput): number;

  /**
   * Shared 5-tone 2.5D pixel-art cel shading loop driven by `effectiveLightAngle`
   * (custom GT override ?? auto-estimated ?? fixed overhead 105 deg), decoupled from `windAngleDeg`.
   */
  protected shadeTones(ctx: ObjectBakeContext): void {
    const { layer, intrinsic, preset, stageMap, toneMap } = ctx;
    const { width, height, foreground, normalX, normalY, normalZ } = layer;
    const { compCelRank } = intrinsic;
    const celBandContrast = preset.surface?.celBandContrast ?? 0.55;
    const lowerCelCut = 0.36 * Math.min(1.35, celBandContrast * 1.6);

    const lightDeg = layer.effectiveLightAngle ?? DEFAULT_SCENE_LIGHT_DEG;
    const lRad = lightDeg * RAD_PER_DEGREE;
    const lx = Math.cos(lRad);
    const ly = Math.sin(lRad);

    const p: ObjectPixelToneInput = {
      x: 0,
      y: 0,
      i: 0,
      nDotL: 0,
      rnk: 0,
      celBandContrast,
      isLowerCelBand: false,
      belowUncovered: false,
      aboveUncovered: false,
      aboveCovered: false,
      belowCovered: false,
    };

    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        const i = row + x;
        if (!foreground[i]) continue;

        const rnk = compCelRank[i];
        p.x = x;
        p.y = y;
        p.i = i;
        p.nDotL = normalX[i] * lx + normalY[i] * ly + normalZ[i] * 0.42;
        p.rnk = rnk;
        p.isLowerCelBand = rnk < lowerCelCut;
        p.belowUncovered =
          y + 1 < height && (!foreground[i + width] || stageMap[i + width] === 0);
        p.aboveUncovered =
          y > 0 && (!foreground[i - width] || stageMap[i - width] === 0);
        p.aboveCovered = Boolean(y > 0 && foreground[i - width] && stageMap[i - width] > 0);
        p.belowCovered = Boolean(
          y + 1 < height && foreground[i + width] && stageMap[i + width] > 0,
        );

        toneMap[i] = this.shadePixel(ctx, p);
      }
    }
  }
}
