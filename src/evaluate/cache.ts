import { UINT8_MAX } from "@xprite/lighter";
import {
  LayerRole,
  PropPhaseMode,
  type ScenePhaseBake,
} from "../base/types/index.js";
import { createParticlePool } from "../dynamics/colliding-particles.js";
import { createOklabPaletteLut } from "../palette/oklab.js";

export interface CachedFrameResources {
  readonly pool: ReturnType<typeof createParticlePool>;
  lutKey: string;
  lut: ReturnType<typeof createOklabPaletteLut> | null;
  gradedLayers: Int32Array[] | null;
}

const sceneEvalCache = new WeakMap<ScenePhaseBake, CachedFrameResources>();

export function getOrCreateFrameResources(
  scene: ScenePhaseBake,
  coolAmount: number,
  preservePalette: boolean,
  hasAnyPhase: boolean,
): CachedFrameResources {
  const { width, height, layers, preset, coupling, layeredCoupling } = scene;
  const count = width * height;
  let res = sceneEvalCache.get(scene);
  if (!res) {
    res = {
      pool: createParticlePool(
        width,
        height,
        layers.map((l) => l.zIndex),
      ),
      lutKey: "",
      lut: null,
      gradedLayers: null,
    };
    sceneEvalCache.set(scene, res);
  }

  const quantCoolInt = Math.round(coolAmount * 200);
  const quantCool = quantCoolInt / 200;
  const key = `${preset.id}|${quantCoolInt}|${preservePalette ? 1 : 0}|${hasAnyPhase ? 1 : 0}|${layeredCoupling ? 1 : 0}`;
  if (res.lutKey !== key || !res.lut || !res.gradedLayers) {
    const lut = createOklabPaletteLut(
      layers,
      preset.baseOklabShift,
      quantCool,
      preset.glowColor,
    );
    const isFoliarSenescence =
      preset.operators?.propMode === PropPhaseMode.FoliarSenescence;
    const propAmbientLut = isFoliarSenescence
      ? createOklabPaletteLut(
          layers,
          preset.baseOklabShift,
          quantCool * 0.16,
          preset.glowColor,
        )
      : lut;
    const gradedLayers = layers.map((layer) => {
      const arr = new Int32Array(count);
      const d = layer.pixels.data;
      const fg = layer.foreground;
      const pm = layer.phaseMask;
      const applyAo =
        layeredCoupling && layer.role === LayerRole.Ground && hasAnyPhase && quantCool > 0;
      const skipBaseHueShift =
        layer.role === LayerRole.Water &&
        Boolean(preset.operators?.preserveWaterBaseHue);
      const layerLut =
        isFoliarSenescence && layer.role === LayerRole.Prop ? propAmbientLut : lut;
      const contactAo = coupling.contactAo;
      for (let i = 0; i < count; i++) {
        if (!fg[i]) continue;
        const at = i * 4;
        const r = d[at];
        const g = d[at + 1];
        const b = d[at + 2];
        const maskedOut = pm !== undefined && pm[i] === 0;
        let packed =
          !hasAnyPhase || !preservePalette || skipBaseHueShift || maskedOut
            ? (r << 16) | (g << 8) | b
            : layerLut.gradeBase(r, g, b);
        if (applyAo && !maskedOut && contactAo[i] > 0) {
          const ao = 1.0 - contactAo[i] * 0.55 * quantCool;
          const ar = Math.round(((packed >>> 16) & UINT8_MAX) * ao);
          const ag = Math.round(((packed >>> 8) & UINT8_MAX) * ao);
          const ab = Math.round((packed & UINT8_MAX) * ao);
          packed = (ar << 16) | (ag << 8) | ab;
        }
        arr[i] = packed;
      }
      return arr;
    });
    res.lutKey = key;
    res.lut = lut;
    res.gradedLayers = gradedLayers;
  }
  return res;
}
