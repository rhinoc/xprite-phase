import { PhasePresetId, type PhasePresetConfig } from "../base/types/index.js";
import { TRANSFORMATION_PRESETS } from "./transformation.js";
import { WEATHER_PRESETS } from "./weather.js";

export const PHASE_PRESETS: Readonly<Record<PhasePresetId, PhasePresetConfig>> = {
  ...WEATHER_PRESETS,
  ...TRANSFORMATION_PRESETS,
};

export function resolvePhasePreset(
  preset?: PhasePresetId | PhasePresetConfig,
): PhasePresetConfig {
  if (!preset) return PHASE_PRESETS[PhasePresetId.WinterSnow];
  if (typeof preset === "string") {
    const found = PHASE_PRESETS[preset];
    if (!found) throw new RangeError(`Unknown PhasePresetId: ${preset}`);
    return found;
  }
  return preset;
}
