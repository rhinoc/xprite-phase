import { PropPhaseMode } from "../../../base/types/index.js";
import { AeolianDriftOperator } from "./aeolian-drift.js";
import type { ObjectPhaseOperator } from "./base.js";
import { EpiphyticMossOperator } from "./epiphytic-moss.js";
import { FoliarSenescenceOperator } from "./foliar-senescence.js";
import { FresnelWetSheenOperator } from "./fresnel-wet-sheen.js";
import { TopBlanketOperator } from "./top-blanket.js";
import { UpwardPetrifyOperator, UpwardPyrolysisOperator } from "./wavefront.js";

export {
  ObjectPhaseOperator,
  type ObjectBakeContext,
  type ObjectPixelToneInput,
} from "./base.js";

const OBJECT_OPERATORS: Readonly<Record<PropPhaseMode, ObjectPhaseOperator>> = {
  [PropPhaseMode.TopBlanket]: new TopBlanketOperator(),
  [PropPhaseMode.AeolianDrift]: new AeolianDriftOperator(),
  [PropPhaseMode.FoliarSenescence]: new FoliarSenescenceOperator(),
  [PropPhaseMode.FresnelWetSheen]: new FresnelWetSheenOperator(),
  [PropPhaseMode.EpiphyticMoss]: new EpiphyticMossOperator(),
  [PropPhaseMode.UpwardPetrify]: new UpwardPetrifyOperator(),
  [PropPhaseMode.UpwardPyrolysis]: new UpwardPyrolysisOperator(),
};

export function resolveObjectOperator(mode: PropPhaseMode): ObjectPhaseOperator {
  return OBJECT_OPERATORS[mode];
}
