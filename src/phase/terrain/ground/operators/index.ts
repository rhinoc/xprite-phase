import { GroundPhaseMode } from "../../../../base/types/index.js";
import { AeolianSandOperator } from "./aeolian-sand.js";
import type { GroundPhaseOperator } from "./base.js";
import { BryophyteCarpetOperator } from "./bryophyte-carpet.js";
import { CryoBlanketOperator } from "./cryo-blanket.js";
import { FoliarLitterOperator } from "./foliar-litter.js";
import { PorousWetFilmOperator } from "./porous-wet-film.js";
import { TephraCalderaOperator } from "./tephra-caldera.js";
import { GeodesicWavefrontOperator, PyrolysisWavefrontOperator } from "./wavefront.js";

export { GroundPhaseOperator, type GroundPixelContext } from "./base.js";

const GROUND_OPERATORS: Readonly<Record<GroundPhaseMode, GroundPhaseOperator>> = {
  [GroundPhaseMode.CryoBlanket]: new CryoBlanketOperator(),
  [GroundPhaseMode.FoliarLitter]: new FoliarLitterOperator(),
  [GroundPhaseMode.PorousWetFilm]: new PorousWetFilmOperator(),
  [GroundPhaseMode.BryophyteCarpet]: new BryophyteCarpetOperator(),
  [GroundPhaseMode.AeolianSand]: new AeolianSandOperator(),
  [GroundPhaseMode.TephraCaldera]: new TephraCalderaOperator(),
  [GroundPhaseMode.GeodesicWavefront]: new GeodesicWavefrontOperator(),
  [GroundPhaseMode.PyrolysisWavefront]: new PyrolysisWavefrontOperator(),
};

export function resolveGroundOperator(mode: GroundPhaseMode): GroundPhaseOperator {
  return GROUND_OPERATORS[mode];
}
