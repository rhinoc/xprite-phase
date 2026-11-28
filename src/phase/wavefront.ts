/**
 * Shared 2D spatial wavefront arrival-time (`tau`) evaluators for `GeodesicWavefront` / `UpwardPetrify`
 * and `PyrolysisWavefront` / `UpwardPyrolysis`, keeping ground, water, and prop fronts strictly synchronized.
 */

export interface GeodesicWavefrontParams {
  readonly normX: number;
  readonly normY: number;
  readonly wx: number;
  readonly wy: number;
  readonly distScale: number;
  readonly baseOffset: number;
  readonly distWeight: number;
  readonly extraTerm: number;
  readonly minTau: number;
  readonly maxTau: number;
}

export function evaluateGeodesicWavefrontTau(params: GeodesicWavefrontParams): {
  tau: number;
  angle: number;
} {
  const originX = 0.16 * params.wx;
  const originY = -0.16 * params.wy;
  const dx = params.normX - originX;
  const dy = params.normY - originY;
  const distNorm = Math.hypot(dx, dy) / params.distScale;
  const angle = Math.atan2(dy, dx);
  const raw = params.baseOffset + params.distWeight * distNorm + params.extraTerm;
  return {
    tau: Math.max(params.minTau, Math.min(params.maxTau, raw)),
    angle,
  };
}

export interface PyrolysisWavefrontParams {
  readonly normX: number;
  readonly normY: number;
  readonly wx: number;
  readonly wy: number;
  readonly extraTerm: number;
  readonly minTau: number;
  readonly maxTau: number;
}

export function evaluatePyrolysisWavefrontBasis(
  normX: number,
  normY: number,
  wx: number,
  wy: number,
): { alongSweep: number; crossSweep: number; rawSweep: number } {
  // Screen wind propagation direction: at windAngle=135 deg, (-wx, wy) = (+0.707, +0.707) sweeps top-left -> bottom-right.
  const dirX = -wx;
  const dirY = wy;
  const alongSweep = normX * dirX + normY * dirY + 0.5;
  const crossSweep = -normX * dirY + normY * dirX;
  const rawSweep = Math.max(0, Math.min(1, (alongSweep + 0.21) / 1.42));
  return { alongSweep, crossSweep, rawSweep };
}

export function evaluatePyrolysisWavefrontTau(params: PyrolysisWavefrontParams): number {
  const { rawSweep } = evaluatePyrolysisWavefrontBasis(
    params.normX,
    params.normY,
    params.wx,
    params.wy,
  );
  const raw = 0.04 + 0.64 * rawSweep + params.extraTerm;
  return Math.max(params.minTau, Math.min(params.maxTau, raw));
}
