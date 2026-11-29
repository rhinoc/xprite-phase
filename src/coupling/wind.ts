const RAD_PER_DEGREE = Math.PI / 180;

export const DEFAULT_WIND_STRENGTH = 0.35;
export const DEFAULT_WIND_SCATTER = 0.68;

/**
 * Resolve the unified dimensionless horizontal-to-vertical incoming precipitation slope (`dx / dy`)
 * from meteorological incoming azimuth (`windAngleDeg`: 0 = from right, 90 = vertical, 135 = from top-left)
 * and dimensionless `windStrength` in [0, 1] (`0` = strict calm vertical fall).
 */
export function resolveIncidentSnowSlope(
  windAngleDeg: number,
  windStrength = DEFAULT_WIND_STRENGTH,
): number {
  const w = Math.max(
    0,
    Math.min(1, Number.isFinite(windStrength) ? windStrength : DEFAULT_WIND_STRENGTH),
  );
  const cosW = Math.cos(windAngleDeg * RAD_PER_DEGREE);
  if (w <= 1e-4 || Math.abs(cosW) <= 1e-5) return 0;
  return 1.05 * w * cosW;
}
