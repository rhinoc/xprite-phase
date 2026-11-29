import type {
  CrossLayerCoupling,
  LayerGBuffer25D,
  PhasePresetConfig,
} from "../../base/types/index.js";

const RAD_PER_DEGREE = Math.PI / 180;

/**
 * Evaluate the Universal Geometric Affinity G(x, y) for each foreground pixel of a layer:
 * G(x, y) = w_N (N . omega) + w_kappa * kappa(x, y) + w_C * C(x, y) + w_D * f(D(x, y)) + w_E * (1 - Shelter(x, y))
 * Higher affinity means the phase arrives earlier (Stage 1).
 */
export function evaluateGeometricAffinity(
  layer: LayerGBuffer25D,
  coupling: CrossLayerCoupling,
  preset: PhasePresetConfig,
  windAngleDeg: number,
): Float32Array {
  const { width, height, foreground } = layer;
  const count = width * height;
  const out = new Float32Array(count).fill(-999);

  const rad = windAngleDeg * RAD_PER_DEGREE;
  const wx = Math.cos(rad);
  const wy = Math.sin(rad); // +Y is UP in normal space
  const weights = preset.affinity;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    const normY = (height - y) / Math.max(1, height);
    for (let x = 0; x < width; x++) {
      const i = row + x;
      if (!foreground[i]) continue;

      const windDot = layer.normalX[i] * wx + layer.normalY[i] * wy;
      const normalAlign = Math.max(-0.5, 0.65 * layer.normalY[i] + 0.35 * windDot);
      const curv = layer.curvature[i];
      const cav = layer.cavity[i];
      const exposure = 1.0 - coupling.shelter[i];
      const cluster = layer.clusters[layer.labels[i]];
      const clusterBottom = cluster
        ? (y - cluster.minY) / Math.max(1, cluster.spanY)
        : 1.0 - normY;

      // Boundary distance term combines normalized vertical ledge proximity and cluster base proximity
      const distTerm =
        weights.boundaryDistance >= 0
          ? 1.0 - Math.min(1.0, layer.ledgeRows[i] / Math.max(1.0, layer.maxCapDepth[i]))
          : clusterBottom;

      out[i] =
        weights.normalAlignment * normalAlign +
        weights.curvature * curv +
        weights.cavity * cav +
        Math.abs(weights.boundaryDistance) * distTerm +
        weights.exposure * exposure;
    }
  }

  return out;
}
