const QUANTILE_BINS = 2048;
const histBuf = new Int32Array(QUANTILE_BINS);
const offsetBuf = new Int32Array(QUANTILE_BINS);

/**
 * O(N) Zero-Allocation Quantile Stage & Continuous Rank Assignment:
 * Maps each eligible pixel (`eligibleMask[i] === 1`) with continuous suitability `scoreMap[i]`
 * to its deterministic quantile `q in [0, 1]` using a 2048-bin counting histogram,
 * breaking ties deterministically in ascending pixel index order `i = 0..count - 1`.
 */
export function assignQuantileStages(
  count: number,
  eligibleMask: Uint8Array,
  scoreMap: Float32Array,
  stageMap: Uint8Array,
  continuousRank: Uint8Array,
  stage1Quota: number,
  stage2Quota: number,
  maxContinuousRank: number,
): void {
  let eligibleCount = 0;
  let minScore = Infinity;
  let maxScore = -Infinity;

  for (let i = 0; i < count; i++) {
    if (!eligibleMask[i]) continue;
    eligibleCount++;
    const s = scoreMap[i];
    if (s < minScore) minScore = s;
    if (s > maxScore) maxScore = s;
  }

  if (eligibleCount === 0) return;

  const denom = Math.max(1, eligibleCount - 1);
  const span = maxScore - minScore;

  if (span <= 1e-9) {
    let rank = 0;
    for (let i = 0; i < count; i++) {
      if (!eligibleMask[i]) continue;
      const q = rank++ / denom;
      stageMap[i] = q < stage1Quota ? 1 : q < stage2Quota ? 2 : 3;
      continuousRank[i] = Math.max(1, Math.min(254, Math.round(q * maxContinuousRank)));
    }
    return;
  }

  histBuf.fill(0);
  const scale = (QUANTILE_BINS - 1) / span;

  for (let i = 0; i < count; i++) {
    if (!eligibleMask[i]) continue;
    let b = ((scoreMap[i] - minScore) * scale) | 0;
    if (b < 0) b = 0;
    else if (b >= QUANTILE_BINS) b = QUANTILE_BINS - 1;
    histBuf[b]++;
  }

  let running = 0;
  for (let b = 0; b < QUANTILE_BINS; b++) {
    offsetBuf[b] = running;
    running += histBuf[b];
  }

  for (let i = 0; i < count; i++) {
    if (!eligibleMask[i]) continue;
    let b = ((scoreMap[i] - minScore) * scale) | 0;
    if (b < 0) b = 0;
    else if (b >= QUANTILE_BINS) b = QUANTILE_BINS - 1;
    const r = offsetBuf[b]++;
    const q = r / denom;
    stageMap[i] = q < stage1Quota ? 1 : q < stage2Quota ? 2 : 3;
    continuousRank[i] = Math.max(1, Math.min(254, Math.round(q * maxContinuousRank)));
  }
}
