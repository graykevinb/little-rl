// Points stay in measured order, including null samples that mark genuine gaps.
export function interpolateMetric(points, step) {
  if (!Number.isFinite(step) || !points.length || step < points[0].x || step > points.at(-1).x) return null;
  let lo = 0;
  let hi = points.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (points[mid].x < step) lo = mid + 1;
    else hi = mid;
  }
  const right = points[lo];
  if (right?.x === step) return Number.isFinite(right.y) ? right.y : null;
  const left = points[lo - 1];
  if (!left || !right || !Number.isFinite(left.y) || !Number.isFinite(right.y)) return null;
  return left.y + (right.y - left.y) * (step - left.x) / (right.x - left.x);
}

export function clampChartStep(value, min, max) {
  return Math.max(min, Math.min(max, value));
}
