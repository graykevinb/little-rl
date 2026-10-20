// Rewards belong to the post-action cell. Visits count entries, including spawn;
// turns and blocked moves add reward samples but do not count as new visits.
export function createTileRewardStats(poses, height) {
  const size = poses.width * height;
  const totals = new Float64Array(size), averages = new Float64Array(size);
  const samples = new Uint32Array(size), crashes = new Uint32Array(size), visits = new Uint32Array(size);
  visits[poses.cells[0]] = 1;
  let step = 0;
  const apply = (index, sign) => {
    const cell = poses.cells[index];
    samples[cell] += sign;
    totals[cell] += sign * poses.rewards[index];
    crashes[cell] += sign * poses.collisions[index];
    if (cell !== poses.cells[index - 1]) visits[cell] += sign;
    // Clear empty sums exactly when rewinding, rather than leaving numerical dust.
    if (!samples[cell]) totals[cell] = 0;
    averages[cell] = samples[cell] ? totals[cell] / samples[cell] : 0;
  };
  return {
    totals, averages, samples, crashes, visits,
    get step() { return step; },
    seek(position) {
      const next = Math.max(0, Math.min(poses.cells.length - 1, Math.trunc(position)));
      if (next === step) return false;
      while (step < next) apply(++step, 1);
      while (step > next) apply(step--, -1);
      return true;
    },
  };
}
