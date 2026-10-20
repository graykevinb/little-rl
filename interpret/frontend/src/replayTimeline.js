// Index once per metadata update, not once per replay animation frame.
const timelineIndexes = new WeakMap();

export function episodeSeries(episode, poses) {
  const series = new Array(poses.cells.length);
  const visited = new Uint8Array(episode.width * episode.height);
  let episodeReturn = 0;
  let crashes = 0;
  let explored = 0;
  for (let step = 0; step < poses.cells.length; step++) {
    const cell = poses.cells[step];
    if (!visited[cell]) {
      visited[cell] = 1;
      explored++;
    }
    // Spawn has no action, even if a caller supplies a nonzero sentinel.
    const reward = step === 0 ? 0 : poses.rewards[step];
    episodeReturn += reward;
    if (step > 0) crashes += poses.collisions[step];
    series[step] = { step, reward, episode_return: episodeReturn, crashes, cells_explored: explored };
  }
  return series;
}

// Parallel members share a batch's transition interval. They are never placed
// sequentially on the training axis. Spawn-only episodes remain at batch start.
export function buildReplayTimeline(entries) {
  const batches = new Map();
  for (const episode of entries) {
    if (!Number.isSafeInteger(episode.steps) || episode.steps < 0) {
      throw new RangeError("Replay timeline episodes must have a nonnegative integer step count.");
    }
    let episodes = batches.get(episode.batch);
    if (!episodes) {
      episodes = [];
      batches.set(episode.batch, episodes);
    }
    episodes.push(episode);
  }
  const spans = Array.from(batches, ([batch, episodes]) => ({ batch, start: 0, end: 0, episodes }))
    .sort((a, b) => a.batch - b.batch);
  const totals = spans.map((span) => span.episodes.reduce((sum, episode) => sum + episode.steps, 0));
  const uniform = totals.every((total) => total === totals[0]);
  const byEpisode = new Map();
  const byMember = new Map();
  let end = 0;
  spans.forEach((span, index) => {
    span.start = uniform ? span.batch * totals[index] : end;
    span.end = span.start + totals[index];
    end = span.end;
    const members = new Map();
    // Preserve metadata order: the first listed member is the fallback.
    for (const episode of span.episodes) {
      byEpisode.set(episode.index, { span, episode });
      if (!members.has(episode.member)) members.set(episode.member, episode);
    }
    byMember.set(span, members);
  });
  timelineIndexes.set(spans, { byEpisode, byMember });
  return spans;
}

export function replayPosition(timeline, episodeIndex, localStep) {
  const entry = timelineIndexes.get(timeline)?.byEpisode.get(episodeIndex);
  if (!entry || Number.isNaN(localStep)) return null;
  const { span, episode } = entry;
  if (episode.steps === 0) return span.start;
  const progress = Math.max(0, Math.min(episode.steps, localStep)) / episode.steps;
  return span.start + progress * (span.end - span.start);
}

export function seekReplay(timeline, x, preferredMember) {
  const indexes = timelineIndexes.get(timeline);
  if (!indexes || !timeline.length || Number.isNaN(x)) return null;
  // Lower bound on end keeps exact shared boundaries in the preceding batch.
  let low = 0;
  let high = timeline.length - 1;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (timeline[middle].end < x) low = middle + 1;
    else high = middle;
  }
  const span = timeline[low];
  const episode = indexes.byMember.get(span).get(preferredMember) ?? span.episodes[0];
  if (episode.steps === 0 || span.end === span.start) return { episodeIndex: episode.index, step: 0 };
  // A gap in a uniform recording lands at the next recorded batch's spawn.
  const progress = Math.max(0, Math.min(1, (x - span.start) / (span.end - span.start)));
  return { episodeIndex: episode.index, step: Math.round(progress * episode.steps) };
}
