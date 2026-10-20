import test from "node:test";
import assert from "node:assert/strict";
import { reconstructEpisode } from "./replay.js";
import { buildReplayTimeline, episodeSeries, replayPosition, seekReplay } from "./replayTimeline.js";

function episode(actions) {
  return { version: 1, width: 2, height: 1, wall_height: 2, eye_height: 0.5, fov_degrees: 60,
    horizontal_walls: [[true, true], [true, true]], vertical_walls: [[true, false, true]],
    initial: { x: 0, z: 0, heading: 1 }, actions };
}

function entry(index, batch, member, steps) {
  return { index, batch, member, steps, width: 2, height: 1 };
}

test("episode metrics follow reconstructed rewards, revisits, turns and collisions exactly", () => {
  const recording = episode([0, 0, 1, 2, 0, 3, 0]);
  const poses = reconstructEpisode(recording);
  const series = episodeSeries(recording, poses);
  assert.deepEqual(series[0], { step: 0, reward: 0, episode_return: 0, crashes: 0, cells_explored: 1 });
  assert.deepEqual(series.map((point) => point.cells_explored), [1, 2, 2, 2, 2, 2, 2, 2]);
  assert.deepEqual(series.map((point) => point.crashes), [0, 0, 1, 1, 1, 2, 2, 2]);
  assert.deepEqual(series.map((point) => point.reward), Array.from(poses.rewards));
  let accumulated = 0;
  series.forEach((point, step) => {
    accumulated += poses.rewards[step];
    assert.equal(point.step, step);
    assert.equal(point.episode_return, accumulated);
  });
  assert.ok(Math.abs(series.at(-1).episode_return - 0.893) < 1e-6);
});

test("spawn-only series still includes the initial explored cell", () => {
  const recording = episode([]);
  assert.deepEqual(episodeSeries(recording, reconstructEpisode(recording)), [
    { step: 0, reward: 0, episode_return: 0, crashes: 0, cells_explored: 1 },
  ]);
});

test("parallel member progress shares the batch interval without double-counting transitions", () => {
  const entries = [entry(0, 0, 0, 4), entry(1, 0, 1, 8), entry(2, 1, 0, 6), entry(3, 1, 1, 6)];
  const timeline = buildReplayTimeline(entries);
  assert.deepEqual(timeline.map(({ batch, start, end }) => ({ batch, start, end })), [
    { batch: 0, start: 0, end: 12 }, { batch: 1, start: 12, end: 24 },
  ]);
  assert.equal(replayPosition(timeline, 0, 2), 6);
  assert.equal(replayPosition(timeline, 1, 4), 6);
  assert.equal(replayPosition(timeline, 1, 2.5), 3.75);
  assert.equal(replayPosition(timeline, 0, 4), 12);
  assert.equal(replayPosition(timeline, 1, 8), 12);
  assert.deepEqual(seekReplay(timeline, 6, 0), { episodeIndex: 0, step: 2 });
  assert.deepEqual(seekReplay(timeline, 6, 1), { episodeIndex: 1, step: 4 });
  assert.equal(timeline.at(-1).end, entries.reduce((sum, item) => sum + item.steps, 0));
});

test("ragged batches use cumulative recorded transitions and retain preferred members where present", () => {
  const entries = [entry(3, 7, 4, 8), entry(4, 7, 0, 4), entry(2, 5, 4, 6),
    entry(0, 2, 0, 4), entry(1, 2, 4, 6)];
  const timeline = buildReplayTimeline(entries);
  assert.deepEqual(timeline.map(({ batch, start, end }) => ({ batch, start, end })), [
    { batch: 2, start: 0, end: 10 }, { batch: 5, start: 10, end: 16 }, { batch: 7, start: 16, end: 28 },
  ]);
  assert.deepEqual(seekReplay(timeline, 5, 4), { episodeIndex: 1, step: 3 });
  assert.deepEqual(seekReplay(timeline, 13, 4), { episodeIndex: 2, step: 3 });
  assert.deepEqual(seekReplay(timeline, 13, 0), { episodeIndex: 2, step: 3 });
  assert.deepEqual(seekReplay(timeline, 22, 0), { episodeIndex: 4, step: 2 });
  assert.deepEqual(seekReplay(timeline, 22, 99), { episodeIndex: 3, step: 4 });
  assert.deepEqual(seekReplay(timeline, 22), { episodeIndex: 3, step: 4 });
  assert.equal(replayPosition(timeline, 2, 3), 13);
  assert.equal(replayPosition(timeline, 3, 4), 22);
  assert.equal(replayPosition(timeline, 4, 2), 22);
});

test("exact boundaries remain at prior batch ends and out-of-range positions clamp", () => {
  const timeline = buildReplayTimeline([entry(0, 0, 0, 4), entry(1, 1, 0, 4)]);
  assert.deepEqual(seekReplay(timeline, 0, 0), { episodeIndex: 0, step: 0 });
  assert.deepEqual(seekReplay(timeline, 4, 0), { episodeIndex: 0, step: 4 });
  assert.deepEqual(seekReplay(timeline, 4.001, 0), { episodeIndex: 1, step: 0 });
  assert.deepEqual(seekReplay(timeline, 8, 0), { episodeIndex: 1, step: 4 });
  assert.deepEqual(seekReplay(timeline, -Infinity, 0), { episodeIndex: 0, step: 0 });
  assert.deepEqual(seekReplay(timeline, Infinity, 0), { episodeIndex: 1, step: 4 });
  assert.equal(replayPosition(timeline, 0, -100), 0);
  assert.equal(replayPosition(timeline, 0, 100), 4);
  assert.equal(replayPosition(timeline, 1, Infinity), 8);
  assert.deepEqual(seekReplay(timeline, 2.6, 0), { episodeIndex: 0, step: 3 });
});

test("uniform batch totals preserve inferable training offsets and missing batch gaps", () => {
  const timeline = buildReplayTimeline([entry(2, 4, 9, 10), entry(0, 2, 0, 4), entry(1, 2, 9, 6)]);
  assert.deepEqual(timeline.map(({ batch, start, end }) => ({ batch, start, end })), [
    { batch: 2, start: 20, end: 30 }, { batch: 4, start: 40, end: 50 },
  ]);
  assert.deepEqual(seekReplay(timeline, 0, 0), { episodeIndex: 0, step: 0 });
  assert.deepEqual(seekReplay(timeline, 30, 9), { episodeIndex: 1, step: 6 });
  assert.deepEqual(seekReplay(timeline, 35, 9), { episodeIndex: 2, step: 0 });
  assert.deepEqual(seekReplay(timeline, 40, 9), { episodeIndex: 2, step: 0 });
  assert.equal(replayPosition(timeline, 2, 5), 45);
});

test("missing episodes and empty timelines have no position or seek result", () => {
  const timeline = buildReplayTimeline([]);
  assert.deepEqual(timeline, []);
  assert.equal(replayPosition(timeline, 0, 0), null);
  assert.equal(seekReplay(timeline, 0, 0), null);
  const populated = buildReplayTimeline([entry(0, 0, 0, 2)]);
  assert.equal(replayPosition(populated, 99, 0), null);
  assert.equal(replayPosition(populated, 0, NaN), null);
  assert.equal(seekReplay(populated, NaN, 0), null);
});

test("negative and invalid episode lengths are rejected", () => {
  for (const steps of [-1, 1.5, Infinity, NaN]) {
    assert.throws(() => buildReplayTimeline([entry(0, 0, 0, steps)]), RangeError);
  }
});

test("spawn-only episodes map globally without division by zero", () => {
  const recording = episode([]);
  const poses = reconstructEpisode(recording);
  const timeline = buildReplayTimeline([entry(0, 3, 0, recording.actions.length)]);
  assert.equal(episodeSeries(recording, poses).length, 1);
  assert.deepEqual(timeline.map(({ start, end }) => ({ start, end })), [{ start: 0, end: 0 }]);
  for (const position of [-Infinity, 0, 1, Infinity]) {
    assert.equal(replayPosition(timeline, 0, position), 0);
    assert.deepEqual(seekReplay(timeline, position, 0), { episodeIndex: 0, step: 0 });
  }
});

test("zero-step members and zero-total batches preserve deterministic shared boundaries", () => {
  const timeline = buildReplayTimeline([
    entry(0, 0, 0, 0), entry(1, 0, 1, 4),
    entry(2, 1, 0, 0), entry(3, 2, 0, 4),
  ]);
  assert.deepEqual(timeline.map(({ start, end }) => ({ start, end })), [
    { start: 0, end: 4 }, { start: 4, end: 4 }, { start: 4, end: 8 },
  ]);
  assert.equal(replayPosition(timeline, 0, 100), 0);
  assert.equal(replayPosition(timeline, 2, 0), 4);
  assert.deepEqual(seekReplay(timeline, 2, 0), { episodeIndex: 0, step: 0 });
  assert.deepEqual(seekReplay(timeline, 4, 1), { episodeIndex: 1, step: 4 });
  assert.deepEqual(seekReplay(timeline, 4.001, 0), { episodeIndex: 3, step: 0 });
  const leading = buildReplayTimeline([entry(0, 0, 0, 0), entry(1, 1, 0, 4)]);
  assert.deepEqual(seekReplay(leading, 0, 0), { episodeIndex: 0, step: 0 });
  assert.deepEqual(seekReplay(leading, 0.001, 0), { episodeIndex: 1, step: 0 });
});
