import test from "node:test";
import assert from "node:assert/strict";
import { interpolatedPoseAt, poseAt, reconstructEpisode, rewardStrength } from "./replay.js";

function episode(actions, initial = { x: 0, z: 0, heading: 1 }) {
  return { version: 1, width: 2, height: 1, wall_height: 2, eye_height: 0.5, fov_degrees: 60,
    horizontal_walls: [[true, true], [true, true]], vertical_walls: [[true, false, true]], initial, actions };
}

test("visual motion interpolates forward/backward without changing exact states", () => {
  const poses = reconstructEpisode(episode([0, 1]));
  assert.deepEqual(interpolatedPoseAt(poses, 0.25), { x: 0.25, z: 0, heading: 1, blocked: false });
  assert.deepEqual(interpolatedPoseAt(poses, 1.75), { x: 0.25, z: 0, heading: 1, blocked: false });
  for (let step = 0; step < poses.cells.length; step++) {
    assert.deepEqual(interpolatedPoseAt(poses, step), poseAt(poses, step));
  }
  assert.deepEqual(interpolatedPoseAt(poses, -1), poseAt(poses, 0));
  assert.deepEqual(interpolatedPoseAt(poses, 99), poseAt(poses, 2));
});

test("turns across heading zero rotate a quarter turn in the correct direction", () => {
  const poses = reconstructEpisode(episode([3, 2], { x: 0, z: 0, heading: 0 }));
  assert.equal(interpolatedPoseAt(poses, 0.5).heading, -0.5);
  assert.equal(interpolatedPoseAt(poses, 1.5).heading, 3.5);
  assert.deepEqual(poseAt(poses, 2), { x: 0, z: 0, heading: 0, blocked: false });
});

test("blocked actions do not introduce visual movement", () => {
  const poses = reconstructEpisode(episode([0, 0]));
  assert.deepEqual(interpolatedPoseAt(poses, 1.5), { x: 1, z: 0, heading: 1, blocked: false });
  assert.deepEqual(poseAt(poses, 2), { x: 1, z: 0, heading: 1, blocked: true });
});

test("rewards distinguish exploration, revisits, turns and blocked moves", () => {
  const poses = reconstructEpisode(episode([0, 1, 2, 0]));
  const expected = [0, 0.999, -0.001, -0.001, -0.051];
  expected.forEach((reward, step) => assert.ok(Math.abs(poses.rewards[step] - reward) < 1e-7));
  assert.equal(poses.minReward, poses.rewards[4]);
  assert.equal(poses.maxReward, poses.rewards[1]);
});

test("reward colors normalize around zero even for one-sided or zero ranges", () => {
  assert.equal(rewardStrength(0, -2, 4), 0);
  assert.equal(rewardStrength(-2, -2, 4), -1);
  assert.equal(rewardStrength(4, -2, 4), 1);
  assert.equal(rewardStrength(-0.5, -2, 4), -0.25);
  assert.equal(rewardStrength(1, -2, 4), 0.25);
  assert.equal(rewardStrength(-1, -2, 0), -0.5);
  assert.equal(rewardStrength(2, 0, 4), 0.5);
  assert.equal(rewardStrength(0, 0, 0), 0);
});
