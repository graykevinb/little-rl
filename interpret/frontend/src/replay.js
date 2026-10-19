export const ACTION_NAMES = ["Forward", "Backward", "Turn left", "Turn right"];
export const HEADING_NAMES = ["+z", "+x", "−z", "−x"];
export const DIRECTIONS = [[0, 1], [1, 0], [0, -1], [-1, 0]];

// Step zero is the spawn; step n is the state AFTER actions[n - 1].
// Retain compact per-step state and reconstruct rewards without storing frames.
export function reconstructEpisode(episode) {
  const { width, height, horizontal_walls: horizontal, vertical_walls: vertical, initial, actions } = episode;
  if (episode.version !== 1 || !Number.isSafeInteger(width) || width < 1 ||
      !Number.isSafeInteger(height) || height < 1 || width * height > 0xffffffff ||
      !Array.isArray(actions) || !initial || !Number.isInteger(initial.x) ||
      !Number.isInteger(initial.z) || !Number.isInteger(initial.heading) ||
      initial.heading < 0 || initial.heading > 3 || initial.x < 0 || initial.x >= width ||
      initial.z < 0 || initial.z >= height) throw new Error("Invalid replay dimensions or initial pose.");
  for (const [walls, rows, columns] of [[horizontal, height + 1, width], [vertical, height, width + 1]]) {
    if (!Array.isArray(walls) || walls.length !== rows || walls.some((row) =>
      !Array.isArray(row) || row.length !== columns || row.some((wall) => typeof wall !== "boolean"))) {
      throw new Error("Invalid replay wall tables.");
    }
  }
  if (!(episode.wall_height > 0) || !Number.isFinite(episode.wall_height) ||
      !(episode.eye_height > 0) || !Number.isFinite(episode.eye_height) || episode.fov_degrees !== 60) {
    throw new Error("Invalid replay camera or wall height.");
  }
  const cells = new Uint32Array(actions.length + 1);
  const headings = new Uint8Array(actions.length + 1);
  const collisions = new Uint8Array(actions.length + 1);
  const rewards = new Float32Array(actions.length + 1);
  const visited = new Uint8Array(width * height);
  let minReward = 0, maxReward = 0;
  let { x, z, heading } = initial;
  cells[0] = z * width + x;
  headings[0] = heading;
  visited[cells[0]] = 1;
  actions.forEach((action, index) => {
    if (!Number.isInteger(action) || action < 0 || action > 3) throw new Error(`Invalid action at step ${index + 1}.`);
    if (action === 2) heading = (heading + 1) % 4;
    else if (action === 3) heading = (heading + 3) % 4;
    else {
      const direction = (heading + (action === 1 ? 2 : 0)) % 4;
      const [dx, dz] = DIRECTIONS[direction];
      const nx = x + dx, nz = z + dz;
      const wall = direction === 0 ? horizontal[z + 1][x] : direction === 1 ? vertical[z][x + 1]
        : direction === 2 ? horizontal[z][x] : vertical[z][x];
      if (nx >= 0 && nx < width && nz >= 0 && nz < height && !wall) { x = nx; z = nz; }
      else collisions[index + 1] = 1;
    }
    cells[index + 1] = z * width + x;
    headings[index + 1] = heading;
    const cell = cells[index + 1];
    const firstVisit = !visited[cell];
    visited[cell] = 1;
    rewards[index + 1] = (firstVisit ? 1 : 0) - 0.001 - (collisions[index + 1] ? 0.05 : 0);
    const reward = rewards[index + 1];
    minReward = Math.min(minReward, reward);
    maxReward = Math.max(maxReward, reward);
  });
  return { cells, headings, collisions, rewards, minReward, maxReward, width };
}

export function poseAt(poses, step) {
  const index = Math.max(0, Math.min(poses.cells.length - 1, Math.trunc(step)));
  const cell = poses.cells[index];
  return { x: cell % poses.width, z: Math.floor(cell / poses.width), heading: poses.headings[index], blocked: !!poses.collisions[index] };
}

// Visual-only sampling; exact replay states and collision flags stay discrete.
export function interpolatedPoseAt(poses, position) {
  const clamped = Math.max(0, Math.min(poses.cells.length - 1, position));
  const step = Math.floor(clamped);
  const pose = poseAt(poses, step);
  const fraction = clamped - step;
  if (!fraction) return pose;
  const next = poseAt(poses, step + 1);
  const turn = (next.heading - pose.heading + 6) % 4 - 2;
  return { ...pose, x: pose.x + (next.x - pose.x) * fraction,
    z: pose.z + (next.z - pose.z) * fraction, heading: pose.heading + turn * fraction };
}

// Zero stays neutral; normalize positive and negative rewards independently.
export function rewardStrength(reward, minReward, maxReward) {
  if (reward > 0 && maxReward > 0) return Math.min(1, reward / maxReward);
  if (reward < 0 && minReward < 0) return -Math.min(1, reward / minReward);
  return 0;
}
