import test from "node:test";
import assert from "node:assert/strict";
import { clampChartStep, interpolateMetric } from "./metricChartMath.js";

test("cursor interpolates measured coordinates, including a long segment and both endpoints", () => {
  const points = [{ x: 120, y: -4 }, { x: 10120, y: 16 }, { x: 12120, y: 10 }];
  assert.equal(interpolateMetric(points, 120), -4);
  assert.equal(interpolateMetric(points, 2620), 1);
  assert.equal(interpolateMetric(points, 11120), 13);
  assert.equal(interpolateMetric(points, 12120), 10);
  assert.equal(interpolateMetric(points, 119), null);
  assert.equal(interpolateMetric(points, 12121), null);
});

test("gaps remain gaps and finite endpoints beside gaps remain measurable", () => {
  const points = [{ x: 0, y: 2 }, { x: 4, y: null }, { x: 8, y: 10 }, { x: 12, y: 6 }];
  for (const step of [1, 4, 7]) assert.equal(interpolateMetric(points, step), null);
  assert.equal(interpolateMetric(points, 0), 2);
  assert.equal(interpolateMetric(points, 8), 10);
  assert.equal(interpolateMetric(points, 10), 8);
  assert.equal(interpolateMetric([], 0), null);
  assert.equal(interpolateMetric([{ x: 3, y: 5 }], 3), 5);
  assert.equal(interpolateMetric([{ x: 3, y: 5 }], 4), null);
  assert.equal(interpolateMetric(points, NaN), null);
});

test("scrubbing clamps to the actual axis extent, not zero or the sample count", () => {
  assert.equal(clampChartStep(-500, 100, 1200), 100);
  assert.equal(clampChartStep(5000, 100, 1200), 1200);
  assert.equal(clampChartStep(677.5, 100, 1200), 677.5);
});
