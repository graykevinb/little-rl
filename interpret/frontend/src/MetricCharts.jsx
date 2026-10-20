import { useEffect, useMemo, useRef } from "react";
import { Line } from "react-chartjs-2";
import {
  Chart as ChartJS, Decimation, Filler, LinearScale, LineElement, PointElement, Tooltip,
} from "chart.js";
import { color as parseColor } from "chart.js/helpers";
import { clampChartStep, interpolateMetric } from "./metricChartMath.js";

ChartJS.register(LinearScale, PointElement, LineElement, Tooltip, Filler, Decimation);

export const METRICS = [
  { field: "loss", label: "loss", color: "#e0a23a", digits: 5 },
  { field: "reward", label: "reward", color: "#7dce6a", digits: 3 },
  { field: "steps_per_second", label: "steps/s", color: "#7eb6d6", digits: 1 },
  { field: "cells_explored", label: "exploration", color: "#6ec8b8", digits: 2, yTitle: "cells explored" },
];

export function format(value, digits) {
  if (value == null || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function verticalFill(ctx, area, color) {
  const gradient = ctx.createLinearGradient(0, area.top, 0, area.bottom);
  gradient.addColorStop(0, parseColor(color).alpha(0.4).rgbString());
  gradient.addColorStop(1, parseColor(color).alpha(0).rgbString());
  return gradient;
}

// This local plugin is stable for the lifetime of the React chart. Replaying only
// redraws: it does not replace Chart.js datasets or rerun dataset decimation.
function replayCursorPlugin(state) {
  let styles = null;
  let texture = null;
  return {
    id: "replayCursor",
    beforeDatasetsDraw(chart) {
      const { cursorStep, color } = state.current;
      const area = chart.chartArea;
      const line = chart.getDatasetMeta(0).dataset;
      if (!area || !line) return;
      const active = Number.isFinite(cursorStep);
      const split = active ? clampChartStep(chart.scales.x.getPixelForValue(cursorStep), area.left, area.right) : null;
      const key = [chart.width, chart.height, area.left, area.right, area.top, area.bottom, split, color].join(":");
      if (styles?.key !== key) {
        let border = color;
        let fill = verticalFill(chart.ctx, area, color);
        if (active) {
          // Split within segments: keep played history clear and dim the future.
          border = chart.ctx.createLinearGradient(area.left, 0, area.right, 0);
          const ratio = area.right === area.left ? 0 : (split - area.left) / (area.right - area.left);
          const future = parseColor(color).alpha(0.35).rgbString();
          border.addColorStop(0, color);
          border.addColorStop(ratio, color);
          border.addColorStop(ratio, future);
          border.addColorStop(1, future);
          texture ||= chart.canvas.ownerDocument.createElement("canvas");
          if (texture.width !== Math.ceil(chart.width)) texture.width = Math.ceil(chart.width);
          if (texture.height !== Math.ceil(chart.height)) texture.height = Math.ceil(chart.height);
          const ctx = texture.getContext("2d");
          ctx.clearRect(0, 0, texture.width, texture.height);
          ctx.fillStyle = verticalFill(ctx, area, color);
          ctx.globalAlpha = 1;
          ctx.fillRect(area.left, area.top, split - area.left, area.bottom - area.top);
          ctx.globalAlpha = 0.35;
          ctx.fillRect(split, area.top, area.right - split, area.bottom - area.top);
          fill = chart.ctx.createPattern(texture, "no-repeat");
        }
        styles = { key, border, fill };
      }
      // Filler reads these line options in its later beforeDatasetDraw hook.
      line.options.borderColor = styles.border;
      line.options.backgroundColor = styles.fill;
    },
    afterDraw(chart) {
      const { cursorStep, color, points } = state.current;
      const area = chart.chartArea;
      if (!area || !Number.isFinite(cursorStep)) return;
      const x = chart.scales.x.getPixelForValue(cursorStep);
      if (x < area.left || x > area.right) return;
      const { ctx } = chart;
      ctx.save();
      ctx.strokeStyle = "#dfe8d4";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, area.top);
      ctx.lineTo(x, area.bottom);
      ctx.stroke();
      const value = interpolateMetric(points, cursorStep);
      // If no measured value exists here, the bottom-axis marker identifies
      // replay progress without inventing or extrapolating a metric value.
      const y = value === null ? area.bottom : chart.scales.y.getPixelForValue(value);
      // Draw after the dataset clip is removed: endpoint dots are not halved.
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#f3f6ed";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
    },
  };
}

export function MetricChart({ metric, series, cursorStep = null, onSeek, domain, xLabel = "steps", stepSize = 1 }) {
  const chartRef = useRef(null);
  const drag = useRef(null);
  const { field, label, color, digits, yTitle } = metric;
  const replay = Number.isFinite(cursorStep);
  const points = useMemo(() => series
    .filter((point) => Number.isFinite(point.step))
    .map((point) => ({ x: point.step, y: Number.isFinite(point[field]) ? point[field] : null })), [series, field]);
  const hasData = useMemo(() => points.some((point) => point.y !== null), [points]);
  const hasGaps = useMemo(() => points.some((point) => point.y === null), [points]);
  const state = useRef(null);
  state.current = { cursorStep, color, points, onSeek, stepSize };
  const plugins = useMemo(() => [replayCursorPlugin(state)], []);
  const data = useMemo(() => ({
    datasets: [{
      label,
      data: points,
      borderColor: color,
      borderWidth: 1.6,
      pointRadius: series.length > 80 ? 0 : 2.5,
      pointHoverRadius: 4,
      tension: replay ? 0 : 0.12,
      spanGaps: false,
      fill: true,
      backgroundColor: (context) => context.chart.chartArea
        ? verticalFill(context.chart.ctx, context.chart.chartArea, color) : "transparent",
    }],
  }), [points, label, color, series.length, replay]);
  const domainMin = domain?.[0];
  const domainMax = domain?.[1];
  const options = useMemo(() => ({
    animation: false,
    parsing: false,
    responsive: true,
    maintainAspectRatio: false,
    normalized: true,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false },
      // LTTB can discard nulls and bridge missing measurements. Keep gaps intact.
      decimation: { enabled: !hasGaps, algorithm: "lttb", samples: 400 },
      tooltip: {
        callbacks: {
          title: (items) => `${xLabel} ${items[0]?.parsed.x ?? ""}`,
          label: (item) => `${label}  ${format(item.parsed.y, digits)}`,
        },
      },
    },
    scales: {
      x: {
        type: "linear",
        min: domainMin,
        max: domainMax,
        title: { display: true, text: xLabel, color: "#8d9786" },
        ticks: { color: "#8d9786", maxTicksLimit: 8 },
        grid: { color: "#2a312633" },
      },
      y: {
        title: yTitle ? { display: true, text: yTitle, color: "#8d9786" } : undefined,
        ticks: { color: "#8d9786", maxTicksLimit: 6 },
        grid: { color: "#2a312655" },
      },
    },
  }), [label, digits, yTitle, xLabel, domainMin, domainMax, hasGaps]);

  useEffect(() => { chartRef.current?.draw(); }, [cursorStep]);

  function seekPointer(event) {
    const chart = chartRef.current;
    if (!chart || !state.current.onSeek) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (!rect.width) return;
    const pixel = (event.clientX - rect.left) * chart.width / rect.width;
    const scale = chart.scales.x;
    const value = clampChartStep(scale.getValueForPixel(pixel), scale.min, scale.max);
    if (drag.current?.value === value) return;
    if (drag.current) drag.current.value = value;
    state.current.onSeek(value);
  }

  function releasePointer(event) {
    if (drag.current?.id !== event.pointerId) return;
    drag.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
  }

  return (
    <article className="chart-card" data-metric={field}>
      <div className="chart-head">
        <strong style={{ color }}>{label}</strong>
        <small>{xLabel}</small>
      </div>
      <div className="chart-box">
        {hasData ? <Line
          ref={chartRef}
          data={data}
          options={options}
          plugins={plugins}
          data-metric={field}
          role="img"
          aria-label={`${label} by ${xLabel}${onSeek ? ". Drag to seek replay; use arrow keys to adjust." : ""}`}
          tabIndex={onSeek ? 0 : undefined}
          style={onSeek ? { touchAction: "none", cursor: "crosshair" } : undefined}
          onPointerDown={(event) => {
            if (!state.current.onSeek || !event.isPrimary || event.button !== 0) return;
            event.preventDefault();
            event.currentTarget.focus();
            drag.current = { id: event.pointerId, value: null };
            event.currentTarget.setPointerCapture(event.pointerId);
            seekPointer(event);
          }}
          onPointerMove={(event) => {
            if (drag.current?.id !== event.pointerId) return;
            event.preventDefault();
            seekPointer(event);
          }}
          onPointerUp={(event) => {
            if (drag.current?.id === event.pointerId) seekPointer(event);
            releasePointer(event);
          }}
          onPointerCancel={releasePointer}
          onLostPointerCapture={(event) => {
            if (drag.current?.id === event.pointerId) drag.current = null;
          }}
          onKeyDown={(event) => {
            const chart = chartRef.current;
            if (!state.current.onSeek || !chart || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
            event.preventDefault();
            const { min, max } = chart.scales.x;
            const current = Number.isFinite(state.current.cursorStep) ? state.current.cursorStep : min;
            const delta = state.current.stepSize * (event.shiftKey ? 10 : 1);
            const value = event.key === "Home" ? min : event.key === "End" ? max
              : current + (event.key === "ArrowLeft" ? -delta : delta);
            state.current.onSeek(clampChartStep(value, min, max));
          }}
        /> : <p className="muted">No {label} data in this run.</p>}
      </div>
    </article>
  );
}

export function CrashChart({ series }) {
  const points = useMemo(
    () => series.filter((point) => Number.isFinite(point.crashes) && Number.isFinite(point.cells_explored)),
    [series],
  );
  const data = useMemo(() => ({
    datasets: [{
      label: "total crashes",
      data: points.map((point) => ({ x: point.cells_explored, y: point.crashes })),
      borderColor: "#e07a5f",
      backgroundColor: "#e07a5f",
      pointRadius: 4,
      pointHoverRadius: 6,
      showLine: false,
    }],
  }), [points]);
  const options = useMemo(() => ({
    animation: false,
    parsing: false,
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "nearest", intersect: false },
    plugins: {
      legend: { display: false },
      decimation: { enabled: false },
      tooltip: {
        callbacks: {
          title: (items) => `${format(items[0]?.parsed.x, 2)} cells explored`,
          label: (item) => `total crashes  ${format(item.parsed.y, 0)}`,
        },
      },
    },
    scales: {
      x: {
        type: "linear",
        title: { display: true, text: "cells explored", color: "#8d9786" },
        ticks: { color: "#8d9786", maxTicksLimit: 8 },
        grid: { color: "#2a312633" },
      },
      y: {
        title: { display: true, text: "total crashes", color: "#8d9786" },
        ticks: { color: "#8d9786", maxTicksLimit: 6 },
        grid: { color: "#2a312655" },
        beginAtZero: true,
      },
    },
  }), []);
  return (
    <article className="chart-card" data-metric="crashes-vs-exploration">
      <div className="chart-head">
        <strong style={{ color: "#e07a5f" }}>total crashes</strong>
        <small>cells explored</small>
      </div>
      <div className="chart-box">
        {points.length
          ? <Line data={data} options={options} data-metric="crashes-vs-exploration" role="img" aria-label="Total crashes by cells explored" />
          : <p className="muted">No crash data in this run.</p>}
      </div>
    </article>
  );
}

export function MetricCharts({ metrics = METRICS, series, showCrash = true, cursorStep = null, onSeek, domain, xLabel = "steps", stepSize = 1 }) {
  return (
    <section className="charts">
      {metrics.map((metric) => <MetricChart key={metric.field} metric={metric} series={series}
        cursorStep={cursorStep} onSeek={onSeek} domain={domain} xLabel={xLabel} stepSize={stepSize} />)}
      {showCrash ? <CrashChart series={series} /> : null}
    </section>
  );
}
