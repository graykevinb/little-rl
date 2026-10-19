import { useEffect, useRef, useState } from "react";
import { ACTION_NAMES, rewardStrength } from "./replay.js";

const ROW_HEIGHT = 52;

export default function ActionHistory({ episode, poses, step, onSeek }) {
  const viewport = useRef(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [height, setHeight] = useState(400);
  const count = episode.actions.length + 1;
  useEffect(() => {
    const node = viewport.current;
    const observer = new ResizeObserver(() => setHeight(node.clientHeight));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const node = viewport.current;
    const top = step * ROW_HEIGHT;
    if (top < node.scrollTop) node.scrollTop = top;
    else if (top + ROW_HEIGHT > node.scrollTop + node.clientHeight) {
      node.scrollTop = top + ROW_HEIGHT - node.clientHeight;
    }
    setScrollTop(node.scrollTop);
  }, [step, poses]);
  const start = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - 4);
  const end = Math.min(count, Math.ceil((scrollTop + height) / ROW_HEIGHT) + 4);
  return <aside className="action-history" aria-label="Action history">
    <h3>Action history</h3>
    <p>Reward per action · episode-normalized<br /><span className="reward-negative">{poses.minReward.toFixed(3)}</span> → <span className="reward-neutral">0</span> → <span className="reward-positive">+{poses.maxReward.toFixed(3)}</span></p>
    <div className="action-steps" ref={viewport} onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}>
      <ol style={{ height: count * ROW_HEIGHT }}>
        {Array.from({ length: Math.max(0, end - start) }, (_, offset) => {
          const index = start + offset;
          const reward = poses.rewards[index];
          const strength = rewardStrength(reward, poses.minReward, poses.maxReward);
          const target = strength < 0 ? "var(--danger)" : "var(--green)";
          const color = `color-mix(in oklab, var(--reward-zero), ${target} ${Math.abs(strength) * 100}%)`;
          return <li key={index} aria-posinset={index + 1} aria-setsize={count} style={{ top: index * ROW_HEIGHT, height: ROW_HEIGHT }}>
            <button type="button" aria-pressed={index === step} onClick={() => onSeek(index)}
              style={{ "--reward-color": color }} data-step={index} data-reward={index ? reward : undefined}>
              <b>{index}</b><span>{index ? ACTION_NAMES[episode.actions[index - 1]] : "Spawn"}{poses.collisions[index] ? " · blocked" : ""}</span>
              <strong>{index ? `${reward > 0 ? "+" : ""}${reward.toFixed(3)}` : "—"}</strong>
            </button>
          </li>;
        })}
      </ol>
    </div>
  </aside>;
}
