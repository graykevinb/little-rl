"""Flask server for live and historical interpret runs.

Reads ``interpret/runs/*.csv``. Training keeps writing if this process is down;
starting it later still shows every saved run. Open charts follow new rows over SSE.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import queue
import re
import threading
import time
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from interpret.replay import ReplayReader, public_entry, read_episode, read_index

RUNS_DIR = Path(__file__).resolve().parent / "runs"
DIST_DIR = Path(__file__).resolve().parent / "frontend" / "dist"
REPLAYS_DIR = Path(__file__).resolve().parent / "replays"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REQUIRED = ("loss", "reward", "steps_per_second")
_OPTIONAL = ("crashes", "cells_explored")
_STALE_SECONDS = 30.0


class Hub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue] = []

    def subscribe(self) -> queue.Queue:
        inbox: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append(inbox)
        return inbox

    def unsubscribe(self, inbox: queue.Queue) -> None:
        with self._lock:
            if inbox in self._subscribers:
                self._subscribers.remove(inbox)

    def publish(self, event: str, data: dict) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        for inbox in subscribers:
            try:
                inbox.put_nowait((event, data))
            except queue.Full:
                pass


def _finite(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def read_points(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    text = path.read_text()
    if text and not text.endswith("\n"):
        text = text.rsplit("\n", 1)[0] + "\n"
    points = []
    for row in csv.DictReader(io.StringIO(text)):
        if not row or row.get("step") is None:
            continue
        try:
            step = int(row["step"])
        except (TypeError, ValueError):
            continue
        parsed = {column: _finite(row.get(column, "")) for column in _REQUIRED}
        if step < 0 or any(value is None for value in parsed.values()):
            continue
        point = {"step": step, **parsed}
        for column in _OPTIONAL:
            value = _finite(row.get(column) or "")
            if value is not None:
                point[column] = value
        points.append(point)
    return points


def _load_meta(runs_dir: Path, run_id: str) -> dict:
    path = runs_dir / f"{run_id}.json"
    meta = {"id": run_id, "name": run_id, "created": None, "status": "finished"}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text())
        except json.JSONDecodeError:
            loaded = {}
        if isinstance(loaded, dict):
            meta.update({key: loaded[key] for key in loaded if key != "id"})
            meta["id"] = run_id
    return meta


def run_status(runs_dir: Path, run_id: str, meta: dict) -> str:
    lock = runs_dir / f"{run_id}.lock"
    csv_path = runs_dir / f"{run_id}.csv"
    if lock.exists() and csv_path.is_file():
        age = time.time() - csv_path.stat().st_mtime
        return "running" if age < _STALE_SECONDS else "interrupted"
    status = meta.get("status")
    if status in ("finished", "running", "interrupted"):
        return "finished" if status == "running" else status
    return "finished"


def summarize(runs_dir: Path, run_id: str) -> dict | None:
    csv_path = runs_dir / f"{run_id}.csv"
    if not csv_path.is_file():
        return None
    meta = _load_meta(runs_dir, run_id)
    points = read_points(csv_path)
    updated = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(csv_path.stat().st_mtime))
    return {
        "id": run_id,
        "name": meta.get("name") or run_id,
        "created": meta.get("created"),
        "status": run_status(runs_dir, run_id, meta),
        "points": len(points),
        "updated": updated,
        "latest": points[-1] if points else None,
        "meta": {key: value for key, value in meta.items() if key not in ("id", "name", "created", "status")},
    }


def list_runs(runs_dir: Path) -> list[dict]:
    found = []
    for path in runs_dir.glob("*.csv"):
        if not _ID.fullmatch(path.stem):
            continue
        summary = summarize(runs_dir, path.stem)
        if summary is not None:
            found.append(summary)
    found.sort(key=lambda item: (item.get("updated") or "", item["id"]), reverse=True)
    return found


class ReplayMetricsCache:
    """Keep only the current recording, extending an unchanged committed prefix."""

    def __init__(self):
        self._lock = threading.Lock()
        self._path = None
        self._identity = None
        self._revisions = ()
        self._entries = []
        self._summaries = []

    def get(self, directory):
        with self._lock, ReplayReader(directory) as recording:
            stats = (recording.data_stat, recording.index_stat)
            identity = tuple((stat.st_dev, stat.st_ino) for stat in stats)
            revisions = tuple((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) for stat in stats)
            entries = recording.entries
            reusable = (
                directory == self._path and identity == self._identity
                and len(entries) >= len(self._entries) and entries[:len(self._entries)] == self._entries
                and all(new == old or new[0] > old[0] for old, new in zip(self._revisions, revisions))
            )
            start = len(self._entries) if reusable else 0
            summaries = self._summaries if reusable else []
            if start < len(entries):
                summaries = summaries + recording.summaries(start)
            self._path = directory
            self._identity = identity
            self._revisions = revisions
            self._entries = entries
            self._summaries = summaries
            return summaries


def create_app(runs_dir: Path = RUNS_DIR, dist_dir: Path = DIST_DIR,
               replays_dir: Path = REPLAYS_DIR) -> Flask:
    runs_dir.mkdir(parents=True, exist_ok=True)
    app = Flask(__name__)
    app.config["RUNS_DIR"] = runs_dir
    app.config["DIST_DIR"] = dist_dir
    app.config["HUB"] = Hub()
    app.config["REPLAYS_DIR"] = Path(replays_dir)
    replay_metrics_cache = ReplayMetricsCache()

    def replay_path(replay_id):
        root = app.config["REPLAYS_DIR"].resolve()
        path = root / replay_id
        if not _ID.fullmatch(replay_id) or path.resolve().parent != root or path.is_symlink():
            abort(404)
        return path

    @app.get("/api/replays")
    def replays():
        found = []
        root = app.config["REPLAYS_DIR"]
        if root.is_dir():
            for path in root.iterdir():
                if not _ID.fullmatch(path.name) or not path.is_dir() or path.is_symlink():
                    continue
                try:
                    count = len(read_index(path))
                    found.append(((path / "index.jsonl").stat().st_mtime_ns, {"id": path.name, "episodes": count}))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        found.sort(key=lambda item: (-item[0], item[1]["id"]))
        return jsonify([item for _, item in found])

    @app.get("/api/replays/<replay_id>")
    def replay_summary(replay_id):
        try:
            entries = read_index(replay_path(replay_id))
            return jsonify({"id": replay_id, "episodes": [public_entry(entry) for entry in entries]})
        except (OSError, ValueError, KeyError, TypeError):
            abort(404)

    @app.get("/api/replays/<replay_id>/metrics")
    def replay_metrics(replay_id):
        try:
            return jsonify({"id": replay_id, "episodes": replay_metrics_cache.get(replay_path(replay_id))})
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            abort(404)

    @app.get("/api/replays/<replay_id>/episodes/<int:episode_index>")
    def replay_episode(replay_id, episode_index):
        try:
            return jsonify(read_episode(replay_path(replay_id), episode_index))
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            abort(404)

    @app.after_request
    def _api_cache(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True})

    @app.get("/api/runs")
    def runs():
        return jsonify(list_runs(app.config["RUNS_DIR"]))

    @app.get("/api/runs/<run_id>")
    def run_detail(run_id: str):
        if not _ID.fullmatch(run_id):
            abort(404)
        summary = summarize(app.config["RUNS_DIR"], run_id)
        if summary is None:
            abort(404)
        summary["points_data"] = read_points(app.config["RUNS_DIR"] / f"{run_id}.csv")
        # Keep `points` as the count in the list payload; detail uses `series`.
        series = summary.pop("points_data")
        summary["series"] = series
        return jsonify(summary)

    @app.post("/api/runs/<run_id>/points")
    def ingest(run_id: str):
        if not _ID.fullmatch(run_id):
            abort(404)
        payload = request.get_json(silent=True) or {}
        try:
            step = int(payload["step"])
            point = {
                "step": step,
                "loss": float(payload["loss"]),
                "reward": float(payload["reward"]),
                "steps_per_second": float(payload["steps_per_second"]),
            }
            for column in _OPTIONAL:
                if column not in payload or payload[column] is None:
                    continue
                point[column] = float(payload[column])
        except (KeyError, TypeError, ValueError):
            abort(400)
        numbers = [point[column] for column in ("loss", "reward", "steps_per_second", *_OPTIONAL) if column in point]
        if step < 0 or any(not math.isfinite(value) for value in numbers):
            abort(400)
        app.config["HUB"].publish("point", {"id": run_id, **point})
        return jsonify({"ok": True})

    @app.post("/api/runs/<run_id>/close")
    def close_run(run_id: str):
        if not _ID.fullmatch(run_id):
            abort(404)
        summary = summarize(app.config["RUNS_DIR"], run_id) or {"id": run_id, "name": run_id, "status": "finished"}
        summary["status"] = "finished"
        app.config["HUB"].publish("run", {"id": run_id, "status": "finished", "name": summary.get("name")})
        return jsonify({"ok": True})

    @app.get("/api/events")
    def events():
        hub: Hub = app.config["HUB"]
        inbox = hub.subscribe()

        def stream():
            try:
                yield ": connected\n\n"
                while True:
                    try:
                        event, data = inbox.get(timeout=15)
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        continue
                    yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
            finally:
                hub.unsubscribe(inbox)

        return Response(stream(), mimetype="text/event-stream", headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        })

    @app.get("/")
    @app.get("/<path:asset>")
    def frontend(asset: str = ""):
        dist = app.config["DIST_DIR"]
        if asset.startswith("api"):
            abort(404)
        if asset and (dist / asset).is_file():
            return send_from_directory(dist, asset)
        index = dist / "index.html"
        if index.is_file():
            return send_from_directory(dist, "index.html")
        return Response(
            "interpret API is up. Build the frontend with: npm install && npm run build\n"
            "in interpret/frontend, then reload.\n",
            mimetype="text/plain",
        )

    return app


def watch(runs_dir: Path, hub: Hub, stop: threading.Event) -> None:
    seen: dict[str, int] = {}
    known: set[str] = set()
    for summary in list_runs(runs_dir):
        known.add(summary["id"])
        seen[summary["id"]] = summary["points"]
    while not stop.wait(0.25):
        current = {item["id"]: item for item in list_runs(runs_dir)}
        for run_id, summary in current.items():
            if run_id not in known:
                known.add(run_id)
                seen[run_id] = 0
                hub.publish("run", {"id": run_id, "status": summary["status"], "name": summary["name"]})
            previous = seen.get(run_id, 0)
            count = summary["points"]
            if count > previous:
                points = read_points(runs_dir / f"{run_id}.csv")
                for point in points[previous:]:
                    hub.publish("point", {"id": run_id, **point})
                seen[run_id] = len(points)
            elif count < previous:
                seen[run_id] = count
                hub.publish("run", {"id": run_id, "status": summary["status"], "name": summary["name"]})


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the interpret training dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--replays", type=Path, default=REPLAYS_DIR)
    args = parser.parse_args()
    if args.port <= 0:
        parser.error("--port must be positive")
    app = create_app(args.runs, replays_dir=args.replays)
    stop = threading.Event()
    thread = threading.Thread(target=watch, args=(args.runs, app.config["HUB"], stop), daemon=True)
    thread.start()
    url = f"http://{args.host}:{args.port}"
    print(f"interpret dashboard {url}  runs {args.runs}", flush=True)
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        stop.set()


if __name__ == "__main__":
    main()
