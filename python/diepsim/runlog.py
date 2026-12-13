"""Run logging for the training monitor.

A run is a directory under runs/ holding:
    run.json          static facts: name, command, config, versions, git commit
    status.json       heartbeat: state, steps, speed, ETA, latest metrics, current phase and its arenas
    control.json      written by the monitor: {"phase": "<name>", "t": <time>} asks the trainer to change phase
    metrics.jsonl     one JSON object per log point ({"step": ..., "t": ..., name: value})
    events.jsonl      checkpoints, notes, errors
    stdout.log        everything the trainer printed
    checkpoints/      step_<n>.pt files; policy.pt in the run directory is the latest

The monitor (app/) only reads these files, so any trainer that writes them shows up.
Metric names use "group/chart.series", e.g. "game/score_per_min.agent".
"""
import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback


def _git_commit(cwd):
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=cwd,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


class _Tee:
    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.stream.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)


class RunLogger:
    def __init__(self, out_dir, config, total_steps, name=None, extra=None, start_step=0):
        self.dir = out_dir
        os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
        self.total_steps = int(total_steps)
        self.t0 = time.time()
        self.state = "running"
        self.steps = int(start_step)
        self.last = {}
        self.info = {}
        self._speed = (self.t0, int(start_step), 0.0)
        self._out = open(os.path.join(out_dir, "stdout.log"), "a")
        sys.stdout = _Tee(sys.stdout, self._out)
        sys.stderr = _Tee(sys.stderr, self._out)
        self._metrics = open(os.path.join(out_dir, "metrics.jsonl"), "a")
        self._events = open(os.path.join(out_dir, "events.jsonl"), "a")
        run = dict(name=name or os.path.basename(os.path.normpath(out_dir)), created=self.t0,
                   argv=sys.argv, config=config, host=socket.gethostname(), pid=os.getpid(),
                   git=_git_commit(os.path.dirname(os.path.abspath(__file__))), python=sys.version.split()[0],
                   total_steps=self.total_steps)
        run.update(extra or {})
        try:  # a resumed run keeps its original name and creation time
            with open(os.path.join(out_dir, "run.json")) as f:
                old = json.load(f)
            run["created"] = old.get("created", run["created"])
            if name is None:
                run["name"] = old.get("name", run["name"])
        except (OSError, ValueError):
            pass
        _write_json(os.path.join(out_dir, "run.json"), run)
        self._status()
        self.event("start", "run resumed" if start_step else "run started")
        atexit.register(self._atexit)
        self._old_hook = sys.excepthook
        sys.excepthook = self._excepthook
        try:
            signal.signal(signal.SIGTERM, self._sigterm)
        except ValueError:
            pass

    # ---- writing ----
    def _status(self):
        now = time.time()
        sps = self._speed[2]
        remaining = max(self.total_steps - self.steps, 0)
        _write_json(os.path.join(self.dir, "status.json"), dict(
            state=self.state, pid=os.getpid(), host=socket.gethostname(), steps=self.steps,
            total_steps=self.total_steps, sps=sps, started=self.t0, updated=now,
            eta_s=(remaining / sps if sps > 0 and self.state == "running" else None), last=self.last, **self.info))

    def metrics(self, step, values):
        """Append one log point. Values that are not finite numbers are stored as null."""
        now = time.time()
        t_prev, s_prev, _ = self._speed
        if now > t_prev and step > s_prev:
            self._speed = (now, step, (step - s_prev) / (now - t_prev))
        self.steps = int(step)
        row = {"step": int(step), "t": round(now - self.t0, 2)}
        for k, v in values.items():
            v = float(v)
            row[k] = v if v == v and abs(v) != float("inf") else None
        row.setdefault("perf/steps_per_second", self._speed[2])
        self.last = row
        self._metrics.write(json.dumps(row) + "\n")
        self._metrics.flush()
        self._status()

    def set_info(self, **info):
        """Extra facts kept in status.json (e.g. the current phase and its arenas)."""
        self.info.update(info)
        self._status()

    def event(self, kind, message, **data):
        self._events.write(json.dumps(dict(t=time.time(), step=self.steps, kind=kind, message=message, **data)) + "\n")
        self._events.flush()

    def checkpoint(self, step, state_dict, keep_latest_as="policy.pt"):
        import torch
        name = f"step_{int(step):012d}.pt"
        path = os.path.join(self.dir, "checkpoints", name)
        torch.save(state_dict, path)
        latest = os.path.join(self.dir, keep_latest_as)
        tmp = latest + ".tmp"
        torch.save(state_dict, tmp)
        os.replace(tmp, latest)
        self.event("checkpoint", f"saved checkpoint at {int(step):,} steps", file=name)
        return path

    def finish(self, state="finished"):
        if self.state != "running":
            return
        self.state = state
        self.event(state, f"run {state}")
        self._status()

    # ---- endings ----
    def _excepthook(self, etype, value, tb):
        if etype is KeyboardInterrupt:
            self.finish("stopped")
        else:
            self.event("error", "".join(traceback.format_exception(etype, value, tb))[-4000:])
            self.finish("failed")
        self._old_hook(etype, value, tb)

    def _sigterm(self, *_):
        raise KeyboardInterrupt

    def _atexit(self):
        self.finish("stopped")
