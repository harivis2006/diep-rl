"""Reading (and launching) training runs for the monitor. Runs are plain directories; see diepsim/runlog.py."""
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STALE_AFTER = 120  # seconds without a heartbeat before a "running" run is shown as stalled


def _read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


class RunStore:
    def __init__(self, runs_dir):
        self.dir = os.path.abspath(runs_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.procs = {}
        self.eval_proc = None
        self._eval_tried = {}

    def path(self, run_id, *more):
        if not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
            raise KeyError(run_id)
        p = os.path.join(self.dir, run_id, *more)
        if not os.path.isdir(os.path.join(self.dir, run_id)):
            raise KeyError(run_id)
        return p

    # ---- status ----
    def status(self, run_id):
        d = self.path(run_id)
        st = _read_json(os.path.join(d, "status.json"))
        if st is None:  # run written before the logger existed: derive from files
            csvp = os.path.join(d, "log.csv")
            m = os.path.getmtime(csvp) if os.path.exists(csvp) else os.path.getmtime(d)
            rows = self._legacy_rows(run_id)
            steps = rows[-1]["step"] if rows else 0
            return dict(state="finished", steps=steps, total_steps=steps, sps=None, started=None, updated=m,
                        eta_s=None, last=rows[-1] if rows else {}, legacy=True)
        if st.get("state") == "running":
            same_host = st.get("host") == socket.gethostname()
            if same_host and not _pid_alive(st.get("pid")):
                st["state"] = "crashed"
            elif time.time() - st.get("updated", 0) > STALE_AFTER:
                st["state"] = "stalled"
        return st

    def summary(self, run_id):
        d = self.path(run_id)
        run = _read_json(os.path.join(d, "run.json"), {})
        st = self.status(run_id)
        return dict(id=run_id, name=run.get("name", run_id), preset=run.get("preset"), created=run.get("created"),
                    device=run.get("device"), n_params=run.get("n_params"), agents=run.get("agents"),
                    status=st, n_checkpoints=len(self.checkpoints(run_id)))

    def list(self):
        out = []
        for name in os.listdir(self.dir):
            d = os.path.join(self.dir, name)
            if not os.path.isdir(d) or name.startswith("."):
                continue
            if not any(os.path.exists(os.path.join(d, f)) for f in ("run.json", "log.csv", "policy.pt")):
                continue
            try:
                out.append(self.summary(name))
            except Exception:
                continue
        out.sort(key=lambda r: r["status"].get("updated") or 0, reverse=True)
        return out

    def detail(self, run_id):
        d = self.path(run_id)
        out = self.summary(run_id)
        out["run"] = _read_json(os.path.join(d, "run.json"), {})
        out["checkpoints"] = self.checkpoints(run_id)
        out["events"] = self._jsonl(os.path.join(d, "events.jsonl"))[-200:]
        try:
            with open(os.path.join(d, "notes.md")) as f:
                out["notes"] = f.read()
        except OSError:
            out["notes"] = ""
        return out

    # ---- notes, delete, resume ----
    def set_notes(self, run_id, text):
        with open(self.path(run_id, "notes.md"), "w") as f:
            f.write(text[:20000])

    def delete(self, run_id):
        """Moves the run to runs/.trash (nothing is erased). Refuses while it is running."""
        if self.status(run_id).get("state") == "running":
            return False
        trash = os.path.join(self.dir, ".trash")
        os.makedirs(trash, exist_ok=True)
        shutil.move(self.path(run_id), os.path.join(trash, f"{run_id}-{int(time.time())}"))
        return True

    def resume(self, run_id, total_steps):
        st = self.status(run_id)
        if st.get("state") == "running" or not os.path.exists(self.path(run_id, "policy.pt")):
            return False
        cfg = (_read_json(self.path(run_id, "run.json"), {}) or {}).get("config", {})
        cmd = [sys.executable, os.path.join(ROOT, "python", "train_ppo.py"), "--resume", self.path(run_id),
               "--total-steps", str(int(total_steps))]
        if cfg.get("preset") in self.phases():
            cmd += ["--preset", cfg["preset"]]
        for flag, key in (("--agents", "agents"), ("--threads", "threads"), ("--device", "device"),
                          ("--ckpt-every", "ckpt_every"), ("--horizon", "horizon"), ("--lr", "lr")):
            if cfg.get(key) is not None:
                cmd += [flag, str(cfg[key])]
        self._spawn(run_id, cmd, "launch.log")
        return True

    def _spawn(self, key, cmd, logname):
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   PYTHONUNBUFFERED="1")
        log = open(os.path.join(self.dir, key, logname), "a")
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.procs[key] = p
        return p

    # ---- evaluation ----
    def eval_info(self, run_id):
        d = self.path(run_id, "eval")
        st = _read_json(os.path.join(d, "status.json"), {}) or {}
        if st.get("state") == "running" and not _pid_alive(st.get("pid")):
            st["state"] = "failed"
            st.setdefault("error", "the evaluator stopped unexpectedly")
        summary = _read_json(os.path.join(d, "summary.json"), {}) or {}
        return dict(status=st, summary=summary, pending=len(self._unevaluated(run_id)))

    def _unevaluated(self, run_id):
        import evaluate
        d = self.path(run_id)
        done = {c["step"] for c in (_read_json(os.path.join(d, "eval", "summary.json"), {}) or {}).get("checkpoints", [])}
        return [s for s, _ in evaluate.list_checkpoints(d) if s not in done]

    def eval_running(self):
        return self.eval_proc is not None and self.eval_proc.poll() is None

    def launch_eval(self, run_id, redo=False):
        if self.eval_running():
            return False
        os.makedirs(self.path(run_id, "eval"), exist_ok=True)
        cmd = [sys.executable, os.path.join(ROOT, "python", "evaluate.py"), "--run", self.path(run_id)]
        if redo:
            cmd.append("--redo")
        self.eval_proc = self._spawn(run_id, cmd, os.path.join("eval", "log.txt"))
        return True

    def settings(self, update=None):
        p = os.path.join(self.dir, ".settings.json")
        s = dict(auto_eval=True)
        s.update(_read_json(p, {}) or {})
        if update:
            s.update({k: v for k, v in update.items() if k in ("auto_eval",)})
            with open(p, "w") as f:
                json.dump(s, f)
        return s

    def auto_eval_tick(self):
        """Called periodically: evaluates new checkpoints, one run at a time."""
        if not self.settings()["auto_eval"] or self.eval_running():
            return
        for r in self.list():
            try:
                todo = tuple(self._unevaluated(r["id"]))
            except Exception:
                continue
            if todo and self._eval_tried.get(r["id"]) != todo:
                self._eval_tried[r["id"]] = todo   # do not retry the same set if it fails
                self.launch_eval(r["id"])
                return

    def checkpoints(self, run_id):
        d = self.path(run_id)
        out = []
        cd = os.path.join(d, "checkpoints")
        if os.path.isdir(cd):
            for f in sorted(os.listdir(cd)):
                if f.startswith("step_") and f.endswith(".pt"):
                    out.append(dict(file=f"checkpoints/{f}", step=int(f[5:-3]),
                                    time=os.path.getmtime(os.path.join(cd, f))))
        if os.path.exists(os.path.join(d, "policy.pt")):
            out.append(dict(file="policy.pt", step=None, latest=True,
                            time=os.path.getmtime(os.path.join(d, "policy.pt"))))
        return out

    # ---- metrics ----
    @staticmethod
    def _jsonl(path, start=0):
        rows = []
        try:
            with open(path) as f:
                for i, line in enumerate(f):
                    if i < start:
                        continue
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except ValueError:
                            pass
        except FileNotFoundError:
            pass
        return rows

    def _legacy_rows(self, run_id):
        rename = {"sps": "perf/steps_per_second", "agent_score_per_min": "game/score_per_min.agent",
                  "bot_score_per_min": "game/score_per_min.scripted bot", "agent_peak": "game/peak_score.agent",
                  "bot_peak": "game/peak_score.scripted bot", "agent_level": "game/level_at_death.agent",
                  "agent_kills": "game/kills_per_life.agent", "return": "game/return_per_life",
                  "pg_loss": "ppo/policy_loss", "v_loss": "ppo/value_loss", "entropy": "entropy/total"}
        rows = []
        try:
            with open(self.path(run_id, "log.csv")) as f:
                for r in csv.DictReader(f):
                    row = {"step": int(float(r["steps"]))}
                    for k, v in r.items():
                        if k == "steps":
                            continue
                        try:
                            x = float(v)
                        except ValueError:
                            continue
                        if k == "life_ticks":
                            row["game/life_seconds.agent"] = x / 25
                        elif k in rename:
                            row[rename[k]] = x if x == x else None
                    rows.append(row)
        except FileNotFoundError:
            pass
        return rows

    def metrics(self, run_id, since=0):
        p = self.path(run_id, "metrics.jsonl")
        if os.path.exists(p):
            return self._jsonl(p, since)
        return self._legacy_rows(run_id)[since:]

    def log_tail(self, run_id, lines=200):
        p = self.path(run_id, "stdout.log")
        try:
            with open(p, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 64000))
                return f.read().decode(errors="replace").splitlines()[-lines:]
        except FileNotFoundError:
            return []

    # ---- launching and stopping ----
    @staticmethod
    def phases():
        from diepsim import curriculum
        return curriculum.PHASES

    def env_flags(self, run_id):
        """Simulator settings the run's policy expects wherever it plays (e.g. scripted builds)."""
        try:
            return dict(self.status(run_id).get("env_flags") or {})
        except KeyError:
            return {}

    def set_phase(self, run_id, phase):
        """Ask a running trainer to change phase; it picks this up within a few seconds."""
        if phase not in self.phases() or self.status(run_id).get("state") != "running":
            return False
        tmp = self.path(run_id, "control.json.tmp")
        with open(tmp, "w") as f:
            json.dump(dict(phase=phase, t=time.time()), f)
        os.replace(tmp, self.path(run_id, "control.json"))
        return True

    def launch(self, preset, total_steps, name=None, agents=None, threads=None, device=None, extra_args=None):
        run_id = (name or f"{preset}").strip().replace(" ", "-")
        run_id = "".join(c for c in run_id if c.isalnum() or c in "-_.") or preset
        run_id = f"{run_id}-{time.strftime('%m%d-%H%M%S')}"
        out = os.path.join(self.dir, run_id)
        os.makedirs(out)
        cmd = [sys.executable, os.path.join(ROOT, "python", "train_ppo.py"), "--preset", preset,
               "--total-steps", str(int(total_steps)), "--out", out, "--name", name or run_id]
        if agents:
            cmd += ["--agents", str(int(agents))]
        if threads:
            cmd += ["--threads", str(int(threads))]
        if device:
            cmd += ["--device", device]
        cmd += list(extra_args or [])
        self._spawn(run_id, cmd, "launch.log")
        return run_id

    def stop(self, run_id):
        st = self.status(run_id)
        if st.get("state") not in ("running", "stalled"):
            return False
        if st.get("host") != socket.gethostname() or not _pid_alive(st.get("pid")):
            return False
        os.kill(int(st["pid"]), signal.SIGINT)
        return True
