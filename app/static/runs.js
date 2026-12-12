import { $, h, api, post, fmtSteps, fmtNum, fmtDur, ago, badge, SERIES } from "./util.js";
import { LineChart } from "./charts.js";

// One-line explanations shown under each chart.
const HINTS = {
  "game/score_per_min": "Score gained per minute alive. The agent should pull ahead of the scripted bots.",
  "game/peak_score": "Highest score reached in a life, averaged over recent lives.",
  "game/level_at_death": "Tank level when the life ended.",
  "game/life_seconds": "How long a life lasts. Very short lives mean the agent dies before it can learn.",
  "game/kills_per_life": "Tanks destroyed per life.",
  "game/return_per_life": "Total reward collected in a life, as the learner sees it.",
  "ppo/approx_kl": "How far each update moved the policy. Healthy is small, roughly below 0.02.",
  "ppo/clip_fraction": "Share of samples where PPO's clip was active. Roughly 0.05–0.3 is typical.",
  "ppo/explained_variance": "How well the critic predicts returns. 1 is perfect, 0 is no better than a constant.",
  "ppo/policy_loss": "PPO's clipped objective. Noisy; trend matters less than KL and entropy.",
  "ppo/value_loss": "Critic error. Should fall, then level off.",
  "ppo/grad_norm": "Size of the gradient before clipping. Sustained spikes signal instability.",
  "ppo/learning_rate": "Optimizer step size (decays over the run).",
  "ppo/value_estimate": "Average value the critic predicts for visited states.",
  "ppo/reward_scale": "Running scale used to normalise rewards.",
  "entropy/total": "How random the policy still is. Should fall slowly, not collapse early.",
  "entropy/by_head": "Randomness of each action head separately.",
  "perf/steps_per_second": "Training throughput in agent decisions per second.",
};
const GROUPS = { game: "Game results", ppo: "Learning health", entropy: "Exploration", perf: "Performance" };
const title = k => { const s = k.split("/").pop().replace(/_/g, " "); return s[0].toUpperCase() + s.slice(1); };

// rows -> { "group/chart": { series: [points] } }
function organise(rows) {
  const charts = new Map();
  for (const r of rows) for (const [k, v] of Object.entries(r)) {
    if (k === "step" || k === "t" || !k.includes("/")) continue;
    const [chart, series = ""] = k.split(".");
    if (!charts.has(chart)) charts.set(chart, new Map());
    const m = charts.get(chart);
    if (!m.has(series)) m.set(series, []);
    m.get(series).push([r.step, v]);
  }
  return charts;
}

function progress(st) {
  const f = st.total_steps ? Math.min(1, st.steps / st.total_steps) : 0;
  return h("div", {}, h("div", { class: "bar" }, h("i", { style: { width: (f * 100).toFixed(1) + "%" } })),
    h("div", { class: "small muted" }, `${fmtSteps(st.steps)} / ${fmtSteps(st.total_steps)} steps`));
}

// ---------------------------------------------------------------- runs list
export async function runsPage(main) {
  const body = h("tbody");
  const selected = new Set();
  const cmpBtn = h("button", { disabled: true, onclick: () => location.hash = "#/compare?ids=" + [...selected].map(encodeURIComponent).join(",") }, "Compare selected");
  const meta = await api("/api/meta");
  main.append(
    h("div", { class: "row" }, h("div", {}, h("h1", {}, "Training runs"), h("div", { class: "muted" }, "Every run in the runs folder on this machine. Updates live.")),
      h("div", { class: "spacer" }), cmpBtn, h("button", { class: "primary", onclick: () => newRunDialog(meta, refresh) }, "New run")),
    h("div", { class: "card", style: { marginTop: "16px", padding: "4px 6px" } },
      h("table", {}, h("thead", {}, h("tr", {}, ...["", "Run", "Status", "Progress", "Speed", "Score/min: agent vs bot", "Time left", "Last update", ""].map(t => h("th", {}, t)))), body)));
  async function refresh() {
    const runs = await api("/api/runs");
    if (!runs.length) { body.replaceChildren(h("tr", {}, h("td", { colspan: 9 }, h("div", { class: "empty" }, "No runs yet. Start one with ", h("b", {}, "New run"), " or from a terminal: ", h("code", {}, "python python/train_ppo.py --preset farm"))))); return; }
    body.replaceChildren(...runs.map(r => {
      const st = r.status, last = st.last || {};
      const a = last["game/score_per_min.agent"], b = last["game/score_per_min.scripted bot"];
      const cb = h("input", { type: "checkbox", onclick: e => { e.stopPropagation(); e.target.checked ? selected.add(r.id) : selected.delete(r.id); cmpBtn.disabled = selected.size < 2; } });
      cb.checked = selected.has(r.id);
      return h("tr", { class: "click", onclick: () => location.hash = "#/run/" + encodeURIComponent(r.id) },
        h("td", {}, cb),
        h("td", {}, h("b", {}, r.name), h("div", { class: "small muted" }, [r.preset, r.device, r.n_params ? fmtSteps(r.n_params) + " params" : null].filter(Boolean).join(" · "))),
        h("td", {}, badge(st.state)), h("td", {}, progress(st)),
        h("td", {}, st.sps ? fmtSteps(st.sps) + "/s" : "–"),
        h("td", {}, a != null ? `${fmtNum(a)} vs ${fmtNum(b)}` : "–"),
        h("td", {}, st.state === "running" ? fmtDur(st.eta_s) : "–"), h("td", { class: "muted" }, ago(st.updated)),
        h("td", {}, r.n_checkpoints ? h("button", { onclick: e => { e.stopPropagation(); location.hash = `#/watch?run=${encodeURIComponent(r.id)}&mode=policy`; } }, "Watch") : null));
    }));
  }
  await refresh();
  const timer = setInterval(() => refresh().catch(() => {}), 3000);
  return () => clearInterval(timer);
}

function newRunDialog(meta, done) {
  const presets = Object.keys(meta.train_presets);
  const f = { preset: h("select", {}, ...presets.map(p => h("option", {}, p))), name: h("input", { placeholder: "optional" }),
    steps: h("input", { type: "number", value: 20000000, step: 1000000, min: 100000 }), envs: h("input", { type: "number", value: 96, min: 1 }),
    device: h("select", {}, ...["cpu", "cuda", "mps"].map(p => h("option", {}, p))) };
  const err = h("div", { class: "small", style: { color: "var(--bad)" } });
  const dlg = h("dialog", {}, h("h1", {}, "New training run"), h("div", { class: "muted" }, "Starts the trainer on this machine. It keeps running if you close this page."),
    h("div", { class: "form" }, "Preset", f.preset, "Name", f.name, "Total steps", f.steps, "Arenas", f.envs, "Device", f.device), err,
    h("div", { class: "row" }, h("div", { class: "spacer" }), h("button", { onclick: () => dlg.close() }, "Cancel"),
      h("button", { class: "primary", onclick: async () => {
        try { const r = await post("/api/runs", { preset: f.preset.value, total_steps: +f.steps.value, name: f.name.value || null, n_envs: +f.envs.value, device: f.device.value }); dlg.close(); done(); location.hash = "#/run/" + encodeURIComponent(r.id); }
        catch (e) { err.textContent = e.message; }
      } }, "Start")));
  dlg.addEventListener("close", () => dlg.remove());
  document.body.append(dlg); dlg.showModal();
}

// ---------------------------------------------------------------- one run
export async function runPage(main, id, q) {
  let detail = await api(`/api/runs/${encodeURIComponent(id)}`);
  let rows = [], tab = q.tab || "charts", smooth = 0.6, charts = new Map(), timer;
  const head = h("div"), tiles = h("div", { class: "tiles" }), content = h("div");
  const tabs = h("div", { class: "tabs" }, ...[["charts", "Charts"], ["table", "Latest values"], ["checkpoints", "Checkpoints"], ["config", "Config"], ["log", "Output"], ["events", "Events"]]
    .map(([k, t]) => h("button", { "data-tab": k, onclick: () => { tab = k; renderTab(); } }, t)));
  main.append(h("div", { class: "small" }, h("a", { href: "#/runs" }, "← All runs")), head, tiles, tabs, content);

  function renderHead() {
    const st = detail.status, run = detail.run || {};
    head.replaceChildren(h("div", { class: "row", style: { marginTop: "6px" } }, h("h1", {}, detail.name), badge(st.state), h("div", { class: "spacer" }),
      detail.checkpoints.length ? h("button", { class: "primary", onclick: () => location.hash = `#/watch?run=${encodeURIComponent(id)}&mode=policy` }, "Watch latest policy") : null,
      ["running", "stalled"].includes(st.state) ? h("button", { class: "danger", onclick: async () => { if (confirm("Stop this run? It saves a final checkpoint first.")) { await post(`/api/runs/${encodeURIComponent(id)}/stop`); } } }, "Stop run") : null),
      h("div", { class: "muted small" }, [run.preset && `preset ${run.preset}`, run.host, run.device, run.git && `commit ${run.git}`, run.created && new Date(run.created * 1000).toLocaleString()].filter(Boolean).join(" · ")));
    const last = st.last || {}, f = st.total_steps ? st.steps / st.total_steps : 0;
    const tile = (k, v, s) => h("div", { class: "tile" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), h("div", { class: "s" }, s || ""));
    tiles.replaceChildren(
      h("div", { class: "tile" }, h("div", { class: "k" }, "Progress"), h("div", { class: "v" }, (f * 100).toFixed(1) + "%"), h("div", { class: "bar", style: { margin: "4px 0" } }, h("i", { style: { width: f * 100 + "%" } })), h("div", { class: "s" }, `${fmtSteps(st.steps)} of ${fmtSteps(st.total_steps)} steps`)),
      tile("Speed", st.sps ? fmtSteps(st.sps) + "/s" : "–", "agent decisions per second"),
      tile("Time left", st.state === "running" ? fmtDur(st.eta_s) : "–", st.started ? `running for ${fmtDur((st.updated || Date.now() / 1000) - st.started)}` : ""),
      tile("Score per minute", fmtNum(last["game/score_per_min.agent"]), last["game/score_per_min.scripted bot"] != null ? `scripted bots: ${fmtNum(last["game/score_per_min.scripted bot"])}` : ""),
      tile("Life length", last["game/life_seconds.agent"] != null ? fmtNum(last["game/life_seconds.agent"]) + " s" : "–", "average time alive"),
      tile("Policy change (KL)", fmtNum(last["ppo/approx_kl"]), "healthy below ~0.02"),
      tile("Last update", ago(st.updated), st.state === "stalled" ? "no heartbeat" : ""));
  }

  function renderCharts() {
    const org = organise(rows);
    if (!org.size) { content.replaceChildren(h("div", { class: "empty" }, "No metrics logged yet.")); charts.clear(); return; }
    if (!charts.size || content.dataset.kind !== "charts") {
      charts.clear(); content.dataset.kind = "charts";
      const slider = h("input", { type: "range", min: 0, max: 0.98, step: 0.02, value: smooth, style: { width: "160px", padding: 0 }, oninput: e => { smooth = +e.target.value; renderCharts(); } });
      content.replaceChildren(h("div", { class: "row small muted" }, "Smoothing", slider, h("span", {}, "Faint line = raw values. Hover a chart for exact numbers.")));
      const groups = new Map();
      for (const key of org.keys()) { const g = key.split("/")[0]; if (!groups.has(g)) groups.set(g, []); groups.get(g).push(key); }
      for (const g of [...Object.keys(GROUPS).filter(k => groups.has(k)), ...[...groups.keys()].filter(k => !GROUPS[k])]) {
        const grid = h("div", { class: "charts" });
        content.append(h("h2", {}, GROUPS[g] || title(g)), grid);
        for (const key of groups.get(g)) { const c = new LineChart({ title: title(key), hint: HINTS[key] }); charts.set(key, c); grid.append(c.el); }
      }
    }
    for (const [key, c] of charts) {
      const m = org.get(key); if (!m) continue;
      c.set([...m.entries()].map(([name, points], i) => ({ name: name || title(key), color: SERIES[i % 8], points })), smooth);
    }
  }
  function renderTable() {
    content.dataset.kind = "table";
    const last = rows[rows.length - 1] || {}, first = rows[0] || {};
    content.replaceChildren(h("div", { class: "card", style: { padding: "4px 6px" } }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Metric"), h("th", { class: "num" }, "Latest"), h("th", { class: "num" }, "First"), h("th", {}, "What it means"))),
      h("tbody", {}, ...Object.keys(last).filter(k => k.includes("/")).map(k => h("tr", {}, h("td", {}, k), h("td", { class: "num" }, fmtNum(last[k])), h("td", { class: "num muted" }, fmtNum(first[k])), h("td", { class: "muted small" }, HINTS[k.split(".")[0]] || "")))))));
  }
  function renderCheckpoints() {
    content.dataset.kind = "ck";
    const cks = [...detail.checkpoints].reverse();
    content.replaceChildren(cks.length ? h("div", { class: "card", style: { padding: "4px 6px" } }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Checkpoint"), h("th", {}, "Steps"), h("th", {}, "Saved"), h("th", {}, ""))),
      h("tbody", {}, ...cks.map(c => h("tr", {}, h("td", {}, c.latest ? h("b", {}, "Latest") : c.file.split("/").pop()), h("td", {}, c.step != null ? fmtSteps(c.step) : "–"), h("td", { class: "muted" }, ago(c.time)),
        h("td", { class: "num" }, h("button", { onclick: () => location.hash = `#/watch?run=${encodeURIComponent(id)}&ckpt=${encodeURIComponent(c.file)}&mode=policy` }, "Watch"), " ",
          h("button", { onclick: () => location.hash = `#/watch?run=${encodeURIComponent(id)}&ckpt=${encodeURIComponent(c.file)}&mode=play` }, "Play against")))))))
      : h("div", { class: "empty" }, "No checkpoints saved yet."));
  }
  function renderConfig() {
    content.dataset.kind = "cfg";
    const run = detail.run || {}, cfg = run.config || {}, env = cfg.env || {};
    const kv = o => h("div", { class: "kv" }, ...Object.entries(o).filter(([, v]) => typeof v !== "object" || v === null).flatMap(([k, v]) => [h("div", {}, k), h("div", {}, String(v))]));
    content.replaceChildren(h("h2", { style: { marginTop: 0 } }, "Trainer settings"), h("div", { class: "card" }, kv(cfg)), h("h2", {}, "Environment"), h("div", { class: "card" }, kv(env)),
      h("h2", {}, "Run"), h("div", { class: "card" }, kv({ ...run, argv: (run.argv || []).join(" ") })));
  }
  async function renderLog() {
    content.dataset.kind = "log";
    const r = await api(`/api/runs/${encodeURIComponent(id)}/log?lines=400`);
    const pre = h("pre", { class: "log" }, r.lines.join("\n") || "No output captured for this run.");
    content.replaceChildren(pre); pre.scrollTop = pre.scrollHeight;
  }
  function renderEvents() {
    content.dataset.kind = "ev";
    const ev = [...(detail.events || [])].reverse();
    content.replaceChildren(ev.length ? h("div", { class: "card", style: { padding: "4px 6px" } }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "When"), h("th", {}, "Steps"), h("th", {}, "Event"), h("th", {}, "Detail"))),
      h("tbody", {}, ...ev.map(e => h("tr", {}, h("td", { class: "muted" }, new Date(e.t * 1000).toLocaleTimeString()), h("td", {}, fmtSteps(e.step)), h("td", {}, e.kind), h("td", { style: { whiteSpace: "pre-wrap" } }, e.message))))))
      : h("div", { class: "empty" }, "No events recorded."));
  }
  function renderTab() {
    tabs.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.tab === tab));
    if (tab !== "charts") charts.clear();
    ({ charts: renderCharts, table: renderTable, checkpoints: renderCheckpoints, config: renderConfig, log: renderLog, events: renderEvents })[tab]();
  }
  async function poll() {
    const m = await api(`/api/runs/${encodeURIComponent(id)}/metrics?since=${rows.length}`);
    if (m.rows.length) rows = rows.concat(m.rows);
    detail = await api(`/api/runs/${encodeURIComponent(id)}`);
    renderHead();
    if (tab === "charts" && (m.rows.length || !charts.size)) renderCharts();
    else if (tab === "table" && m.rows.length) renderTable();
    else if (tab === "log") renderLog();
    else if (tab === "checkpoints" && content.querySelectorAll("tbody tr").length !== detail.checkpoints.length) renderCheckpoints();
  }
  renderHead(); await poll(); renderTab();
  timer = setInterval(() => poll().catch(() => {}), 3000);
  return () => clearInterval(timer);
}

// ---------------------------------------------------------------- compare
export async function comparePage(main, q) {
  const all = await api("/api/runs");
  let ids = (q.ids || "").split(",").filter(Boolean).map(decodeURIComponent).filter(i => all.some(r => r.id === i)).slice(0, 8);
  let smooth = 0.6;
  const picker = h("div", { class: "row" }), content = h("div");
  main.append(h("h1", {}, "Compare runs"), h("div", { class: "muted" }, "Up to eight runs on the same charts. Each run keeps its colour."), h("div", { class: "card", style: { margin: "14px 0" } }, picker), content);
  const data = new Map();
  function renderPicker() {
    picker.replaceChildren(...all.map(r => { const on = ids.includes(r.id), i = ids.indexOf(r.id);
      return h("button", { class: on ? "on" : "", onclick: () => { if (on) ids = ids.filter(x => x !== r.id); else if (ids.length < 8) ids.push(r.id); history.replaceState(null, "", "#/compare?ids=" + ids.map(encodeURIComponent).join(",")); renderPicker(); render(); } },
        on ? h("span", { style: { display: "inline-block", width: "10px", height: "10px", borderRadius: "2px", marginRight: "6px", background: `var(${SERIES[i]})` } }) : null, r.name); }));
  }
  async function render() {
    for (const id of ids) if (!data.has(id)) data.set(id, (await api(`/api/runs/${encodeURIComponent(id)}/metrics`)).rows);
    if (!ids.length) { content.replaceChildren(h("div", { class: "empty" }, "Pick two or more runs above.")); return; }
    const keys = new Map();
    for (const id of ids) for (const r of data.get(id)) for (const k of Object.keys(r)) if (k.includes("/")) keys.set(k, 1);
    const slider = h("input", { type: "range", min: 0, max: 0.98, step: 0.02, value: smooth, style: { width: "160px", padding: 0 }, onchange: e => { smooth = +e.target.value; render(); } });
    content.replaceChildren(h("div", { class: "row small muted" }, "Smoothing", slider));
    const groups = new Map();
    for (const k of keys.keys()) { const g = k.split("/")[0]; if (!groups.has(g)) groups.set(g, []); groups.get(g).push(k); }
    for (const [g, ks] of groups) {
      const grid = h("div", { class: "charts" }); content.append(h("h2", {}, GROUPS[g] || title(g)), grid);
      for (const k of ks) {
        const [chart, series] = k.split(".");
        const c = new LineChart({ title: title(chart) + (series ? ` (${series})` : ""), hint: HINTS[chart] }); grid.append(c.el);
        c.set(ids.map((id, i) => ({ name: all.find(r => r.id === id).name, color: SERIES[i], points: data.get(id).filter(r => r[k] !== undefined).map(r => [r.step, r[k]]) })), smooth);
      }
    }
  }
  renderPicker(); await render();
  return () => {};
}
