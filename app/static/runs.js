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
  "behaviour/time_with_enemy_on_screen": "Share of time alive with another tank in view. Low values mean the agent avoids others or sits in empty areas.",
  "behaviour/time_firing": "Share of time holding fire.",
  "behaviour/time_moving": "Share of time moving. Near zero means it sits still.",
  "behaviour/damage_dealt_per_min": "Damage done to other tanks per minute alive.",
  "behaviour/damage_taken_per_min": "Damage received per minute alive, from anything.",
  "behaviour/score_share_from_kills": "Share of score that came from destroying tanks rather than shapes.",
  "behaviour/how_lives_end": "What ended each life. 'Survived' means it was still alive when the arena reset.",
  "build/stat_points_per_life": "Average stat points spent in each stat by the end of a life.",
  "build/unspent_stat_points": "Stat points left unspent at the end of a life. Should fall toward zero.",
  "build/tank_class_at_end_of_life": "Share of lives that ended as each tank class (classes above 2%).",
};
const GROUPS = { curriculum: "Curriculum", game: "Game results (all arenas)", arena_farm: "Farming arenas", arena_duel: "Duels", arena_small_ffa: "Small free-for-all arenas", arena_full_ffa: "Full free-for-all arenas",
  behaviour: "What the agents do", build: "Builds", ppo: "Learning health", entropy: "Exploration", perf: "Performance" };
for (const g of ["arena_farm", "arena_duel", "arena_small_ffa", "arena_full_ffa"]) {
  HINTS[g + "/score_per_min"] = "Score gained per minute alive in this kind of arena: the learner, frozen past versions of it, and scripted bots.";
  HINTS[g + "/life_seconds"] = "Average time alive in this kind of arena. Duels reset every 90 seconds, so lives there are short.";
  HINTS[g + "/kills_per_life"] = "Tanks destroyed per life in this kind of arena.";
  HINTS[g + "/score_from_shapes_per_min"] = "Score earned from shapes only, per minute alive. This is the farming measure; kills are left out.";
}
Object.assign(HINTS, {
  "perf/time_share": "Where the trainer's time goes. The largest share is the bottleneck: the simulator runs on CPU cores, the rest mostly on the GPU.",
  "curriculum/phase_number": "Which phase training is in: 1 control, 2 combat, 3 free-for-all, 4 learned builds.",
  "curriculum/share_of_learning_tanks": "How the learning tanks are split between kinds of arena. Every phase keeps some of each earlier kind.",
  "curriculum/gate_progress": "Progress toward this phase's exit condition. Each line must reach 1.0 and stay there before the phase advances.",
  "curriculum/past_selves_in_pool": "Frozen earlier checkpoints available as opponents.",
  "behaviour/truce_time": "Share of time alive spent close to another tank long after either last hurt the other. Should stay near zero; a rise means copies have stopped fighting each other.",
});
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
  const settings = await api("/api/settings");
  const autoBox = h("input", { type: "checkbox", onchange: e => post("/api/settings", { auto_eval: e.target.checked }) });
  autoBox.checked = settings.auto_eval;
  main.append(
    h("div", { class: "row" }, h("div", {}, h("h1", {}, "Training runs"), h("div", { class: "muted" }, "Every run in the runs folder on this machine. Updates live.")),
      h("div", { class: "spacer" }), h("label", { class: "row small muted", style: { gap: "6px" }, title: "Each new checkpoint is tested against earlier ones and the scripted bots, in the background" }, autoBox, "Evaluate new checkpoints automatically"), cmpBtn, h("button", { class: "primary", onclick: () => newRunDialog(meta, refresh) }, "New run")),
    h("div", { class: "card", style: { marginTop: "16px", padding: "4px 6px" } },
      h("table", {}, h("thead", {}, h("tr", {}, ...["", "Run", "Status", "Progress", "Speed", "Score/min: agent vs bot", "Time left", "Last update", ""].map(t => h("th", {}, t)))), body)));
  async function refresh() {
    const runs = await api("/api/runs");
    if (!runs.length) { body.replaceChildren(h("tr", {}, h("td", { colspan: 9 }, h("div", { class: "empty" }, "No runs yet. Start one with ", h("b", {}, "New run"), " or from a terminal: ", h("code", {}, "python python/train_ppo.py --preset A-control"))))); return; }
    body.replaceChildren(...runs.map(r => {
      const st = r.status, last = st.last || {};
      const a = last["game/score_per_min.agent"], b = last["game/score_per_min.scripted bot"];
      const cb = h("input", { type: "checkbox", onclick: e => { e.stopPropagation(); e.target.checked ? selected.add(r.id) : selected.delete(r.id); cmpBtn.disabled = selected.size < 2; } });
      cb.checked = selected.has(r.id);
      return h("tr", { class: "click", onclick: () => location.hash = "#/run/" + encodeURIComponent(r.id) },
        h("td", {}, cb),
        h("td", {}, h("b", {}, r.name), h("div", { class: "small muted" }, [r.status.phase || r.preset, r.device, r.n_params ? fmtSteps(r.n_params) + " params" : null].filter(Boolean).join(" · "))),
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
  const phases = meta.train_presets, names = Object.keys(phases);
  const about = h("div", { class: "small muted", style: { gridColumn: "1 / -1" } });
  const f = { preset: h("select", { onchange: () => show() }, ...names.map(p => h("option", {}, p))), name: h("input", { placeholder: "optional" }),
    steps: h("input", { type: "number", value: 50000000, step: 1000000, min: 100000 }), agents: h("input", { type: "number", value: 768, min: 32, step: 32 }),
    device: h("select", {}, ...["cpu", "cuda", "mps"].map(p => h("option", {}, p))) };
  const show = () => { const p = phases[f.preset.value]; about.replaceChildren(p.about, h("br"), "Arena mix: " + mixText(p.mix), h("br"), "Moves on when it " + p.gate + "."); };
  const err = h("div", { class: "small", style: { color: "var(--bad)" } });
  const dlg = h("dialog", {}, h("h1", {}, "New training run"), h("div", { class: "muted" }, "Starts the trainer on this machine. It keeps running if you close this page, and moves through the phases on its own."),
    h("div", { class: "form" }, "Start in phase", f.preset, about, "Name", f.name, "Total steps", f.steps, "Learning tanks", f.agents, "Device", f.device), err,
    h("div", { class: "row" }, h("div", { class: "spacer" }), h("button", { onclick: () => dlg.close() }, "Cancel"),
      h("button", { class: "primary", onclick: async () => {
        try { const r = await post("/api/runs", { preset: f.preset.value, total_steps: +f.steps.value, name: f.name.value || null, agents: +f.agents.value, device: f.device.value }); dlg.close(); done(); location.hash = "#/run/" + encodeURIComponent(r.id); }
        catch (e) { err.textContent = e.message; }
      } }, "Start")));
  dlg.addEventListener("close", () => dlg.remove());
  document.body.append(dlg); show(); dlg.showModal();
}
const SCEN = { farm: "farming", duel_self: "duels vs itself", duel_past: "duels vs past selves", duel_bot: "duels vs a hunter bot", small_ffa: "small free-for-all", ffa_16: "16-tank free-for-all", ffa_32: "32-tank free-for-all", ffa_48: "48-tank free-for-all" };
const mixText = mix => Object.entries(mix).map(([k, v]) => `${Math.round(v * 100)}% ${SCEN[k] || k}`).join(", ");

// ---------------------------------------------------------------- one run
export async function runPage(main, id, q) {
  let detail = await api(`/api/runs/${encodeURIComponent(id)}`);
  let rows = [], tab = q.tab || "charts", smooth = 0.6, charts = new Map(), timer;
  const head = h("div"), tiles = h("div", { class: "tiles" }), content = h("div");
  const tabs = h("div", { class: "tabs" }, ...[["charts", "Charts"], ["progress", "Progress"], ["table", "Latest values"], ["checkpoints", "Checkpoints"], ["notes", "Notes"], ["config", "Config"], ["log", "Output"], ["events", "Events"]]
    .map(([k, t]) => h("button", { "data-tab": k, onclick: () => { tab = k; renderTab(); } }, t)));
  main.append(h("div", { class: "small" }, h("a", { href: "#/runs" }, "← All runs")), head, tiles, tabs, content);

  function renderHead() {
    const st = detail.status, run = detail.run || {};
    head.replaceChildren(h("div", { class: "row", style: { marginTop: "6px" } }, h("h1", {}, detail.name), badge(st.state), h("div", { class: "spacer" }),
      detail.checkpoints.length ? h("button", { class: "primary", onclick: () => location.hash = `#/watch?run=${encodeURIComponent(id)}&mode=policy` }, "Watch latest policy") : null,
      ["running", "stalled"].includes(st.state) ? h("button", { class: "danger", onclick: async () => { if (confirm("Stop this run? It saves a final checkpoint first.")) { await post(`/api/runs/${encodeURIComponent(id)}/stop`); } } }, "Stop run") : null,
      st.state !== "running" && detail.checkpoints.length && !st.legacy ? h("button", { title: "Continue training from the latest checkpoint", onclick: async () => {
        const t = prompt("Continue training until how many total steps?", String(Math.round((st.total_steps || st.steps) * 2))); if (!t) return;
        const r = await post(`/api/runs/${encodeURIComponent(id)}/resume`, { total_steps: +t }); if (!r.resumed) alert("Could not resume this run."); } }, "Resume") : null,
      st.state !== "running" ? h("button", { class: "danger", onclick: async () => { if (!confirm("Delete this run? It is moved to runs/.trash, so you can still restore it by hand.")) return;
        const r = await post(`/api/runs/${encodeURIComponent(id)}/delete`); if (r.deleted) location.hash = "#/runs"; } }, "Delete") : null),
      h("div", { class: "muted small" }, [run.preset && `started in ${run.preset}`, run.host, run.device, run.git && `commit ${run.git}`, run.created && new Date(run.created * 1000).toLocaleString()].filter(Boolean).join(" · ")), ...[phaseLine(st, run)].filter(Boolean));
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

  function phaseLine(st, run) {
    if (!st.phase) return null;
    const phases = (run.curriculum || {}).phases || {}, order = (run.curriculum || {}).order || Object.keys(phases);
    const sel = h("select", {}, ...order.map(p => { const o = h("option", {}, p); o.selected = p === st.phase; return o; }));
    const arenas = (st.arenas || []).map(a => `${a.arenas} × ${SCEN[a.scenario] || a.scenario}`).join(", ");
    return h("div", { class: "card", style: { margin: "10px 0", padding: "10px 14px" } },
      h("div", { class: "row" }, h("b", {}, `Phase ${order.indexOf(st.phase) + 1} of ${order.length}: ${st.phase}`), h("span", { class: "muted small" }, `since ${fmtSteps(st.phase_started || 0)} steps`), h("div", { class: "spacer" }),
        st.state === "running" ? h("span", { class: "row small", style: { gap: "6px" } }, "Change phase", sel, h("button", { onclick: async () => {
          if (sel.value === st.phase || !confirm(`Switch this run to ${sel.value}? The arenas are rebuilt at the next update.`)) return;
          const r = await post(`/api/runs/${encodeURIComponent(id)}/phase`, { phase: sel.value }); if (!r.ok) alert("Could not change the phase."); } }, "Apply")) : null),
      h("div", { class: "small", style: { marginTop: "4px" } }, st.phase_about || ""),
      h("div", { class: "small muted" }, "Arenas now: " + arenas),
      h("div", { class: "small muted" }, "Moves on when it " + (st.phase_gate || "") + ". See the Curriculum charts for progress."));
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
  const pcharts = {};
  async function renderProgress() {
    const ev = await api(`/api/runs/${encodeURIComponent(id)}/eval`);
    const cks = (ev.summary.checkpoints || []), bots = ev.summary.bots || {}, st = ev.status || {};
    const sig = JSON.stringify([cks.length, st.state, st.current, ev.pending]);
    if (content.dataset.kind === "progress" && content.dataset.sig === sig) return;
    content.dataset.kind = "progress"; content.dataset.sig = sig;
    const status = st.state === "running" ? `Evaluating checkpoint ${fmtSteps(st.current)} (${(st.done || 0) + 1} of ${st.total})…`
      : st.state === "failed" ? `The last evaluation failed: ${st.error || "see eval/log.txt in the run folder"}`
      : ev.pending ? `${ev.pending} checkpoint${ev.pending > 1 ? "s" : ""} waiting to be evaluated.` : cks.length ? "All checkpoints are evaluated." : "No checkpoints to evaluate yet.";
    const head = h("div", { class: "row" }, h("div", { class: "muted" }, status), h("div", { class: "spacer" }),
      h("button", { disabled: st.state === "running" || !ev.pending, onclick: async () => { await post(`/api/runs/${encodeURIComponent(id)}/eval`); content.dataset.sig = ""; renderProgress(); } }, "Evaluate now"),
      h("button", { disabled: st.state === "running" || !cks.length, title: "Throw away the results and evaluate every checkpoint again", onclick: async () => { if (confirm("Re-evaluate every checkpoint from scratch?")) { await post(`/api/runs/${encodeURIComponent(id)}/eval?redo=true`); content.dataset.sig = ""; renderProgress(); } } }, "Re-evaluate all"));
    const explain = h("div", { class: "small muted", style: { margin: "8px 0 14px" } }, "Each checkpoint plays fixed-seed arenas against earlier checkpoints, a scripted hunter and a scripted farmer. Tanks are ranked by score earned, and the rankings are turned into a rating (OpenSkill). A rating only means something relative to the others on the chart.");
    if (!cks.length) { content.replaceChildren(head, explain, h("div", { class: "empty" }, "No evaluation results yet.")); return; }
    const x = cks.map(c => c.step), flat = v => [[x[0], v], [x[x.length - 1], v]];
    const mk = (key, title, hint, series) => { const c = new LineChart({ title, hint }); c.set(series, 0); return c.el; };
    const grid = h("div", { class: "charts" },
      mk("r", "Strength rating", "Higher is stronger. Flat lines are the scripted bots' ratings, for reference.", [
        { name: "checkpoint", color: SERIES[0], points: cks.map(c => [c.step, c.rating]) },
        ...(bots["bot:hunter"] ? [{ name: "hunter bot", color: SERIES[1], points: flat(bots["bot:hunter"].rating) }] : []),
        ...(bots["bot:farmer"] ? [{ name: "farmer bot", color: SERIES[2], points: flat(bots["bot:farmer"].rating) }] : [])]),
      mk("s", "Score per minute in evaluation arenas", "Score earned by the checkpoint's tank and by the bots sharing its arenas.", [
        { name: "checkpoint", color: SERIES[0], points: cks.map(c => [c.step, c.score_per_min]) },
        { name: "hunter bot", color: SERIES[1], points: cks.map(c => [c.step, (c.bots_score_per_min || {})["bot:hunter"]]) },
        { name: "farmer bot", color: SERIES[2], points: cks.map(c => [c.step, (c.bots_score_per_min || {})["bot:farmer"]]) }]),
      mk("b", "Arenas where it out-scored both bots", "Share of evaluation arenas in which the checkpoint earned more than the hunter and the farmer.", [{ name: "share", color: SERIES[0], points: cks.map(c => [c.step, c.beat_bots]) }]),
      mk("k", "Kills and deaths per arena", "Tanks destroyed and lives lost by the checkpoint's tank in a 3-minute arena.", [
        { name: "kills", color: SERIES[0], points: cks.map(c => [c.step, c.kills]) }, { name: "deaths", color: SERIES[1], points: cks.map(c => [c.step, c.deaths]) }]));
    const table = h("div", { class: "card", style: { padding: "4px 6px", marginTop: "14px" } }, h("table", {}, h("thead", {}, h("tr", {}, ...["Checkpoint", "Rating", "Score/min", "Out-scored both bots", "Average place", "Kills / deaths", ""].map(t => h("th", {}, t)))),
      h("tbody", {}, ...[...cks].reverse().map(c => h("tr", {}, h("td", {}, fmtSteps(c.step) + " steps"), h("td", {}, `${c.rating.toFixed(1)} ± ${c.sigma.toFixed(1)}`), h("td", {}, fmtNum(c.score_per_min)),
        h("td", {}, Math.round(c.beat_bots * 100) + "%"), h("td", {}, c.placement.toFixed(1)), h("td", {}, `${fmtNum(c.kills)} / ${fmtNum(c.deaths)}`),
        h("td", { class: "num" }, c.replay ? h("button", { onclick: () => location.hash = `#/watch?mode=replay&file=${encodeURIComponent(c.replay)}` }, "Watch its evaluation game") : null))))));
    content.replaceChildren(head, explain, grid, table);
  }
  let notesDirty = false;
  function renderNotes() {
    if (content.dataset.kind === "notes") return;
    content.dataset.kind = "notes";
    const saved = h("span", { class: "small muted" });
    const ta = h("textarea", { placeholder: "What was this run for? What did you change? What did you learn?", oninput: () => { notesDirty = true; saved.textContent = "not saved"; } });
    ta.value = detail.notes || "";
    content.replaceChildren(ta, h("div", { class: "row", style: { marginTop: "8px" } }, h("button", { class: "primary", onclick: async () => { await api(`/api/runs/${encodeURIComponent(id)}/notes`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: ta.value }) }); notesDirty = false; saved.textContent = "saved"; } }, "Save notes"), saved));
  }
  function renderTab() {
    tabs.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.tab === tab));
    if (tab !== "charts") charts.clear();
    if (tab !== "progress" && tab !== "notes") content.dataset.kind = "";
    ({ charts: renderCharts, progress: renderProgress, table: renderTable, checkpoints: renderCheckpoints, notes: renderNotes, config: renderConfig, log: renderLog, events: renderEvents })[tab]();
  }
  async function poll() {
    const m = await api(`/api/runs/${encodeURIComponent(id)}/metrics?since=${rows.length}`);
    if (m.rows.length) rows = rows.concat(m.rows);
    detail = await api(`/api/runs/${encodeURIComponent(id)}`);
    renderHead();
    if (tab === "charts" && (m.rows.length || !charts.size)) renderCharts();
    else if (tab === "table" && m.rows.length) renderTable();
    else if (tab === "log") renderLog();
    else if (tab === "progress") renderProgress();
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
