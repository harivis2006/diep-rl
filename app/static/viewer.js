// Game viewer: draws the arena streamed from the server and sends controls back.
import { $, h, api, fmtNum, fmtSteps, cssVar } from "./util.js";

const HDR = 12;
const KIND = { TANK: 1, BULLET: 2, TRAP: 3, DRONE: 4, SHAPE: 5, SWARM: 6, NECRO: 7, MINION: 8, ROCKET: 9, SKIMMER: 10 };
const SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16];

export async function watchPage(main, q) {
  const meta = await api("/api/meta");
  const [runs, replays] = await Promise.all([api("/api/runs"), api("/api/replays")]);
  const P = Object.fromEntries(meta.pl_cols.map((c, i) => [c, i]));
  const NPL = meta.pl_cols.length;

  // ---- state ----
  let ws, info = null, frame = null, prev = null, frameAt = 0, frameGap = 40, cols = {}, NC = 17;
  let follow = 0, overview = false, zoomMul = 1, pan = { x: 0, y: 0 }, cam = { x: 0, y: 0, s: 0.2 };
  let speed = 1, paused = false, showObs = true, insight = null, ended = false, notice = "";
  const keys = new Set(); let mouse = { x: 0, y: 0, l: false, r: false }, lastInput = "";
  const colors = {}; for (const n of ["bg", "out", "grid", "text", "barrel", "line", "agent", "bot", "human", "random", "rival", "square", "triangle", "pentagon", "crasher"]) colors[n] = cssVar("--g-" + n);

  // ---- layout ----
  const canvas = h("canvas", { tabindex: 0 });
  const hud = h("div", { class: "hud" }, "Choose what to watch and press Start.");
  const btn = (label, title, fn) => h("button", { title, onclick: fn }, label);
  const bPause = btn("Pause", "Space", () => setPaused(!paused));
  const bStep = btn("Step", "Advance one tick (.)", () => { setPaused(true); send({ type: "step" }); });
  const bSlow = btn("−", "Slower ([)", () => setSpeed(-1)), bFast = btn("+", "Faster (])", () => setSpeed(1));
  const speedLbl = h("button", { disabled: true }, "1×");
  const bPrev = btn("◀", "Previous player (Shift+Tab)", () => setFollow(follow - 1)), bNext = btn("▶", "Next player (Tab)", () => setFollow(follow + 1));
  const bOver = btn("Whole map", "Toggle whole-map view (O)", () => setOverview(!overview));
  // timeline: every watched game can be rewound, because the server keeps the actions and the simulator is deterministic
  let scrubbing = false;
  const timeline = h("input", { type: "range", min: 0, max: 1, value: 0, title: "Drag to rewind or jump ahead",
    oninput: () => { scrubbing = true; }, onchange: () => { send({ type: "seek", pos: +timeline.value }); scrubbing = false; } });
  const timeLbl = h("span", { class: "time" }, "0:00");
  const bRestart = btn("⏮", "Back to the start", () => send({ type: "seek", pos: 0 }));
  const bSave = btn("Save", "Save this game as a recording", () => { const name = prompt("Name for this recording", "game"); if (name != null) send({ type: "save", name }); });
  const seekBox = h("span", { style: { display: "none", alignItems: "center", gap: "6px" } }, bRestart, timeline, timeLbl, bSave);
  const controls = h("div", { class: "controls" }, bPause, bStep, bSlow, speedLbl, bFast, seekBox, bPrev, bNext, bOver);
  // ---- play-mode overlay laid out like the game client: score and level bars, stat upgrades, tank upgrades ----
  const STAT_COLORS = ["#e6b17e", "#e07ac6", "#9a7ef0", "#6f9cf0", "#f0d46f", "#e86f6f", "#8be07a", "#7ee0d6"];
  const phStats = meta.stat_names.map((n, i) => {
    const fill = h("i", { style: { background: STAT_COLORS[i] } }), val = h("span", { class: "v" });
    const plus = h("button", { title: `Upgrade ${n} (key ${i + 1})`, onclick: e => { e.stopPropagation(); send({ type: "upgrade_stat", stat: i }); canvas.focus(); } }, "+");
    const row = h("div", { class: "ph-stat" }, h("div", { class: "bar" }, fill, h("span", { class: "lbl" }, n), h("span", { class: "key" }, `[${i + 1}]`)), val, plus);
    return { row, fill, val, plus };
  });
  const phPoints = h("div", { class: "ph-points" });
  const phStatBox = h("div", { class: "ph-stats" }, phPoints, ...phStats.map(x => x.row));
  const phUps = h("div", { class: "ph-ups" });
  const phScore = h("div", { class: "ph-bar score" }, h("i"), h("span"));
  const phLevel = h("div", { class: "ph-bar level" }, h("i"), h("span"));
  const phName = h("div", { class: "ph-name" });
  const phBottom = h("div", { class: "ph-bottom" }, phName, phScore, phLevel);
  const phDead = h("div", { class: "ph-dead" }, "You were destroyed — respawning…");
  const playHud = h("div", { class: "playhud", style: { display: "none" } }, phUps, phStatBox, phBottom, phDead);
  let phUpsKey = "";
  function tankIcon(t, px) {
    const c = h("canvas", { width: px * 2, height: px * 2, style: { width: px + "px", height: px + "px" } }), g = c.getContext("2d");
    g.scale(2, 2); g.translate(px / 2, px / 2); const k = px / 260;
    g.fillStyle = "#999"; g.strokeStyle = "#555"; g.lineWidth = 2;
    for (const b of t.barrels || []) { g.save(); g.rotate(b.angle); g.translate(0, b.offset * k); g.fillRect(0, -b.width * k / 2, b.size * k, b.width * k); g.strokeRect(0, -b.width * k / 2, b.size * k, b.width * k); g.restore(); }
    g.fillStyle = "#3fa9e0"; g.strokeStyle = "#2a7aa5"; g.beginPath(); g.arc(0, 0, t.base_size * k, 0, 7); g.fill(); g.stroke();
    return c;
  }
  function playHudUpdate() {
    const on = info && info.mode === "play" && info.human >= 0 && follow === info.human && frame;
    playHud.style.display = on ? "" : "none"; controls.style.display = on ? "none" : ""; hud.style.display = on ? "none" : "";
    if (!on) return;
    playHud.style.zoom = Math.max(0.55, Math.min(1, canvas.clientWidth / 1150, canvas.clientHeight / 700));
    const p = frame.p, fo = follow * NPL, td = meta.tanks[p[fo + P.tank]] || meta.tanks[0], alive = p[fo + P.ent] >= 0;
    const lvl = p[fo + P.level], score = p[fo + P.score], pts = p[fo + P.stats_avail], ls = meta.level_scores;
    phName.textContent = "you";
    phScore.lastChild.textContent = `Score: ${Math.round(score).toLocaleString()}`;
    let best = 0; for (let i = 0; i < frame.np; i++) best = Math.max(best, p[i * NPL + P.score]);
    phScore.firstChild.style.width = (best > 0 ? Math.min(1, score / best) * 100 : 0) + "%";
    const lo = ls[Math.min(lvl, ls.length - 1)], hi = ls[Math.min(lvl + 1, ls.length - 1)];
    phLevel.firstChild.style.width = (hi > lo ? Math.min(1, Math.max(0, (score - lo) / (hi - lo))) : 1) * 100 + "%";
    phLevel.lastChild.textContent = `Lvl ${lvl} ${td.name}`;
    phPoints.textContent = pts > 0 ? `×${pts}` : ""; phStatBox.classList.toggle("has", pts > 0);
    phStats.forEach((x, i) => { const v = p[fo + P["stat" + i]], lim = Math.max(p[fo + P["lim" + i]], 1);
      x.fill.style.width = (v / lim * 100) + "%"; x.val.textContent = v; x.plus.disabled = !(pts > 0 && v < lim && alive); });
    const ups = alive ? td.upgrades.map((u, idx) => ({ u, idx })).filter(x => meta.tanks[x.u] && meta.tanks[x.u].supported && meta.tanks[x.u].level_req <= lvl) : [];
    const key = p[fo + P.tank] + ":" + ups.map(x => x.u).join(",");
    if (key !== phUpsKey) { phUpsKey = key;
      phUps.replaceChildren(...(ups.length ? [h("div", { class: "ph-title" }, "Upgrades")] : []), ...ups.map((x, j) => h("button", { class: "ph-tank", style: { background: STAT_COLORS[(j + 3) % 8] }, title: meta.tanks[x.u].name,
        onclick: e => { e.stopPropagation(); send({ type: "upgrade_tank", idx: x.idx }); canvas.focus(); } }, tankIcon(meta.tanks[x.u], 56), h("span", {}, meta.tanks[x.u].name)))); }
    phDead.style.display = alive ? "none" : "";
  }
  const stage = h("div", { class: "stage" }, canvas, hud, controls, playHud);

  const sel = (opts, value) => { const s = h("select", {}, ...opts.map(([v, t]) => h("option", { value: v }, t))); if (value != null) s.value = value; return s; };
  const fMode = sel([["policy", "Watch a trained policy"], ["play", "Play it yourself"], ["bots", "Scripted bots only"], ["replay", "Replay a recording"]], q.mode || (runs.some(r => r.n_checkpoints) ? "policy" : "bots"));
  const withCk = runs.filter(r => r.n_checkpoints);
  const fRun = sel([["", "none (random actions)"], ...withCk.map(r => [r.id, r.name])], q.run || (withCk[0] || {}).id || "");
  const fCk = sel([["policy.pt", "Latest"]]);
  const fRival = sel([["", "none"], ...withCk.map(r => [r.id, r.name])], q.rival || "");
  const fRivalCk = sel([["policy.pt", "Latest"]]);
  const fArena = sel([["small", "Small (4,000 wide)"], ["duel", "Duel (2 tanks)"], ["duel_bot", "Duel vs one bot (pick type in Bots)"], ["medium", "Medium (8,000 wide)"], ["full", "Full FFA (22,300 wide)"]], q.arena || "small");
  const fBots = sel([["mixed", "Mixed"], ["farmer", "Farmers"], ["hunter", "Hunters"], ["random", "Random"], ["idle", "Idle"]]);
  const fSeed = h("input", { placeholder: "random", value: q.seed || "" });
  const fLevel = h("input", { type: "number", min: 1, max: 45, placeholder: "game rule (1)", value: q.level || "", title: "Level agents and you spawn at. 45 lets every tank class appear quickly." });
  const replayLabel = f => { const m = f.match(/^runs\/(.+)\/eval\/replays\/step_0*(\d+)\.rpl$/); return m ? `${m[1]}: evaluation at ${fmtSteps(+m[2])} steps` : f.replace(/^replays\//, "").replace(/\.rpl$/, ""); };
  const fReplay = sel(replays.length ? replays.map(r => [r.file, replayLabel(r.file)]) : [["", "no recordings found"]], q.file || undefined);
  const fGreedy = h("input", { type: "checkbox", style: { width: "auto" }, onchange: e => send({ type: "greedy", value: e.target.checked }) });
  const fObs = h("input", { type: "checkbox", style: { width: "auto" }, checked: true, onchange: e => { showObs = e.target.checked; } });
  const rows = { run: [h("div", {}, "Policy"), fRun], ck: [h("div", {}, "Checkpoint"), fCk], rival: [h("div", { title: "A second policy to play against the first: half the agents use each" }, "Versus"), fRival], rivalCk: [h("div", {}, "Its checkpoint"), fRivalCk], arena: [h("div", {}, "Arena"), fArena], bots: [h("div", {}, "Bots"), fBots], seed: [h("div", {}, "Seed"), fSeed], level: [h("div", {}, "Start level"), fLevel], replay: [h("div", {}, "Recording"), fReplay] };
  const setup = h("div", { class: "form" }, h("div", {}, "Mode"), fMode, ...Object.values(rows).flat());
  const startBtn = h("button", { class: "primary", onclick: start }, "Start");
  const pPlayer = h("div"), pInsight = h("div"), pBoard = h("div", { class: "lb" }), pBridge = h("div");
  async function bridge() {
    const b = await api("/api/bridge/status").catch(() => ({}));
    const live = b.time && Date.now() / 1000 - b.time < 5;
    pBridge.textContent = live ? `Connected: ${b.agents} agents playing on your diepcustom server with ${b.policy || "random actions"} (tick ${b.tick}).`
      : "To watch agents in the classic game client, run a diepcustom server with the bridge installed (see bridge/README.md). Not connected right now.";
  }
  bridge(); const bridgeTimer = setInterval(bridge, 3000);
  const side = h("div", { class: "side" },
    h("div", {}, h("h3", {}, "What to watch"), setup, h("div", { class: "row", style: { marginTop: "10px" } }, startBtn,
      h("label", { class: "small muted row", style: { gap: "4px" } }, fGreedy, "most-likely actions"), h("label", { class: "small muted row", style: { gap: "4px" } }, fObs, "show what it sees"))),
    h("div", {}, h("h3", {}, "Followed tank"), pPlayer), h("div", {}, h("h3", {}, "What the policy is thinking"), pInsight),
    h("div", {}, h("h3", {}, "Leaderboard"), pBoard),
    h("div", { class: "small muted" }, h("h3", { style: { color: "var(--text)" } }, "Classic client"), pBridge),
    h("div", { class: "keys" }, h("h3", {}, "Keys"), h("kbd", {}, "Tab"), " next tank · ", h("kbd", {}, "O"), " whole map · ", h("kbd", {}, "Space"), " pause · ", h("kbd", {}, "."), " step · ", h("kbd", {}, "["), h("kbd", {}, "]"), " speed · scroll to zoom · drag to pan. At normal zoom the view is exactly what the game client would show for that tank.",
      h("br"), "Playing: ", h("kbd", {}, "WASD"), " move · mouse aim · click fire · right-click repel/zoom · ", h("kbd", {}, "1"), "–", h("kbd", {}, "8"), " spend stat points"));
  main.append(h("div", { class: "watch" }, stage, side));

  function syncForm() {
    const m = fMode.value, show = (k, on) => rows[k].forEach(e => e.style.display = on ? "" : "none");
    show("run", m === "policy" || m === "play"); show("ck", (m === "policy" || m === "play") && fRun.value);
    show("rival", (m === "policy" || m === "play") && fRun.value); show("rivalCk", (m === "policy" || m === "play") && fRun.value && fRival.value);
    show("arena", m !== "replay"); show("bots", m !== "replay"); show("seed", m !== "replay"); show("level", m === "policy" || m === "play"); show("replay", m === "replay");
  }
  async function loadCks() {
    fCk.replaceChildren(h("option", { value: "policy.pt" }, "Latest"));
    if (!fRun.value) return syncForm();
    const d = await api(`/api/runs/${encodeURIComponent(fRun.value)}`);
    for (const c of [...d.checkpoints].reverse()) if (!c.latest) fCk.append(h("option", { value: c.file }, fmtSteps(c.step) + " steps"));
    if (q.ckpt && [...fCk.options].some(o => o.value === q.ckpt)) { fCk.value = q.ckpt; q.ckpt = null; }
    syncForm();
  }
  async function loadRivalCks() {
    fRivalCk.replaceChildren(h("option", { value: "policy.pt" }, "Latest"));
    if (fRival.value) { const d = await api(`/api/runs/${encodeURIComponent(fRival.value)}`); for (const c of [...d.checkpoints].reverse()) if (!c.latest) fRivalCk.append(h("option", { value: c.file }, fmtSteps(c.step) + " steps")); }
    if (q.rivalCkpt && [...fRivalCk.options].some(o => o.value === q.rivalCkpt)) { fRivalCk.value = q.rivalCkpt; q.rivalCkpt = null; }
    syncForm();
  }
  fMode.onchange = syncForm; fRun.onchange = loadCks; fRival.onchange = loadRivalCks;
  await loadCks(); await loadRivalCks();

  // ---- connection ----
  function send(m) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(m)); }
  function connect() {
    return new Promise((res, rej) => {
      ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/game`);
      ws.binaryType = "arraybuffer";
      ws.onopen = res; ws.onerror = rej;
      ws.onclose = () => { if (info && !ended) hud.textContent = "Disconnected from the server."; };
      ws.onmessage = ev => {
        if (typeof ev.data !== "string") { const f = new Float32Array(ev.data), nf = { h: f.subarray(0, HDR), e: f.subarray(HDR, HDR + f[1] * f[10]), p: f.subarray(HDR + f[1] * f[10]), n: f[1], np: f[2], idx: new Map() };
          for (let i = 0; i < nf.n; i++) nf.idx.set(nf.e[i * f[10] + 0], i * f[10]);
          const now = performance.now(); if (frame && now - frameAt < 400) frameGap = frameGap * 0.8 + (now - frameAt) * 0.2;
          prev = frame; frame = nf; frameAt = now; return; }
        const m = JSON.parse(ev.data);
        if (m.type === "start") { info = m; frame = prev = null; ended = false; insight = null; cols = Object.fromEntries(m.cols.map((c, i) => [c, i])); NC = m.cols.length; follow = Math.max(0, m.human); overview = false; zoomMul = 1; pan = { x: 0, y: 0 }; bOver.classList.remove("on"); send({ type: "follow", player: follow }); canvas.focus(); }
        else if (m.type === "insight") { insight = m; if (frame) { const te = frame.p[m.player * NPL + P.ent]; for (let i = 0; i < frame.n; i++) if (frame.e[i * NC + cols.id] === te) { m.x0 = frame.e[i * NC + cols.x]; m.y0 = frame.e[i * NC + cols.y]; } } }
        else if (m.type === "end") { ended = true; }
        else if (m.type === "seeked") { ended = false; prev = null; insight = null; }
        else if (m.type === "saved") { notice = "Saved as " + m.file; setTimeout(() => notice = "", 6000); api("/api/replays").then(rs => { const cur = fReplay.value; fReplay.replaceChildren(...rs.map(r => h("option", { value: r.file }, replayLabel(r.file)))); if (cur) fReplay.value = cur; }); }
        else if (m.type === "error") hud.textContent = "Error: " + m.message;
      };
    });
  }
  async function start() {
    if (!ws || ws.readyState !== 1) await connect();
    const m = { type: "start", mode: fMode.value, arena: fArena.value, bot_kind: fBots.value, seed: fSeed.value ? +fSeed.value : null, spawn_level: fLevel.value ? +fLevel.value : null };
    if (m.mode === "policy" || m.mode === "play") { m.run = fRun.value || null; m.checkpoint = fCk.value; if (fRival.value) { m.rival_run = fRival.value; m.rival_checkpoint = fRivalCk.value; } }
    if (m.mode === "replay") m.file = fReplay.value;
    speed = 1; paused = false; speedLbl.textContent = "1×"; bPause.textContent = "Pause";
    send(m); send({ type: "greedy", value: fGreedy.checked });
  }
  function setPaused(v) { paused = v; bPause.textContent = v ? "Resume" : "Pause"; send({ type: "pause", value: v }); }
  function setSpeed(d) { const i = Math.min(SPEEDS.length - 1, Math.max(0, SPEEDS.indexOf(speed) + d)); speed = SPEEDS[i]; speedLbl.textContent = speed + "×"; send({ type: "speed", value: speed }); }
  function setFollow(i) { if (!info) return; const n = info.names.length; follow = ((i % n) + n) % n; insight = null; pan = { x: 0, y: 0 }; if (overview) setOverview(false); send({ type: "follow", player: follow }); }
  function setOverview(v) { overview = v; bOver.classList.toggle("on", v); zoomMul = 1; pan = { x: 0, y: 0 }; }

  // ---- input ----
  const onKey = e => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    const k = e.key.toLowerCase();
    if (e.type === "keydown") {
      if (k === "tab") { e.preventDefault(); setFollow(follow + (e.shiftKey ? -1 : 1)); }
      else if (k === " ") { e.preventDefault(); setPaused(!paused); }
      else if (k === "o") setOverview(!overview);
      else if (k === ".") { setPaused(true); send({ type: "step" }); }
      else if (k === "[") setSpeed(-1); else if (k === "]") setSpeed(1);
      else if (info && info.human >= 0 && k >= "1" && k <= "8") send({ type: "upgrade_stat", stat: +k - 1 });
      keys.add(k);
    } else keys.delete(k);
  };
  window.addEventListener("keydown", onKey); window.addEventListener("keyup", onKey);
  let drag = null;
  canvas.addEventListener("mousemove", e => { const r = canvas.getBoundingClientRect(); mouse.x = e.clientX - r.left; mouse.y = e.clientY - r.top;
    if (drag && !(info && info.human >= 0 && !overview)) { pan.x -= (e.clientX - drag.x) / cam.s; pan.y -= (e.clientY - drag.y) / cam.s; drag = { x: e.clientX, y: e.clientY }; } });
  canvas.addEventListener("mousedown", e => { if (e.button === 0) { mouse.l = true; drag = { x: e.clientX, y: e.clientY }; } if (e.button === 2) mouse.r = true; canvas.focus(); });
  window.addEventListener("mouseup", e => { if (e.button === 0) { mouse.l = false; drag = null; } if (e.button === 2) mouse.r = false; });
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("wheel", e => { e.preventDefault(); zoomMul = Math.min(8, Math.max(0.15, zoomMul * Math.exp(-e.deltaY * 0.0015))); }, { passive: false });
  canvas.addEventListener("click", e => { // click a tank in whole-map view to follow it
    if (!overview || !frame) return; const wx = (mouse.x - canvas.clientWidth / 2) / cam.s + cam.x, wy = (mouse.y - canvas.clientHeight / 2) / cam.s + cam.y;
    let best = -1, bd = 400 / cam.s * 0.1 + 150;
    for (let i = 0; i < frame.np; i++) { const o = i * NPL; if (frame.p[o + P.ent] < 0) continue; const d = Math.hypot(frame.p[o + P.cam_x] - wx, frame.p[o + P.cam_y] - wy); if (d < bd) { bd = d; best = i; } }
    if (best >= 0) setFollow(best);
  });
  function sendInput() {
    if (!info || info.human < 0) return;
    const mvx = (keys.has("d") || keys.has("arrowright") ? 1 : 0) - (keys.has("a") || keys.has("arrowleft") ? 1 : 0);
    const mvy = (keys.has("s") || keys.has("arrowdown") ? 1 : 0) - (keys.has("w") || keys.has("arrowup") ? 1 : 0);
    const m = { type: "input", mvx, mvy, mx: (mouse.x - canvas.clientWidth / 2) / cam.s + cam.x, my: (mouse.y - canvas.clientHeight / 2) / cam.s + cam.y, fire: mouse.l || keys.has("e") ? 1 : 0, repel: mouse.r || keys.has("shift") ? 1 : 0 };
    const s = JSON.stringify(m); if (s !== lastInput) { lastInput = s; send(m); }
  }
  const inputTimer = setInterval(sendInput, 33);

  // ---- drawing ----
  const roleColor = i => colors[["human", "bot", "random", "rival"].includes(info.roles[i]) ? info.roles[i] : "agent"];
  const shapeColor = s => [colors.square, colors.triangle, colors.pentagon, colors.pentagon, colors.crasher, colors.crasher][s] || "#fff";
  function poly(g, x, y, r, n, rot) { g.beginPath(); for (let i = 0; i < n; i++) { const a = rot + i * 2 * Math.PI / n; i ? g.lineTo(x + Math.cos(a) * r, y + Math.sin(a) * r) : g.moveTo(x + Math.cos(a) * r, y + Math.sin(a) * r); } g.closePath(); }

  function draw() {
    raf = requestAnimationFrame(draw);
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    const g = canvas.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = colors.out; g.fillRect(0, 0, W, H);
    if (!frame || !info) return;
    const half = frame.h[3], p = frame.p, e = frame.e;
    // Draw one frame behind and blend between the last two server frames, as the game client does.
    const alpha = paused || ended ? 1 : Math.min(1, (performance.now() - frameAt) / Math.max(frameGap, 8));
    const pe = prev && prev.np === frame.np && prev.h[0] <= frame.h[0] ? prev : null;
    const lerp = (a, b) => a + (b - a) * alpha;
    const PX = o => { const j = pe ? pe.idx.get(e[o + cols.id]) : undefined, x = e[o + cols.x], y = e[o + cols.y];
      if (j === undefined || Math.abs(x - pe.e[j + cols.x]) + Math.abs(y - pe.e[j + cols.y]) > 500) return [x, y];
      return [lerp(pe.e[j + cols.x], x), lerp(pe.e[j + cols.y], y)]; };
    const fo = follow * NPL, alive = p[fo + P.ent] >= 0;
    const camJump = pe && Math.abs(pe.p[fo + P.cam_x] - p[fo + P.cam_x]) + Math.abs(pe.p[fo + P.cam_y] - p[fo + P.cam_y]) > 500;
    const fcx = pe && !camJump ? lerp(pe.p[fo + P.cam_x], p[fo + P.cam_x]) : p[fo + P.cam_x], fcy = pe && !camJump ? lerp(pe.p[fo + P.cam_y], p[fo + P.cam_y]) : p[fo + P.cam_y];
    const fov = Math.max(p[fo + P.fov], 0.05);
    // camera
    // The game client shows 1920/fov by 1080/fov units on a 16:9 window. Agents observe that same box.
    const scrHW = meta.view_half[0] / fov, scrHH = meta.view_half[1] / fov, fovHW = scrHW, fovHH = scrHH;
    if (overview) { cam.x = pan.x; cam.y = pan.y; cam.s = Math.min(W, H) / (half * 2 + 600) * zoomMul; }
    else { cam.x = fcx + pan.x; cam.y = fcy + pan.y; cam.s = fov * Math.max(W / 1920, H / 1080) * zoomMul; }
    const s = cam.s, SX = x => (x - cam.x) * s + W / 2, SY = y => (y - cam.y) * s + H / 2;
    const vw = W / 2 / s, vh = H / 2 / s;
    if (overview && zoomMul <= 1.01) send2({ type: "view", all: true }); else send2({ type: "view", x: cam.x, y: cam.y, hw: Math.max(vw, fovHW) + 300, hh: Math.max(vh, fovHH) + 300 });
    // arena
    g.fillStyle = colors.bg; g.fillRect(SX(-half), SY(-half), half * 2 * s, half * 2 * s);
    const step = s > 0.2 ? 50 : s > 0.07 ? 200 : s > 0.02 ? 1000 : 5000;
    g.strokeStyle = colors.grid; g.lineWidth = 1; g.beginPath();
    for (let x = Math.max(-half, Math.ceil((cam.x - vw) / step) * step); x <= Math.min(half, cam.x + vw); x += step) { g.moveTo(Math.round(SX(x)) + .5, Math.max(0, SY(-half))); g.lineTo(Math.round(SX(x)) + .5, Math.min(H, SY(half))); }
    for (let y = Math.max(-half, Math.ceil((cam.y - vh) / step) * step); y <= Math.min(half, cam.y + vh); y += step) { g.moveTo(Math.max(0, SX(-half)), Math.round(SY(y)) + .5); g.lineTo(Math.min(W, SX(half)), Math.round(SY(y)) + .5); }
    g.stroke();
    g.strokeStyle = "#3a4353"; g.lineWidth = 2; g.strokeRect(SX(-half), SY(-half), half * 2 * s, half * 2 * s);
    // entities: shapes, then projectiles, then tanks
    const lw = Math.max(1, 3.5 * s);
    const order = [KIND.SHAPE, KIND.TRAP, KIND.NECRO, KIND.DRONE, KIND.SWARM, KIND.BULLET, KIND.ROCKET, KIND.SKIMMER, KIND.MINION, KIND.TANK];
    const PB = meta.projectile_barrels || {};
    for (const kind of order) for (let i = 0; i < frame.n; i++) {
      const o = i * NC; if (e[o + cols.kind] !== kind) continue;
      const [wx, wy] = PX(o), x = SX(wx), y = SY(wy), r = Math.max(e[o + cols.size] * s, kind === KIND.TANK ? 4 : 0.8);
      if (x < -r - 60 || x > W + r + 60 || y < -r - 60 || y > H + r + 60) continue;
      const df = e[o + cols.death_frame], pl = e[o + cols.player];
      // your own barrel follows the mouse at once, as in the game client
      const ang = kind === KIND.TANK && pl === info.human && !overview && df < 0 ? Math.atan2(mouse.y - y, mouse.x - x) : e[o + cols.angle];
      let a = df >= 0 ? Math.max(0, df / 5) * 0.8 : 1;
      g.lineWidth = lw; g.strokeStyle = colors.line; g.lineJoin = "round";
      if (kind === KIND.SHAPE) {
        const sh = e[o + cols.shape]; g.globalAlpha = a; g.fillStyle = e[o + cols.shiny] ? "#eaff6b" : shapeColor(sh);
        poly(g, x, y, r * Math.SQRT2, e[o + cols.sides], ang); /* drawn by vertex radius = collision size x sqrt(2), as the game client does */ g.fill(); g.stroke();
      } else if (kind === KIND.TANK) {
        const po = pl * NPL, td = meta.tanks[p[po + P.tank]] || meta.tanks[0], sc = e[o + cols.size] / td.base_size, col = roleColor(pl);
        const op = e[o + cols.opacity]; a *= Math.max(op, 0.18);
        if (e[o + cols.flashing] && Math.floor(performance.now() / 160) % 2) a *= 0.45;
        g.globalAlpha = a; g.fillStyle = colors.barrel;
        for (const b of td.barrels) {
          const ba = ang + b.angle, len = (b.size * sc + b.distance) * s, wd = b.width * sc * s, off = b.offset * sc * s;
          g.save(); g.translate(x - Math.sin(ba) * off, y + Math.cos(ba) * off); g.rotate(ba); g.beginPath();
          if (b.type === 2) { g.moveTo(0, -wd * 0.35); g.lineTo(len, -wd / 2); g.lineTo(len, wd / 2); g.lineTo(0, wd * 0.35); g.closePath(); }
          else if (b.type === 1) { g.rect(0, -wd / 2, len * 0.72, wd); g.moveTo(len * 0.72, -wd / 2); g.lineTo(len, -wd * 0.85); g.lineTo(len, wd * 0.85); g.lineTo(len * 0.72, wd / 2); }
          else g.rect(0, -wd / 2, len, wd);
          g.fill(); g.stroke(); g.restore();
        }
        g.fillStyle = col;
        if (td.sides === 4) poly(g, x, y, r * 1.1, 4, ang + Math.PI / 4); else if (td.sides === 16) poly(g, x, y, r * 1.06, 8, ang); else { g.beginPath(); g.arc(x, y, r, 0, 7); }
        g.fill(); g.stroke();
        const nt = p[po + P.n_turrets], tu = td.turrets;
        if (nt > 0 && tu) for (let i = 0; i < nt && i < 5; i++) {   // auto turrets
          const pa = 2 * Math.PI * i / tu.count + p[po + P.turret_rot], tx = tu.ring ? x + Math.cos(pa) * tu.offset * r : x, ty = tu.ring ? y + Math.sin(pa) * tu.offset * r : y;
          const ta = p[po + P["turret_angle" + i]], len = tu.barrel_size * sc * s, wd = tu.barrel_width * sc * s;
          g.fillStyle = colors.barrel; g.save(); g.translate(tx, ty); g.rotate(ta); g.beginPath(); g.rect(0, -wd / 2, len, wd); g.fill(); g.stroke(); g.restore();
          g.beginPath(); g.arc(tx, ty, tu.base_size * sc * s, 0, 7); g.fill(); g.stroke();
        }
        if (pl === follow && !overview) { g.globalAlpha = 0.9; g.strokeStyle = "#fff"; g.lineWidth = 1.5; g.setLineDash([4, 4]); g.beginPath(); g.arc(x, y, r + 7, 0, 7); g.stroke(); g.setLineDash([]); }
        if (df < 0) { g.globalAlpha = Math.max(a, 0.5); g.fillStyle = colors.text; g.textAlign = "center"; g.font = `600 ${Math.max(10, Math.min(15, 26 * s))}px -apple-system, sans-serif`;
          g.fillText(overview ? info.names[pl] : `${info.names[pl]} · ${td.name} ${p[po + P.level]}`, x, y - r - 9); }
      } else {
        g.globalAlpha = a; g.fillStyle = pl >= 0 ? roleColor(pl) : "#ccc";
        const pb = PB[kind === KIND.MINION ? "minion" : kind === KIND.ROCKET ? "rocket" : kind === KIND.SKIMMER ? "skimmer" : ""];
        if (pb) { const col = g.fillStyle; g.fillStyle = colors.barrel; for (const b of pb) { const len = r * 1.9, wd = len * b.width / b.size; g.save(); g.translate(x, y); g.rotate(ang + b.angle); g.beginPath(); g.rect(0, -wd / 2, len, wd); g.fill(); g.stroke(); g.restore(); } g.fillStyle = col; }
        if (kind === KIND.BULLET || pb) { g.beginPath(); g.arc(x, y, r, 0, 7); } else if (kind === KIND.DRONE || kind === KIND.SWARM) poly(g, x, y, r * Math.SQRT2, 3, ang); else if (kind === KIND.NECRO) poly(g, x, y, r * Math.SQRT2, 4, ang); else { g.beginPath(); for (let k = 0; k < 6; k++) { const aa = ang + k * Math.PI / 3, rr = k % 2 ? r * 0.55 : r * 1.25; k ? g.lineTo(x + Math.cos(aa) * rr, y + Math.sin(aa) * rr) : g.moveTo(x + Math.cos(aa) * rr, y + Math.sin(aa) * rr); } g.closePath(); }
        g.fill(); g.stroke();
      }
      const hp = e[o + cols.health], mh = e[o + cols.max_health];
      if ((kind === KIND.TANK || kind === KIND.SHAPE) && df < 0 && hp < mh - 0.01 && r > 4) {
        const bw = Math.max(18, r * 1.9), bx = x - bw / 2, by = y + r + 7; g.globalAlpha = 0.9; g.fillStyle = "#0b0d11"; g.fillRect(bx - 1, by - 1, bw + 2, 6);
        g.fillStyle = hp / mh > 0.5 ? "#6fdc6f" : hp / mh > 0.25 ? "#f0c040" : "#f06060"; g.fillRect(bx, by, bw * Math.max(0, hp / mh), 4);
      }
    }
    g.globalAlpha = 1;
    // what the followed tank can see, and what its policy observed
    const box = (hw, hh, label, col) => { g.strokeStyle = col; g.lineWidth = 1; g.setLineDash([8, 6]); g.strokeRect(SX(fcx - hw), SY(fcy - hh), hw * 2 * s, hh * 2 * s); g.setLineDash([]);
      g.fillStyle = col; g.font = "11px -apple-system, sans-serif"; g.textAlign = "left"; g.fillText(label, SX(fcx - hw) + 6, SY(fcy - hh) + 14); };
    if (showObs || overview || zoomMul < 0.99) box(scrHW, scrHH, info.roles[follow] === "human" ? "a 16:9 screen" : "what this tank can see (a player's 16:9 screen)", "rgba(255,255,255,.45)");
    if (alive && insight && insight.player === follow) {
      const te = p[fo + P.ent]; let tx = null, ty = null, tr = 50;
      const to = frame.idx.get(te); if (to !== undefined) { [tx, ty] = PX(to); tr = e[to + cols.size]; }
      if (tx != null) {
        const aim = insight.probs[1].slice(0, 32), R0 = (tr + 26) * s, n = aim.length, mx = Math.max(...aim);
        g.fillStyle = "rgba(77,163,255,.55)";
        for (let k = 0; k < n; k++) { const a0 = (k - 0.5) * 2 * Math.PI / n, a1 = (k + 0.5) * 2 * Math.PI / n, len = 46 * s * (aim[k] / mx) + 1; g.beginPath(); g.arc(SX(tx), SY(ty), R0, a0 + 0.02, a1 - 0.02); g.arc(SX(tx), SY(ty), R0 + len, a1 - 0.02, a0 + 0.02, true); g.closePath(); g.fill(); }
        if (showObs) { g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 1;
          for (const [kind, dx, dy] of insight.seen) { const rr = (kind === "tank" ? 70 : kind === "shape" ? 48 : 22) * s; g.beginPath(); g.arc(SX(insight.x0 + dx), SY(insight.y0 + dy), Math.max(4, rr), 0, 7); g.stroke(); } }
        g.strokeStyle = "rgba(255,255,255,.7)"; g.lineWidth = 1; g.beginPath(); g.moveTo(SX(tx), SY(ty)); g.lineTo(SX(p[fo + P.mx]), SY(p[fo + P.my])); g.stroke();
        g.beginPath(); g.arc(SX(p[fo + P.mx]), SY(p[fo + P.my]), 4, 0, 7); g.stroke();
      }
    }
    // minimap
    const mm = 150, mx0 = W - mm - 14, my0 = H - mm - 14, ms = mm / (half * 2);
    g.fillStyle = "rgba(0,0,0,.55)"; g.fillRect(mx0 - 4, my0 - 4, mm + 8, mm + 8); g.strokeStyle = "#3a4353"; g.strokeRect(mx0, my0, mm, mm);
    for (let i = 0; i < frame.np; i++) { const o = i * NPL; if (p[o + P.ent] < 0) continue; g.fillStyle = roleColor(i); const r = i === follow ? 4 : 2.5; g.beginPath(); g.arc(mx0 + (p[o + P.cam_x] + half) * ms, my0 + (p[o + P.cam_y] + half) * ms, r, 0, 7); g.fill(); if (i === follow) { g.strokeStyle = "#fff"; g.lineWidth = 1; g.stroke(); } }
    g.strokeStyle = "rgba(255,255,255,.6)"; g.lineWidth = 1; { const x0 = Math.max(0, (cam.x - vw + half) * ms), y0 = Math.max(0, (cam.y - vh + half) * ms), x1 = Math.min(mm, (cam.x + vw + half) * ms), y1 = Math.min(mm, (cam.y + vh + half) * ms); if (x1 > x0 && y1 > y0) g.strokeRect(mx0 + x0, my0 + y0, x1 - x0, y1 - y0); }
    hud.textContent = `${info.mode === "replay" ? "Replay" : info.mode === "play" ? "You are playing" : info.mode === "bots" ? "Scripted bots" : info.policy || "Random actions"} · tick ${frame.h[0]} (${fmtNum(frame.h[0] / 25)} s) · ${frame.h[7]} entities · seed ${info.seed}${ended ? " · end of recording (drag the timeline to rewind)" : ""}${notice ? " · " + notice : ""}`;
    // timeline
    seekBox.style.display = info.can_seek ? "inline-flex" : "none";
    const pos = frame.h[8], total = Math.max(frame.h[11], pos, 1), secs = n => { const t = Math.round(n * info.frameskip / 25); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; };
    if (!scrubbing) { timeline.max = total; timeline.value = pos; }
    timeLbl.textContent = `${secs(scrubbing ? +timeline.value : pos)} / ${secs(total)}`;
  }
  let lastView = "", lastViewAt = 0;
  function send2(m) { const s = JSON.stringify(m.all ? m : { ...m, x: Math.round(m.x / 50), y: Math.round(m.y / 50), hw: Math.round(m.hw / 50), hh: Math.round(m.hh / 50) }); const now = performance.now(); if (s !== lastView && now - lastViewAt > 60) { lastView = s; lastViewAt = now; send(m); } }

  // ---- side panels (5 times a second) ----
  function panels() {
    if (!frame || !info) return;
    const p = frame.p, fo = follow * NPL, td = meta.tanks[p[fo + P.tank]] || meta.tanks[0], alive = p[fo + P.ent] >= 0;
    const lvl = p[fo + P.level], score = p[fo + P.score];
    const statRows = meta.stat_names.map((n, i) => { const v = p[fo + P["stat" + i]], lim = p[fo + P["lim" + i]];
      return h("div", { class: "statbar" }, h("span", {}, `${i + 1}. ${n}`), h("div", { class: "pips" }, ...Array.from({ length: Math.max(lim, 1) }, (_, k) => h("i", { class: k < v ? "f" : "" }))), h("span", {}, v)); });
    const ups = info.human === follow ? td.upgrades.map((u, idx) => ({ u, idx })).filter(x => meta.tanks[x.u] && meta.tanks[x.u].supported && meta.tanks[x.u].level_req <= lvl) : [];
    pPlayer.replaceChildren(h("div", { class: "row" }, h("b", {}, info.names[follow]), h("span", { class: "muted small" }, info.roles[follow]), h("div", { class: "spacer" }), h("span", { class: "small muted" }, alive ? "" : "respawning…")),
      h("div", { class: "small", style: { margin: "4px 0 8px" } }, `${td.name} · level ${lvl} · score ${fmtNum(score)} · ${p[fo + P.kills]} kills · alive ${fmtNum(p[fo + P.life_ticks] / 25)} s`),
      ...statRows, h("div", { class: "small muted", style: { marginTop: "4px" } }, `${p[fo + P.stats_avail]} stat points unspent`),
      ...(ups.length ? [h("div", { class: "row", style: { marginTop: "8px", gap: "6px" } }, h("span", { class: "small muted" }, "Upgrade to"), ...ups.map(x => h("button", { onclick: () => send({ type: "upgrade_tank", idx: x.idx }) }, meta.tanks[x.u].name)))] : []));
    if (insight && insight.player === follow) {
      const bar = (label, v) => h("div", { class: "pbar" }, h("span", {}, label), h("div", { class: "b" }, h("i", { style: { width: (v * 100).toFixed(0) + "%" } })), h("span", { class: "num" }, (v * 100).toFixed(0) + "%"));
      const mv = ["stay", "→", "↘", "↓", "↙", "←", "↖", "↑", "↗"], pr = insight.probs;
      const top = (arr, names, n) => arr.map((v, i) => [v, names[i]]).sort((a, b) => b[0] - a[0]).slice(0, n);
      pInsight.replaceChildren(h("div", { class: "small", style: { marginBottom: "6px" } }, `Expected future reward ${fmtNum(insight.value)} · last reward ${fmtNum(insight.reward)}`),
        h("div", { class: "small muted" }, "Move"), ...top(pr[0], mv, 3).map(([v, n]) => bar(n, v)),
        h("div", { class: "small muted", style: { marginTop: "4px" } }, "Other choices"), bar("fire", pr[3][1]), bar("right-click", pr[4][1]),
        bar("spend stat", 1 - pr[5][0]), bar("upgrade tank", 1 - pr[6][0]),
        h("div", { class: "small muted", style: { marginTop: "6px" } }, `Blue ring around the tank = aim probabilities. It currently observes ${insight.seen.length} entities.`));
    } else pInsight.replaceChildren(h("div", { class: "small muted" }, info.roles[follow] === "agent" && info.policy ? "Waiting for the next decision…" : "Follow a tank driven by a trained policy to see its action probabilities and value estimate."));
    const board = []; for (let i = 0; i < frame.np; i++) board.push([p[i * NPL + P.score], i]);
    board.sort((a, b) => b[0] - a[0]);
    let versus = null;
    if (info.versus) { const tot = { agent: 0, rival: 0 }; for (let i = 0; i < frame.np; i++) if (tot[info.roles[i]] !== undefined) tot[info.roles[i]] += p[i * NPL + P.total_gain];
      versus = h("div", { class: "small", style: { marginBottom: "6px", cursor: "default", display: "block" } }, `Score earned so far: A ${fmtNum(tot.agent)} · B ${fmtNum(tot.rival)}`); }
    pBoard.replaceChildren(...(versus ? [versus] : []), ...board.slice(0, 12).map(([sc, i], r) => h("div", { class: i === follow ? "on" : "", onclick: () => setFollow(i) }, h("span", { class: "muted" }, r + 1), h("span", {}, h("span", { style: { display: "inline-block", width: "8px", height: "8px", borderRadius: "50%", background: roleColor(i), marginRight: "6px" } }), info.names[i]),
      h("span", { class: "muted" }, (meta.tanks[p[i * NPL + P.tank]] || {}).name || ""), h("span", {}, fmtNum(sc)))));
  }
  const panelTimer = setInterval(panels, 200);
  const hudTimer = setInterval(playHudUpdate, 100);

  let raf = requestAnimationFrame(draw);
  syncForm();
  if (q.mode || q.run || q.file) start().catch(e => hud.textContent = "Could not connect: " + e.message);
  return () => { cancelAnimationFrame(raf); clearInterval(panelTimer); clearInterval(hudTimer); clearInterval(inputTimer); clearInterval(bridgeTimer); window.removeEventListener("keydown", onKey); window.removeEventListener("keyup", onKey); if (ws) ws.close(); };
}
