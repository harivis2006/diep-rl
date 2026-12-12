// Small canvas line chart: thin lines, recessive grid, crosshair + tooltip, legend for 2+ series.
import { h, fmtNum, fmtSteps, cssVar } from "./util.js";

function niceTicks(lo, hi, n) {
  if (!(hi > lo)) { hi = lo + 1; lo = lo - 1; }
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toPrecision(12));
  return out;
}

export function ema(points, alpha) {
  if (alpha <= 0) return points;
  let m = null; const out = [];
  for (const [x, y] of points) {
    if (y == null) continue;
    m = m == null ? y : m * alpha + y * (1 - alpha);
    out.push([x, m]);
  }
  return out;
}

export class LineChart {
  // series: [{name, color (css var name), points: [[x, y], ...]}]
  constructor({ title, hint, xFmt = fmtSteps, xLabel = "steps" }) {
    this.xFmt = xFmt; this.xLabel = xLabel; this.series = []; this.smooth = 0; this.hoverX = null;
    this.nowEl = h("span", { class: "now" });
    this.legendEl = h("div", { class: "legend" });
    this.canvas = h("canvas");
    this.el = h("div", { class: "chart" }, h("h3", {}, title, this.nowEl), h("div", { class: "hint" }, hint || ""), this.legendEl, this.canvas);
    this.canvas.addEventListener("mousemove", e => this.onMove(e));
    this.canvas.addEventListener("mouseleave", () => { this.hoverX = null; document.getElementById("tooltip").hidden = true; this.draw(); });
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }
  set(series, smooth) {
    this.series = series; this.smooth = smooth ?? this.smooth;
    this.legendEl.replaceChildren(...(series.length > 1 ? series.map(s => h("span", {}, h("i", { style: { background: cssVar(s.color) } }), s.name)) : []));
    const last = series.length === 1 && series[0].points.length ? series[0].points[series[0].points.length - 1][1] : null;
    this.nowEl.textContent = last != null ? fmtNum(last) : "";
    this.draw();
  }
  draw() {
    const c = this.canvas, dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
    if (!W) return;
    if (c.width !== W * dpr) { c.width = W * dpr; c.height = H * dpr; }
    const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const P = { l: 46, r: 10, t: 8, b: 22 };
    const data = this.series.map(s => ({ ...s, raw: s.points.filter(p => p[1] != null), sm: ema(s.points, this.smooth) }));
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const s of data) for (const [x, y] of (this.smooth > 0 ? s.sm : s.raw)) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    g.font = "11px -apple-system, sans-serif"; g.fillStyle = cssVar("--text-3");
    if (!isFinite(x0)) { g.textAlign = "center"; g.fillText("no data yet", W / 2, H / 2); this.geom = null; return; }
    if (y0 === y1) { y0 -= Math.abs(y0) * 0.1 || 1; y1 += Math.abs(y1) * 0.1 || 1; }
    const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad;
    if (x0 === x1) x1 = x0 + 1;
    const X = x => P.l + (x - x0) / (x1 - x0) * (W - P.l - P.r), Y = y => H - P.b - (y - y0) / (y1 - y0) * (H - P.t - P.b);
    this.geom = { X, x0, x1, P, W, data };
    g.strokeStyle = cssVar("--grid"); g.lineWidth = 1; g.textAlign = "right"; g.textBaseline = "middle";
    for (const v of niceTicks(y0, y1, 4)) { const y = Math.round(Y(v)) + .5; g.beginPath(); g.moveTo(P.l, y); g.lineTo(W - P.r, y); g.stroke(); g.fillText(fmtNum(v), P.l - 6, y); }
    g.textAlign = "center"; g.textBaseline = "top";
    for (const v of niceTicks(x0, x1, 5)) g.fillText(this.xFmt(v), X(v), H - P.b + 6);
    for (const s of data) {
      const col = cssVar(s.color);
      const line = (pts, alpha, w) => { if (!pts.length) return; g.globalAlpha = alpha; g.strokeStyle = col; g.lineWidth = w; g.lineJoin = "round"; g.beginPath(); pts.forEach(([x, y], i) => i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))); g.stroke(); g.globalAlpha = 1; };
      if (this.smooth > 0) { line(s.raw, 0.22, 1); line(s.sm, 1, 2); } else line(s.raw, 1, 2);
      if (s.raw.length === 1) { g.fillStyle = col; g.beginPath(); g.arc(X(s.raw[0][0]), Y(s.raw[0][1]), 4, 0, 7); g.fill(); }
    }
    if (this.hoverX != null) {
      const x = X(this.hoverX); g.strokeStyle = cssVar("--text-3"); g.lineWidth = 1; g.beginPath(); g.moveTo(x + .5, P.t); g.lineTo(x + .5, H - P.b); g.stroke();
      for (const s of data) { const p = nearest(this.smooth > 0 ? s.sm : s.raw, this.hoverX); if (!p) continue; g.fillStyle = cssVar(s.color); g.strokeStyle = cssVar("--surface"); g.lineWidth = 2; g.beginPath(); g.arc(X(p[0]), Y(p[1]), 4, 0, 7); g.fill(); g.stroke(); }
    }
  }
  onMove(e) {
    if (!this.geom) return;
    const { x0, x1, P, W, data } = this.geom, r = this.canvas.getBoundingClientRect();
    const fx = Math.min(1, Math.max(0, (e.clientX - r.left - P.l) / (W - P.l - P.r)));
    const target = x0 + fx * (x1 - x0);
    let best = null;
    for (const s of data) { const p = nearest(s.raw, target); if (p && (best == null || Math.abs(p[0] - target) < Math.abs(best - target))) best = p[0]; }
    if (best == null) return;
    this.hoverX = best; this.draw();
    const tip = document.getElementById("tooltip");
    tip.replaceChildren(h("div", { class: "t" }, `${this.xFmt(best)} ${this.xLabel}`), ...data.map(s => {
      const p = nearest(this.smooth > 0 ? s.sm : s.raw, best);
      return h("div", { class: "r" }, h("i", { style: { background: cssVar(s.color) } }), s.name, h("b", {}, p ? fmtNum(p[1]) : "–"));
    }));
    tip.hidden = false;
    const tw = tip.offsetWidth; tip.style.left = Math.min(window.innerWidth - tw - 8, e.clientX + 14) + "px"; tip.style.top = (e.clientY + 14) + "px";
  }
}
function nearest(pts, x) {
  if (!pts.length) return null;
  let lo = 0, hi = pts.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (pts[m][0] < x) lo = m; else hi = m; }
  return Math.abs(pts[lo][0] - x) <= Math.abs(pts[hi][0] - x) ? pts[lo] : pts[hi];
}
