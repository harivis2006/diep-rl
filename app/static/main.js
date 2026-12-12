import { $, h, api, fmtNum } from "./util.js";
import { runsPage, runPage, comparePage } from "./runs.js";
import { watchPage } from "./viewer.js";

let cleanup = null;
async function route() {
  if (cleanup) { try { cleanup(); } catch (e) { console.error(e); } cleanup = null; }
  document.getElementById("tooltip").hidden = true;
  const [path, query] = (location.hash.slice(1) || "/runs").split("?");
  const q = Object.fromEntries(new URLSearchParams(query || ""));
  const parts = path.split("/").filter(Boolean);
  const main = $("#main");
  main.className = parts[0] === "watch" ? "full" : "";
  main.replaceChildren();
  document.querySelectorAll("[data-nav]").forEach(a => a.classList.toggle("on", a.dataset.nav === (parts[0] === "run" ? "runs" : parts[0])));
  try {
    if (parts[0] === "run" && parts[1]) cleanup = await runPage(main, decodeURIComponent(parts[1]), q);
    else if (parts[0] === "watch") cleanup = await watchPage(main, q);
    else if (parts[0] === "compare") cleanup = await comparePage(main, q);
    else cleanup = await runsPage(main);
  } catch (e) {
    main.replaceChildren(h("div", { class: "empty" }, "Something went wrong: " + e.message));
    console.error(e);
  }
}
window.addEventListener("hashchange", route);
route();

async function sys() {
  try {
    const s = await api("/api/system");
    const parts = [`CPU ${Math.round(s.cpu)}%`, `RAM ${(s.mem_used / 2 ** 30).toFixed(1)}/${(s.mem_total / 2 ** 30).toFixed(0)} GB`];
    for (const g of s.gpus || []) parts.push(`${g.name.replace("NVIDIA GeForce ", "")} ${Math.round(g.util)}% · ${fmtNum(g.mem_used / 1024)}/${fmtNum(g.mem_total / 1024)} GB`);
    $("#sys").replaceChildren(...parts.map(p => h("span", {}, p)));
  } catch { $("#sys").textContent = "server unreachable"; }
}
sys(); setInterval(sys, 4000);
