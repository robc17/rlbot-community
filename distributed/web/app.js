"use strict";
// The public dashboard. Everything comes from /live.json, rebuilt by dashboard.py every 30 s.

const REFRESH_MS = 30000;
const SLOTS = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7"];
const NS = "http://www.w3.org/2000/svg";
let data = null, range = 0, logKind = "all", logShown = 40;
const colorOf = new Map();  // entity -> slot, fixed by first appearance so colors never follow rank

// ---------------------------------------------------------------- formatting
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const nf = new Intl.NumberFormat();
function big(n) {
  if (n == null) return "–";
  const a = Math.abs(n);
  if (a >= 1e12) return (n / 1e12).toFixed(2) + "T";
  if (a >= 1e9) return (n / 1e9).toFixed(a >= 1e11 ? 0 : 2) + "B";
  if (a >= 1e6) return (n / 1e6).toFixed(a >= 1e8 ? 0 : 1) + "M";
  if (a >= 1e4) return (n / 1e3).toFixed(0) + "k";
  if (a >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return nf.format(Math.round(n * 100) / 100);
}
function ago(t) {
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 90) return Math.round(s) + " s ago";
  if (s < 5400) return Math.round(s / 60) + " min ago";
  if (s < 172800) return Math.round(s / 3600) + " h ago";
  return Math.round(s / 86400) + " days ago";
}
// How long since t, in one unit: 33m, 21h, 2d.
function lasted(t) {
  const m = Math.max(0, Math.floor((Date.now() / 1000 - t) / 60));
  return m < 60 ? m + "m" : m < 1440 ? Math.floor(m / 60) + "h" : Math.floor(m / 1440) + "d";
}
const when = t => new Date(t * 1000).toLocaleString([], { weekday: "short", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
const dayTick = t => new Date(t * 1000).toLocaleDateString([], { month: "short", day: "numeric" });
const hourTick = t => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

function colorFor(name) {
  if (name === "others") return css("--axis");
  if (!colorOf.has(name)) colorOf.set(name, SLOTS[colorOf.size % SLOTS.length]);  // past 7 they fold into "others" upstream
  return css(colorOf.get(name));
}

// ---------------------------------------------------------------- tooltip
const tip = document.getElementById("tip");
function showTip(x, y, html) {
  tip.innerHTML = html;
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let left = x + 14, top = y + 14;
  if (left + w > window.innerWidth - 8) left = x - w - 14;
  if (top + h > window.innerHeight - 8) top = y - h - 14;
  tip.style.left = left + "px";
  tip.style.top = top + "px";
}
const hideTip = () => { tip.hidden = true; };

// ---------------------------------------------------------------- charts
function el(name, attrs, parent) {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v))), m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}
function frame(box, yMin, yMax, yFmt, ticks = 4) {
  box.innerHTML = "";
  const W = box.clientWidth || 600, H = box.clientHeight || 240;
  const m = { l: 52, r: 12, t: 10, b: 24 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, box);
  const g = el("g", { class: "grid" }, svg);
  const y = v => m.t + (H - m.t - m.b) * (1 - (v - yMin) / (yMax - yMin || 1));
  for (let i = 0; i <= ticks; i++) {
    const v = yMin + (yMax - yMin) * i / ticks;
    if (i > 0) el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }, g);
    el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = yFmt(v);
  }
  return { svg, W, H, m, y };
}
function timeAxis(f, t0, t1, x) {
  const span = t1 - t0, short = span <= 2 * 86400;
  const step = short ? (span <= 4 * 3600 ? 1800 : span <= 12 * 3600 ? 7200 : 14400) : 86400 * Math.max(1, Math.ceil(span / 86400 / 7));
  const offset = short ? 0 : new Date().getTimezoneOffset() * 60;
  let t = Math.ceil((t0 + offset) / step) * step - offset;
  for (; t <= t1; t += step) {
    const xx = x(t);
    if (xx < f.m.l + 10 || xx > f.W - f.m.r - 10) continue;
    el("text", { x: xx, y: f.H - 6, "text-anchor": "middle" }, f.svg).textContent = short ? hourTick(t) : dayTick(t);
  }
  el("line", { x1: f.m.l, x2: f.W - f.m.r, y1: f.H - f.m.b, y2: f.H - f.m.b, class: "baseline" }, f.svg);
}
function emptyChart(box, text) {
  box.innerHTML = "";
  const svg = el("svg", { viewBox: "0 0 400 100" }, box);
  el("text", { x: 200, y: 54, "text-anchor": "middle", class: "empty" }, svg).textContent = text;
}

// A time series chart: stacked areas, or a single line. points: [{t, v: {name: value}}]
function timeChart(box, points, names, { stacked = false, yFmt = big, tipFmt = v => nf.format(v), unit = "", label = "", integer = false } = {}) {
  if (!points.length || !names.length) return emptyChart(box, "No data yet");
  const sums = points.map(p => names.reduce((a, n) => a + (stacked ? (p.v[n] || 0) : 0), 0));
  const vals = points.flatMap(p => names.map(n => p.v[n]).filter(v => v != null));
  let yMax = stacked ? Math.max(...sums) : Math.max(...vals), yMin = stacked ? 0 : Math.min(0, Math.min(...vals));
  if (!stacked && yMin >= 0) { const lo = Math.min(...vals); if (lo > 0 && lo > yMax * 0.5) yMin = 0; }
  let ticks = 4;
  if (integer) { yMax = Math.max(1, Math.ceil(yMax)); ticks = yMax <= 6 ? yMax : 4; if (yMax > 6) yMax = Math.ceil(yMax / 4) * 4; yMin = 0; }
  else yMax = niceMax(yMax);
  const f = frame(box, yMin, yMax, integer ? (v => String(Math.round(v))) : yFmt, ticks);
  const t0 = points[0].t, t1 = points[points.length - 1].t;
  const x = t => f.m.l + (f.W - f.m.l - f.m.r) * ((t - t0) / ((t1 - t0) || 1));
  timeAxis(f, t0, t1, x);
  f.svg.setAttribute("aria-label", label);
  const layers = [];
  if (stacked) {
    const base = points.map(() => 0);
    names.forEach(n => {
      const top = points.map((p, i) => base[i] + (p.v[n] || 0));
      let d = points.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${f.y(top[i]).toFixed(1)}`).join("");
      for (let i = points.length - 1; i >= 0; i--) d += `L${x(points[i].t).toFixed(1)},${f.y(base[i]).toFixed(1)}`;
      layers.push({ n, d, top: top.slice() });
      top.forEach((v, i) => { base[i] = v; });
    });
    layers.forEach(l => {
      el("path", { d: l.d + "Z", fill: colorFor(l.n), "fill-opacity": 0.85, stroke: css("--surface"), "stroke-width": 1 }, f.svg);
    });
  } else {
    names.forEach(n => {
      let d = "", pen = false;
      points.forEach(p => {
        const v = p.v[n];
        if (v == null) { pen = false; return; }
        d += `${pen ? "L" : "M"}${x(p.t).toFixed(1)},${f.y(v).toFixed(1)}`;
        pen = true;
      });
      el("path", { d, fill: "none", stroke: colorFor(n), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, f.svg);
    });
  }
  // hover: crosshair and the values at the nearest point
  const cross = el("line", { y1: f.m.t, y2: f.H - f.m.b, class: "cross", visibility: "hidden" }, f.svg);
  const dot = el("circle", { r: 4, fill: css("--surface"), "stroke-width": 2, visibility: "hidden" }, f.svg);
  const hit = el("rect", { x: f.m.l, y: 0, width: f.W - f.m.l - f.m.r, height: f.H, fill: "transparent" }, f.svg);
  const move = ev => {
    const r = f.svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) * (f.W / r.width);
    let best = 0, bd = Infinity;
    points.forEach((p, i) => { const d = Math.abs(x(p.t) - px); if (d < bd) { bd = d; best = i; } });
    const p = points[best];
    cross.setAttribute("x1", x(p.t)); cross.setAttribute("x2", x(p.t)); cross.setAttribute("visibility", "visible");
    if (!stacked && names.length === 1 && p.v[names[0]] != null) {
      dot.setAttribute("cx", x(p.t)); dot.setAttribute("cy", f.y(p.v[names[0]]));
      dot.setAttribute("stroke", colorFor(names[0])); dot.setAttribute("visibility", "visible");
    }
    const rows = names.filter(n => p.v[n] != null && (p.v[n] || !stacked)).slice().reverse()
      .map(n => `<div class="row"><span><i style="background:${colorFor(n)}"></i>${esc(n)}</span><b>${tipFmt(p.v[n])}${unit}</b></div>`);
    if (stacked && rows.length > 1) rows.push(`<div class="row"><span>Total</span><b>${tipFmt(sums[best])}${unit}</b></div>`);
    showTip(ev.clientX, ev.clientY, `<div class="t">${esc(p.label || when(p.t))}</div>${rows.join("") || "<div>No results</div>"}`);
  };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); });
}

// Check matches: the new bot's share of goals, as bars up or down from an even 50%.
const checkResult = c => c.rolled_back ? "discarded" : c.new > c.old ? "won" : c.new === c.old ? "tied" : "lost";
const checkColor = c => css({ won: "--won", lost: "--lost", tied: "--axis", discarded: "--discarded" }[checkResult(c)]);

function checksChart(box, checks) {
  if (!checks.length) return emptyChart(box, "No check matches yet");
  const share = c => 100 * c.new / Math.max(1, c.new + c.old);
  const dev = Math.max(10, ...checks.map(c => Math.abs(share(c) - 50)));
  const lim = Math.ceil(dev / 5) * 5;
  const f = frame(box, 50 - lim, 50 + lim, v => v.toFixed(0) + "%", 4);
  const n = checks.length, slot = (f.W - f.m.l - f.m.r) / n, bw = Math.max(2, Math.min(14, slot - 2));
  const x = i => f.m.l + slot * (i + 0.5);
  el("line", { x1: f.m.l, x2: f.W - f.m.r, y1: f.y(50), y2: f.y(50), class: "baseline" }, f.svg);
  const t0 = checks[0].t, t1 = checks[n - 1].t;
  timeAxis(f, t0, t1, t => x((n - 1) * (t - t0) / ((t1 - t0) || 1)));
  f.svg.setAttribute("aria-label", "New bot's share of goals in each check match");
  checks.forEach((c, i) => {
    const s = share(c), up = s >= 50;
    const y0 = f.y(50), y1 = f.y(s), h = Math.max(1, Math.abs(y1 - y0));
    el("rect", { x: x(i) - bw / 2, y: up ? y1 : y0, width: bw, height: h, rx: Math.min(3, bw / 2), fill: checkColor(c) }, f.svg);
    const hit = el("rect", { x: x(i) - slot / 2, y: f.m.t, width: slot, height: f.H - f.m.t - f.m.b, fill: "transparent" }, f.svg);
    hit.addEventListener("pointermove", ev => showTip(ev.clientX, ev.clientY,
      `<div class="t">Round ${c.round} · ${esc(when(c.t))}</div>
       <div class="row"><span>New bot</span><b>${c.new} goals</b></div>
       <div class="row"><span>Previous bot</span><b>${c.old} goals</b></div>
       <div class="row"><span>Share</span><b>${s.toFixed(1)}%</b></div>
       <div><b>New bot ${checkResult(c)}</b></div>`));
    hit.addEventListener("pointerleave", hideTip);
  });
}

function legend(id, items) {
  document.getElementById(id).innerHTML = items.map(([name, color]) =>
    `<span><i style="background:${color}"></i>${esc(name)}</span>`).join("");
}

// ---------------------------------------------------------------- sections
function renderTiles(s, d) {
  const hwNow = s.hardware_now;
  const tiles = [
    ["Total training", big(s.total_steps) + " steps", `≈ ${s.game_years.toFixed(1)} years of 1v1 games`],
    ["Speed right now", big(s.speed_now) + "/s", "steps per second, last 10 min"],
    ["Bot version", "round " + nf.format(s.round), s.seconds_per_update ? `a new one every ~${Math.round(s.seconds_per_update)} s` : "not changing right now"],
    ["Machines online", nf.format(s.machines_active), `${s.machines_day} in the last 24 h · ${s.machines_ever} ever`],
    ["CPU cores online", hwNow.reporting ? nf.format(hwNow.cores) : "–",
      hwNow.reporting ? `${nf.format(hwNow.threads)} threads · ${hwNow.gpus.reduce((a, g) => a + g.count, 0)} GPU(s)` : "waiting for worker 7 reports"],
    ["Check matches won", `${s.check_wins} of ${s.checks}`, `${s.rollbacks} discarded · goals ${nf.format(s.check_goals_new)}–${nf.format(s.check_goals_old)}`],
  ];
  document.getElementById("tiles").innerHTML = tiles.map(([l, v, f]) =>
    `<div class="tile"><div class="label">${esc(l)}</div><div class="value">${esc(v)}</div><div class="foot">${esc(f)}</div></div>`).join("");
}

function renderSpeed(d) {
  const now = d.generated, cut = range ? now - range * 3600 : 0;
  const pts = d.hourly.filter(h => h.t >= cut).map(h => ({ t: h.t, v: h.speed }));
  const names = d.series_names;
  names.forEach(colorFor);
  legend("speed-legend", names.map(n => [n, colorFor(n)]));
  timeChart(document.getElementById("speed-chart"), pts, names,
    { stacked: true, unit: " /s", tipFmt: v => nf.format(v), label: "Training speed by contributor" });
  const rows = d.hourly.slice().reverse().filter(h => h.results).slice(0, 72).map(h =>
    `<tr><td>${esc(when(h.t))}</td>${names.map(n => `<td class="num">${nf.format(h.speed[n] || 0)}</td>`).join("")}<td class="num">${h.machines}</td><td class="num">${h.rounds}</td></tr>`);
  document.getElementById("speed-table").innerHTML =
    `<table><thead><tr><th>Hour</th>${names.map(n => `<th class="num">${esc(n)}</th>`).join("")}<th class="num">Machines</th><th class="num">Rounds</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}

function renderSmall(d) {
  const accent = "steps/s";
  colorOf.has(accent) || colorOf.set(accent, "--s1");
  timeChart(document.getElementById("recent-chart"), d.recent.map(r => ({ t: r.t, v: { [accent]: r.speed } })), [accent],
    { label: "Steps per second, last 3 hours" });
  const machines = "machines";
  colorOf.has(machines) || colorOf.set(machines, "--s1");
  timeChart(document.getElementById("machines-chart"), d.hourly.map(h => ({ t: h.t, v: { [machines]: h.machines } })), [machines],
    { integer: true, label: "Machines per hour" });
  const reward = "reward";
  colorOf.has(reward) || colorOf.set(reward, "--s1");
  timeChart(document.getElementById("reward-chart"), d.hourly.map(h => ({ t: h.t, v: { [reward]: h.reward } })), [reward],
    { yFmt: v => v.toFixed(4), tipFmt: v => v.toFixed(5), label: "Average reward per step" });
  const kl = "change (KL)";
  colorOf.has(kl) || colorOf.set(kl, "--s1");
  timeChart(document.getElementById("kl-chart"), d.hourly.map(h => ({ t: h.t, v: { [kl]: h.behaviour } })), [kl],
    { yFmt: v => v.toFixed(4), tipFmt: v => v.toFixed(5), label: "Behaviour change per result" });
}

function renderChecks(d) {
  legend("checks-legend", [["New bot won", css("--won")], ["New bot lost", css("--lost")], ["New bot discarded", css("--discarded")]]);
  checksChart(document.getElementById("checks-chart"), d.checks);
  document.getElementById("checks-table").innerHTML = `<table><thead><tr><th>When</th><th class="num">Round</th><th class="num">New</th><th class="num">Previous</th><th>Result</th></tr></thead><tbody>${
    d.checks.slice().reverse().map(c => `<tr><td>${esc(when(c.t))}</td><td class="num">${c.round}</td><td class="num">${c.new}</td><td class="num">${c.old}</td><td>${checkResult(c)}</td></tr>`).join("")}</tbody></table>`;
}

function renderWho(d) {
  const max = Math.max(1, ...d.contributors.map(c => c.steps));
  document.getElementById("who").innerHTML = `${d.contributors.some(c => c.online) ? '<div class="on-key"><span class="on-dot"></span>online</div>' : ""}<div class="bars">${d.contributors.map(c => `
    <div class="bar"><div>${c.online ? '<span class="on-dot" role="img" aria-label="online"></span>' : ""}${esc(c.name)}${c.online && c.online_since ? ` <span class="on-for" title="online since ${esc(when(c.online_since))}">(${lasted(c.online_since)})</span>` : ""}</div>
      <div class="track"><div class="fill" style="width:${(100 * c.steps / max).toFixed(1)}%;background:${colorFor(d.series_names.includes(c.name) ? c.name : "others")}"></div></div>
      <div class="v">${big(c.steps)}</div></div>`).join("")}</div>
    <table style="margin-top:10px"><thead><tr><th>Who</th><th class="num">Hours</th><th class="num">Points</th><th class="num">Streak</th><th class="num">Now</th><th>Last result</th></tr></thead><tbody>${
      d.contributors.map(c => `<tr><td>${esc(c.name)}</td><td class="num">${nf.format(c.hours)}</td><td class="num">${c.server ? "–" : nf.format(c.points)}</td><td class="num">${c.streak ? c.streak + " d" : "–"}</td><td class="num">${c.speed_now ? big(c.speed_now) + "/s" : "–"}</td><td>${esc(ago(c.last_seen))}</td></tr>`).join("")}</tbody></table>`;
}

function renderHw(s) {
  const now = s.hardware_now, day = s.hardware_day;
  document.getElementById("hw-note").textContent = now.reporting
    ? `From the ${now.reporting} of ${now.machines} online machines that report their hardware (worker version 7 and later).`
    : "Workers report their hardware from version 7, which is rolling out; totals appear as machines update.";
  const list = (items, unit) => items.length ? items.map(i => `<div class="row-i">${i.count} × ${esc(i.name)}</div>`).join("") : `<div class="row-i note">none reported</div>`;
  document.getElementById("hw").innerHTML = `
    <dl class="nerd" style="grid-template-columns:1fr">
      <div><dt>CPU cores / threads online</dt><dd>${nf.format(now.cores)} / ${nf.format(now.threads)}</dd></div>
      <div><dt>Playing processes online</dt><dd>${nf.format(now.processes)}</dd></div>
      <div><dt>Matches being simulated at once</dt><dd>${nf.format(now.arenas)}</dd></div>
      <div><dt>Cores seen in the last 24 h</dt><dd>${nf.format(day.cores)}</dd></div>
    </dl>
    <h3>GPUs online</h3>${list(now.gpus)}
    <h3>CPUs online</h3>${list(now.cpus)}`;
}

function renderNerd(s, d) {
  const stale = s.staleness_day, staleN = Object.values(stale).reduce((a, b) => a + b, 0);
  const staleAvg = staleN ? Object.entries(stale).reduce((a, [k, v]) => a + k * v, 0) / staleN : 0;
  const items = [
    ["Steps since this log began", big(s.steps_logged)],
    ["Steps trained before that", big(s.steps_before_log)],
    ["Game time simulated", `${(s.total_steps / s.steps_per_game_second / 3600).toLocaleString(undefined, { maximumFractionDigits: 0 })} hours`],
    ["Average speed since the log began", big(s.speed_avg) + " steps/s"],
    ["Best hour", s.peak_hour ? `${big(s.peak_hour.speed)}/s (${dayTick(s.peak_hour.t)})` : "–"],
    ["Results merged", nf.format(s.results_used)],
    ["Results flagged / left out", `${s.flagged} / ${s.left_out}`],
    ["Bot updates in the last hour", nf.format(s.merges_last_hour)],
    ["Results' age when merged (24 h)", `${staleAvg.toFixed(2)} versions`],
    ["Network size", s.params ? nf.format(s.params) + " parameters" : "–"],
    ["One result (the change)", s.delta_mb + " MB"],
    ["Changes received in all", s.received_gb + " GB"],
    ["Check matches played", `${nf.format(s.checks)} (${nf.format(s.checks * 200)} games)`],
    ["Goals in check matches", nf.format(s.check_goals_new + s.check_goals_old)],
    ["Contributors ever", nf.format(s.contributors_ever)],
    ["Worker version", "v" + s.worker_version],
    ["Log began", dayTick(s.log_since)],
    ["Data updated", ago(d.generated)],
  ];
  document.getElementById("nerd").innerHTML = items.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
}

const ICON = { check: "✓", rollback: "↺", flag: "!", online: "+", offline: "–", milestone: "★", summary: "≡", release: "↑" };
const GROUPS = { machines: ["online", "offline"], problem: ["rollback", "flag"], check: ["check", "rollback"] };
function renderLog(d) {
  const keep = logKind === "all" ? null : (GROUPS[logKind] || [logKind]);
  const rows = d.log.filter(e => !keep || keep.includes(e.kind));
  document.getElementById("log").innerHTML = rows.slice(0, logShown).map(e => `
    <li class="k-${esc(e.kind)}"><div class="ic" aria-hidden="true">${ICON[e.kind] || "•"}</div>
      <div><div class="title">${esc(e.title)}</div><div class="why">${esc(e.why)}</div></div>
      <time datetime="${new Date(e.t * 1000).toISOString()}" title="${esc(when(e.t))}">${esc(ago(e.t))}</time></li>`).join("")
    || `<li><div></div><div class="why">Nothing of this kind yet.</div><div></div></li>`;
  document.getElementById("log-more").hidden = rows.length <= logShown;
}

function renderAll() {
  if (!data) return;
  const s = data.stats;
  renderTiles(s, data);
  renderSpeed(data);
  renderSmall(data);
  renderChecks(data);
  renderWho(data);
  renderHw(s);
  renderNerd(s, data);
  renderLog(data);
  updateLive();
}

function updateLive() {
  const live = document.getElementById("live"), text = document.getElementById("live-text");
  if (!data) return;
  const age = Date.now() / 1000 - data.generated;
  live.className = "live " + (age < 120 ? "ok" : "stale");
  text.textContent = age < 120 ? `Live · updated ${ago(data.generated)}` : `Data is ${ago(data.generated).replace(" ago", "")} old`;
}

async function load() {
  try {
    const r = await fetch("/live.json", { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    data = await r.json();
    renderAll();
  } catch (e) {
    document.getElementById("live").className = "live stale";
    document.getElementById("live-text").textContent = "Can't reach the server right now";
  }
}

// ---------------------------------------------------------------- controls
function segmented(id, attr, onPick) {
  const box = document.getElementById(id);
  box.addEventListener("click", ev => {
    const b = ev.target.closest("button");
    if (!b) return;
    box.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    onPick(b.dataset[attr]);
  });
}
segmented("range", "range", v => { range = +v; data && renderSpeed(data); });
segmented("log-filter", "kind", v => { logKind = v; logShown = 40; data && renderLog(data); });
document.getElementById("log-more").addEventListener("click", () => { logShown += 60; renderLog(data); });
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(renderAll, 150); });
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
setInterval(updateLive, 5000);
setInterval(load, REFRESH_MS);
load();
