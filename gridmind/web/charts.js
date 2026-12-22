"use strict";
const $ = id => document.getElementById(id);
const stamp = t => new Date(t + "Z").toLocaleString("en-AU", { timeZone: "UTC", weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });

const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.append(e);
  return e;
}
function niceTicks(lo, hi, n) {
  const raw = (hi - lo) / n || 1, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(m => m * mag).find(s => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

/* lines: [{name, color, values, band?: [lo[], hi[]]}] on one shared axis */
function chart(id, times, lines, unit, opts = {}) {
  const box = $(id);
  box.replaceChildren();
  if (times.length < 2) { const p = document.createElement("p"); p.className = "none"; p.textContent = "No settled half-hours yet."; box.append(p); return; }
  const W = box.clientWidth, H = box.clientHeight, m = { l: 44, r: 8, t: 8, b: 22 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: 0 }, box);
  const all = lines.flatMap(l => [...l.values, ...(l.band ? [...l.band[0], ...l.band[1]] : [])]).filter(v => v != null);
  let lo = Math.min(0, ...all), hi = Math.max(...all, lo + (opts.minSpan || 1));
  const pad = (hi - lo) * 0.05; hi += pad; if (lo < 0) lo -= pad;
  const x = i => m.l + (W - m.l - m.r) * i / (times.length - 1), y = v => m.t + (H - m.t - m.b) * (1 - (v - lo) / (hi - lo));
  for (const t of niceTicks(lo, hi, H < 130 ? 2 : 4)) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: t === 0 ? "var(--mut)" : "var(--line)" }, svg);
    el("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end" }, svg, t.toLocaleString());
  }
  let last = -1e9;
  const gap = W < 420 ? 66 : 74;
  times.forEach((t, i) => {
    const h = t.slice(11, 16);
    if ((h === "00:00" || h === "12:00") && x(i) - last > gap && x(i) < W - 24) {
      el("text", { x: x(i), y: H - 5, "text-anchor": "middle" }, svg, h === "00:00" ? new Date(t + "Z").toLocaleDateString("en-AU", { timeZone: "UTC", weekday: "short", day: "numeric" }) : "noon");
      last = x(i);
    }
  });
  const path = vs => vs.map((v, i) => v == null ? "" : (i && vs[i - 1] != null ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join("");
  for (const l of lines) {
    if (l.band) el("path", { d: path(l.band[1]) + l.band[0].map((v, i) => [i, v]).reverse().map(([i, v]) => `L${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("") + "Z", fill: "var(--sun)", opacity: l.bandOpacity ?? .6 }, svg);
    el("path", { d: path(l.values), fill: "none", stroke: l.color, "stroke-width": 2.5, "stroke-linejoin": "round", ...(l.dash ? { "stroke-dasharray": l.dash } : {}) }, svg);
  }
  svg.setAttribute("aria-label", lines.map(l => `${l.name}: from ${Math.min(...l.values.filter(v => v != null)).toFixed(1)} to ${Math.max(...l.values.filter(v => v != null)).toFixed(1)} ${unit}`).join(". ") + ". Use the arrow keys to read values.");
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "var(--fg)", visibility: "hidden" }, svg);
  const dots = lines.map(l => el("circle", { r: 4, fill: l.color, stroke: "var(--bg)", "stroke-width": 2, visibility: "hidden" }, svg));
  let at = times.length - 1;
  const show = i => {
    at = Math.max(0, Math.min(times.length - 1, i));
    cross.setAttribute("x1", x(at)); cross.setAttribute("x2", x(at)); cross.setAttribute("visibility", "visible");
    lines.forEach((l, k) => { dots[k].setAttribute("cx", x(at)); dots[k].setAttribute("cy", y(l.values[at] ?? 0)); dots[k].setAttribute("visibility", l.values[at] == null ? "hidden" : "visible"); });
    if (opts.onPick) { opts.onPick(at); return; }
    const tip = $("tip"), r = svg.getBoundingClientRect();
    tip.textContent = stamp(times[at]) + lines.map(l => `\n${l.name}: ${l.values[at] == null ? "missing" : l.values[at].toFixed(opts.digits ?? 1) + " " + unit}` + (l.band ? ` (${l.band[0][at].toFixed(1)} to ${l.band[1][at].toFixed(1)})` : "")).join("");
    tip.hidden = false;
    tip.style.left = Math.max(8, Math.min(innerWidth - tip.offsetWidth - 8, r.left + x(at) + 12)) + "px";
    tip.style.top = Math.max(8, r.top + 8) + "px";
  };
  if (opts.pinned) { show(opts.start ?? 0); }
  const hide = () => { if (opts.pinned) return; $("tip").hidden = true; for (const e of [cross, ...dots]) e.setAttribute("visibility", "hidden"); };
  svg.addEventListener("pointermove", e => show(Math.round((e.clientX - svg.getBoundingClientRect().left - m.l) / (W - m.l - m.r) * (times.length - 1))));
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", e => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); show(at + d); } });
  return show;
}
