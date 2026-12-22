"use strict";
const $ = id => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)");

/* Read the year picture under the pointer */
(() => {
  const box = $("year"), img = box.querySelector("img"), line = box.querySelector("i"), out = $("year-read"), rest = out.textContent;
  let px;
  const load = () => { const c = document.createElement("canvas"); c.width = 366; c.height = 48; const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0); px = g.getImageData(0, 0, 366, 48).data; };
  img.complete ? load() : img.addEventListener("load", load);
  box.addEventListener("pointermove", e => {
    if (!px) return;
    const r = box.getBoundingClientRect(), d = Math.min(365, Math.max(0, Math.floor((e.clientX - r.left) / r.width * 366)));
    let sum = 0; for (let h = 0; h < 48; h++) sum += px[(h * 366 + d) * 4 + 3];
    let best = 0; for (let k = 0; k < 366; k++) { let s = 0; for (let h = 0; h < 48; h++) s += px[(h * 366 + k) * 4 + 3]; best = Math.max(best, s); }
    line.style.display = "block"; line.style.left = (e.clientX - r.left) + "px";
    out.textContent = new Date(Date.UTC(2012, 0, 1 + d)).toLocaleDateString("en-AU", { timeZone: "UTC", day: "numeric", month: "long" }) + ": about " + Math.round(100 * sum / best) + "% of the sunniest day's output.";
  });
  box.addEventListener("pointerleave", () => { line.style.display = "none"; out.textContent = rest; });
})();

fetch("/static/sample.json").then(r => { if (!r.ok) throw 0; return r.json(); }).then(s => {
  const d = s.day, n = d.t.length, section = $("day"), stage = $("stage"), range = $("time"), svg = $("strip"), NS = "http://www.w3.org/2000/svg";
  const top = Math.max(...d.solar_kw, ...d.load_kw) * 1.05, x = i => 1000 * i / (n - 1), y = v => 200 - 200 * v / top;
  const line = v => v.map((p, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(p).toFixed(1)).join("");
  const add = (tag, cls, at) => { const e = document.createElementNS(NS, tag); e.setAttribute("class", cls); for (const k in at) e.setAttribute(k, at[k]); svg.append(e); return e; };
  add("path", "solar", { d: line(d.solar_kw) + "L1000 200L0 200Z" });
  add("path", "use", { d: line(d.load_kw) });
  const now = add("line", "now", { y1: 0, y2: 200 });
  const kw = v => Math.abs(v).toFixed(1) + " kW";
  const words = i => {
    const b = d.battery_kw[i], net = d.solar_kw[i] - d.load_kw[i];
    if (b > 0.05) return net > 0.05 ? `The panels make ${kw(net)} more than the home needs. The battery takes in ${kw(b)}.` : `The battery is charging at ${kw(b)}.`;
    if (b < -0.05) return net < -0.05 ? `The home needs ${kw(net)}${d.solar_kw[i] > 0.05 ? " on top of its solar" : ""}. The battery supplies ${kw(b)}.` : `The battery is sending out ${kw(b)}.`;
    return net > 0.05 ? "The panels cover everything. The battery waits." : d.soc_kwh[i] < 1 ? "The battery is empty. The home buys from the grid." : "The battery waits.";
  };
  let at = -1;
  const show = i => {
    if (i === at) return;
    at = i;
    const t = new Date(d.t[i] + "Z"), h = t.getUTCHours(), hour = h % 12 || 12, half = h < 12 ? "am" : "pm";
    $("clock").replaceChildren(`${hour}:${String(t.getUTCMinutes()).padStart(2, "0")}`, Object.assign(document.createElement("small"), { textContent: half }));
    $("say").textContent = words(i);
    $("fill").style.setProperty("--level", d.soc_kwh[i] / 13.5);
    $("kwh").textContent = d.soc_kwh[i].toFixed(1) + " kWh stored";
    stage.className = "stage " + (d.solar_kw[i] > 0.08 ? "on-sun" : "on-night");
    now.setAttribute("x1", x(i)); now.setAttribute("x2", x(i));
    range.value = i; range.setAttribute("aria-valuetext", `${hour}:${String(t.getUTCMinutes()).padStart(2, "0")} ${half}. ${words(i)}`);
  };
  const span = () => section.offsetHeight - innerHeight;
  let queued = false;
  const scrub = () => { queued = false; if (!still.matches) show(Math.round(Math.min(1, Math.max(0, -section.getBoundingClientRect().top / span())) * (n - 1))); };
  const ask = () => { if (!queued) { queued = true; requestAnimationFrame(scrub); } };
  addEventListener("scroll", ask, { passive: true }); addEventListener("resize", ask);
  range.addEventListener("input", () => { const i = +range.value; if (still.matches) return show(i); scrollTo({ top: section.offsetTop + span() * i / (n - 1), behavior: "instant" }); });
  still.matches ? show(24) : scrub();
  $("sample-note").textContent = s.note;

  const m = s.money;
  if (m) {
    $("m-main").textContent = "$" + m.gridmind;
    $("m-text").textContent = `That is the average over ${m.homes} homes with small, older solar systems and a simulated 13.5 kWh battery, buying at wholesale prices plus a network charge. A simple rule saved $${m.rule}. Knowing the future would have saved $${m.perfect}. On bill savings alone, that would not pay for a battery, so check your own numbers before you buy one.`;
    $("money").hidden = false;
  }
  const most = Math.max(...s.accuracy.rows.map(r => r.naive));
  $("acc").replaceChildren(...s.accuracy.rows.map(r => {
    const g = document.createElement("div"), dt = document.createElement("dt"); dt.textContent = r.name; g.append(dt);
    for (const [cls, v, label] of [["is", r.gridmind, "GridMind"], ["was", r.naive, "same time last week"]]) {
      const dd = document.createElement("dd"), b = document.createElement("b"), t = document.createElement("span"), p = document.createElement("strong");
      dd.className = cls; b.style.setProperty("--v", v / most); p.textContent = v + "% "; t.append(p, label); dd.append(b, t); g.append(dd);
    }
    return g;
  }));
  $("acc-note").textContent = s.accuracy.note;
}).catch(() => { $("say").textContent = "The sample day could not load. Refresh the page to try again."; });
