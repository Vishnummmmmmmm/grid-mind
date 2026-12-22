"use strict";
fetch("/static/sample.json").then(r => { if (!r.ok) throw 0; return r.json(); }).then(s => {
  const d = s.day, range = $("time"), n = d.t.length;
  range.max = n - 1;
  const say = i => {
    const clock = new Date(d.t[i] + "Z").toLocaleTimeString("en-AU", { timeZone: "UTC", hour: "numeric", minute: "2-digit" });
    const b = d.battery_kw[i], spare = d.solar_kw[i] - d.load_kw[i], kw = v => Math.abs(v).toFixed(1) + " kW";
    const doing = b > 0.05 ? (spare > 0.05 ? `The panels make ${kw(spare)} more than the home uses. The battery is charging at ${kw(b)}.` : `The battery is charging from the grid at ${kw(b)}.`)
      : b < -0.05 ? (d.load_kw[i] - d.solar_kw[i] > 0.05 ? `The home needs ${kw(d.load_kw[i] - d.solar_kw[i])} beyond its solar. The battery supplies ${kw(b)}.` : `The battery is sending ${kw(b)} to the grid.`)
      : "The battery is waiting.";
    $("say").textContent = `${clock}. ${doing}`;
  };
  let show = [];
  const pick = i => { range.value = i; say(i); };
  const go = i => { show.forEach(f => f(i)); };
  const draw = () => {
    const at = +range.value;
    show = [];
    show.push(chart("day", d.t, [{ name: "Solar output", color: "var(--solar)", values: d.solar_kw }, { name: "Electricity used", color: "var(--use)", values: d.load_kw }], "kW", { pinned: true, start: at, onPick: i => { pick(i); if (show[1] && show.at !== i) { show.at = i; show[1](i); } } }));
    show.push(chart("stored", d.t, [{ name: "Stored", color: "var(--stored)", values: d.soc_kwh }], "kWh", { pinned: true, start: at, onPick: i => { pick(i); if (show[0] && show.at !== i) { show.at = i; show[0](i); } } }));
  };
  draw();
  range.addEventListener("input", () => { const i = +range.value; go(i); });
  range.addEventListener("change", () => say(+range.value));
  let t; addEventListener("resize", () => { clearTimeout(t); t = setTimeout(draw, 150); });
  $("sample-note").textContent = s.note;
  $("n-homes").textContent = s.accuracy.homes;
  const row = (name, a, b) => { const tr = document.createElement("tr"); [name, a, b].forEach((v, i) => { const c = document.createElement(i ? "td" : "th"); if (i) c.className = "num"; else c.scope = "row"; c.textContent = v; tr.append(c); }); return tr; };
  $("acc").replaceChildren(...s.accuracy.rows.map(r => row(r.name, r.gridmind + "%", r.naive + "%")));
  $("acc-note").textContent = s.accuracy.note;
}).catch(() => { $("say").textContent = "The sample day could not load. Refresh the page to try again."; });
