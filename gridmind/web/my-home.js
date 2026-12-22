"use strict";
const h = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const dollars = v => (v <= -0.5 ? "-$" : "$") + Math.abs(v).toFixed(0);
const day = t => new Date(t + "Z").toLocaleDateString("en-AU", { timeZone: "UTC", day: "numeric", month: "short", year: "numeric" });
async function api(path, opts = {}) {
  const r = await fetch("/api" + path, opts);
  if (r.status === 401) { location.href = "/login"; throw new Error("Please log in."); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { const d = j.detail; throw new Error(typeof d === "string" ? d : Array.isArray(d) ? "Check the numbers you entered: " + d[0].loc.at(-1) + " is out of range." : "Something went wrong on our side. Try again in a minute."); }
  return j;
}
const json = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
let current;
const WHY = { no_solar: "no solar output although the sun was out", tampering: "use is much lower than your pattern", fault: "possible meter or inverter fault" };
/* Joins neighbouring days with the same finding. day_ending is midnight, so the day itself is the one before. */
function spans(list) {
  const out = [], DAY = 864e5, iso = ms => new Date(ms).toISOString().slice(0, 16);
  for (const f of list) {
    const at = Date.parse(f.day_ending + "Z") - DAY / 2, last = out.at(-1);
    if (last && last.kind === f.kind && at - last.end < DAY * 1.2) { last.end = at; last.to = iso(at); } else out.push({ kind: f.kind, end: at, from: iso(at), to: iso(at) });
  }
  return out;
}

async function loadMe() {
  const me = await api("/me");
  $("who").textContent = me.email;
  $("improve").checked = me.improve_consent;
  $("files").replaceChildren(...(me.uploads.length ? me.uploads.map(u => h("li", {},
    h("button", { className: "link", type: "button", textContent: new Date(u.created + "Z").toLocaleString("en-AU", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" }), onclick: () => open(u.id) }),
    h("span", {}, h("a", { href: `/api/uploads/${u.id}/readings.csv`, textContent: "Download" }), "  ", h("button", { className: "link", type: "button", textContent: "Delete", onclick: () => remove(u.id) })))) : [h("li", { textContent: "No files yet." })]));
  return me;
}
async function open(id) { try { render(await api("/uploads/" + id)); } catch (e) { $("error").textContent = e.message; } }
async function remove(id) {
  if (!confirm("Delete this file and its results? This cannot be undone.")) return;
  await api("/uploads/" + id, { method: "DELETE" });
  if (current && current.id === id) { current = null; $("out").hidden = true; $("empty").hidden = false; }
  loadMe();
}

function render(u) {
  current = u;
  const r = u.result, b = r.battery, out = $("out"), d = r.data;
  $("empty").hidden = true; out.hidden = false;
  const best = Math.max(b.saving_gridmind, b.saving_simple);
  const line = best < 0.5 ? `A ${b.battery_kwh} kWh battery would not have saved you money over these ${Math.round(b.days)} days.`
    : `A ${b.battery_kwh} kWh battery would have saved about ${dollars(best)} over ${Math.round(b.days)} days.`;
  const row = (n, cost, save) => h("tr", {}, h("th", { scope: "row", textContent: n }), h("td", { className: "num", textContent: dollars(cost) }), h("td", { className: "num", textContent: save == null ? "" : dollars(save) }));
  const faults = r.faults.flagged;
  const fixed = [d.repeated_rows_removed && `${d.repeated_rows_removed} repeated rows removed`, d.negative_values_set_to_zero && `${d.negative_values_set_to_zero} negative values set to zero`, d.missing_pct && `${d.missing_pct}% of half-hours missing`].filter(Boolean);
  out.replaceChildren(
    h("p", { className: "saved", textContent: line }),
    h("p", { className: "mut", textContent: "Usage charges only. It leaves out daily supply charges and the price of the battery, and other seasons will differ." }),
    h("div", { className: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, h("th", { textContent: "How the battery is run" }), h("th", { className: "num", textContent: "Usage bill" }), h("th", { className: "num", textContent: "Saved" }))),
      h("tbody", {}, row("No battery", b.cost_without), row("Simple: store spare solar, then use it", b.cost_simple, b.saving_simple), row("GridMind: plan with forecasts", b.cost_gridmind, b.saving_gridmind)))),
    h("div", { className: "block", style: "margin-top:34px" }, h("h2", { textContent: "The 48 hours after your last reading" }), h("p", { className: "mut", textContent: "The line is the most likely value. The band is the likely range." }),
      h("h3", { textContent: "Solar output, kWh per half-hour" }), h("figure", { className: "chart low", id: "c-solar" }), h("h3", { textContent: "Electricity used, kWh per half-hour", style: "margin-top:20px" }), h("figure", { className: "chart low", id: "c-load" })),
    h("div", { className: "block" }, h("h2", { textContent: faults.length ? `${faults.length} of ${r.faults.days_checked} days look unusual` : "No unusual days found" }),
      faults.length ? h("ul", {}, ...spans(faults).map(s => h("li", { textContent: `${s.from === s.to ? day(s.from) : day(s.from) + " to " + day(s.to)}: ${WHY[s.kind]}` }))) : h("p", { textContent: `${r.faults.days_checked} days were checked.` }),
      h("p", { className: "mut", textContent: "Holidays and visitors can look unusual too. The check misses some real faults, so ask your electrician or retailer if something seems wrong." })),
    h("div", { className: "block" }, h("h2", { textContent: "Your file" }), h("p", { textContent: `${d.rows.toLocaleString()} readings from ${day(d.from)} to ${day(d.to)}, ${d.minutes_between_readings} minutes apart.${fixed.length ? " " + fixed.join(", ") + "." : " Nothing needed fixing."}` }),
      h("h3", { textContent: "Last 14 days, kWh per half-hour" }), h("div", { className: "legend" }, h("span", {}, h("i", { style: "background:var(--solar)" }), "Solar output"), h("span", {}, h("i", { style: "background:var(--use)" }), "Electricity used")), h("figure", { className: "chart", id: "c-hist" })));
  draw();
}
function draw() {
  if (!current) return;
  const r = current.result, f = r.forecast, o = { minSpan: 0.5, digits: 2 };
  for (const [id, k, color] of [["c-solar", "solar_kwh", "var(--solar)"], ["c-load", "load_kwh", "var(--use)"]])
    chart(id, f.timestamps, [{ name: "Forecast", color, values: f[k].map(v => v[1]), band: [f[k].map(v => v[0]), f[k].map(v => v[2])] }], "kWh", o);
  chart("c-hist", r.history.timestamps, [{ name: "Solar output", color: "var(--solar)", values: r.history.solar_kwh }, { name: "Electricity used", color: "var(--use)", values: r.history.load_kwh }], "kWh", o);
}
let rs; addEventListener("resize", () => { clearTimeout(rs); rs = setTimeout(draw, 150); });

$("upload").addEventListener("submit", async e => {
  e.preventDefault();
  const err = $("error"), file = $("file").files[0], btn = e.target.querySelector("button[type=submit]");
  err.textContent = "";
  if (!file) { err.textContent = "Choose a CSV file first."; $("file").focus(); return; }
  if (!(+$("kwp").value > 0)) { err.textContent = "Enter the size of your solar system in kW. It is on your installation paperwork."; $("kwp").focus(); return; }
  if (file.size > 5e6) { err.textContent = "The file is larger than 5 MB. Export a shorter period."; return; }
  btn.disabled = true; $("progress").textContent = "Checking the file and replaying your days. This usually takes under a minute.";
  const q = new URLSearchParams({ region: $("region").value, stamps: $("stamps").value, kwp: $("kwp").value, battery_kwh: $("battery").value, import_cents: $("buy").value, peak_cents: $("peak").value, feed_in_cents: $("feed").value });
  try { render(await api("/uploads?" + q, { method: "POST", headers: { "Content-Type": "text/csv" }, body: file })); await loadMe(); $("results").scrollIntoView({ block: "start" }); }
  catch (x) { err.textContent = x.message; err.scrollIntoView({ block: "center" }); }
  btn.disabled = false; $("progress").textContent = "";
});
$("improve").addEventListener("change", async e => {
  try { const r = await api("/consent", json("PUT", { improve_consent: e.target.checked })); $("consent-state").textContent = r.improve_consent ? "Saved. Thank you, your readings may be used for improvement." : "Saved. Your readings will be left out of new training."; }
  catch (x) { e.target.checked = !e.target.checked; $("consent-state").textContent = "Not saved. " + x.message; }
});
$("logout").addEventListener("click", async () => { await api("/logout", { method: "POST" }); location.href = "/"; });
$("ask-delete").addEventListener("click", () => { $("delete").hidden = false; $("confirm").focus(); });
$("delete").addEventListener("submit", async e => { e.preventDefault(); try { await api("/account/delete", json("POST", { password: $("confirm").value })); location.href = "/"; } catch (x) { $("delete-error").textContent = x.message; } });
loadMe().then(me => { if (me.uploads.length) open(me.uploads[0].id); }).catch(e => { $("error").textContent = e.message; });
