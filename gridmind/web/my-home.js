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
  if (current && current.id === id) { current = null; $("out").replaceChildren(); $("answer").hidden = true; $("own").hidden = true; $("empty").hidden = false; }
  loadMe();
}

function render(u) {
  current = u;
  const r = u.result, b = r.battery, d = r.data, days = Math.round(b.days);
  const best = Math.max(b.saving_gridmind, b.saving_simple);
  $("empty").hidden = true; $("answer").hidden = false;
  const most = Math.max(b.cost_without, b.cost_simple, b.cost_gridmind, 1);
  const bill = (name, cost, save, cls) => { const bar = h("b"); bar.style.setProperty("--v", Math.max(0, cost) / most); return h("dd", { className: cls }, bar, h("span", {}, h("strong", { textContent: dollars(cost) }), ` ${name}${save == null ? "" : save >= 0.5 ? `, saves ${dollars(save)}` : save <= -0.5 ? `, costs ${dollars(-save)} more` : ", no saving"}`)); };
  $("answer").replaceChildren(
    h("p", { className: "saved big", textContent: best < 0.5 ? `A battery would not have saved you money in these ${days} days` : `A battery would have saved you ${dollars(best)} in ${days} days` }),
    h("p", { className: "mut", textContent: `For a ${b.battery_kwh} kWh battery, on usage charges only. It leaves out daily supply charges and the price of the battery, and other seasons will differ.` }),
    h("dl", { className: "err bills" }, bill("without a battery", b.cost_without, null, "was"), bill("storing spare solar", b.cost_simple, b.saving_simple, "was"), bill("with GridMind planning", b.cost_gridmind, b.saving_gridmind, "is")));
  const faults = r.faults.flagged;
  const fixed = [d.repeated_rows_removed && `${d.repeated_rows_removed} repeated rows removed`, d.negative_values_set_to_zero && `${d.negative_values_set_to_zero} negative values set to zero`, d.missing_pct && `${d.missing_pct}% of half-hours missing`].filter(Boolean);
  $("out").replaceChildren(
    h("div", { className: "block" }, h("h2", { textContent: "The 48 hours after your last reading" }), h("p", { className: "mut", textContent: "The line is the most likely value. The band is the likely range. All in kWh per half-hour." }),
      h("h3", { textContent: "Solar output" }), h("figure", { className: "chart", id: "c-solar" }), h("h3", { textContent: "Electricity used" }), h("figure", { className: "chart", id: "c-load", style: "margin-bottom:0" })),
    h("div", { className: "block" }, h("h2", { textContent: faults.length ? `${faults.length} of ${r.faults.days_checked} days look unusual` : "No unusual days found" }),
      faults.length ? h("ul", { className: "found" }, ...spans(faults).map(s => h("li", { textContent: `${s.from === s.to ? day(s.from) : day(s.from) + " to " + day(s.to)}: ${WHY[s.kind]}` }))) : h("p", { textContent: `${r.faults.days_checked} days were checked.` }),
      h("p", { className: "mut", textContent: "Holidays and visitors can look unusual too. The check misses some real faults, so ask your electrician or retailer if something seems wrong." })),
    h("div", { className: "block" }, h("h2", { textContent: "Your file" }), h("p", { textContent: `${d.rows.toLocaleString()} readings from ${day(d.from)} to ${day(d.to)}, ${d.minutes_between_readings} minutes apart.${fixed.length ? " " + fixed.join(", ") + "." : " Nothing needed fixing."}` }),
      h("h3", { textContent: "Electricity used in the last 14 days, kWh per half-hour" }), h("figure", { className: "chart", id: "c-hist", style: "margin-bottom:0" })));
  sunshine(r.sunshine);
  draw();
}
/* The homepage picture, made from this home's own readings: a column per day, a row per half-hour */
function sunshine(s) {
  $("own").hidden = !s;
  if (!s) return;
  const c = $("sunshine"), v = Uint8Array.from(atob(s.levels), ch => ch.charCodeAt(0));
  c.width = s.days; c.height = 48;
  const g = c.getContext("2d"), px = g.createImageData(s.days, 48);
  for (let d = 0; d < s.days; d++) for (let t = 0; t < 48; t++) px.data.set([255, 178, 26, v[d * 48 + t]], (t * s.days + d) * 4);
  g.putImageData(px, 0, 0);
  $("own-note").textContent = `Your sunshine: ${s.days} days from ${day(s.first_day + "T00:00")}. Dark columns are cloudy days, or days when the panels were off.`;
  c.setAttribute("aria-label", $("own-note").textContent);
}
function draw() {
  if (!current) return;
  const r = current.result, f = r.forecast, o = { minSpan: 0.5, digits: 2 };
  for (const [id, k] of [["c-solar", "solar_kwh"], ["c-load", "load_kwh"]])
    chart(id, f.timestamps, [{ name: "Forecast", color: "var(--fg)", values: f[k].map(v => v[1]), band: [f[k].map(v => v[0]), f[k].map(v => v[2])] }], "kWh", o);
  chart("c-hist", r.history.timestamps, [{ name: "Electricity used", color: "var(--fg)", values: r.history.load_kwh }], "kWh", o);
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
  try { render(await api("/uploads?" + q, { method: "POST", headers: { "Content-Type": "text/csv" }, body: file })); await loadMe(); scrollTo({ top: 0 }); }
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
