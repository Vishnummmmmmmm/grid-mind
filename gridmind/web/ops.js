"use strict";
let hours = 48, homes = [], timer;
const store = { get: () => sessionStorage.getItem("gm-key") || "", set: v => sessionStorage.setItem("gm-key", v), clear: () => sessionStorage.removeItem("gm-key") };
const money = v => (v <= -0.005 ? "-$" : "$") + Math.abs(v).toFixed(2);

async function get(path) {
  const r = await fetch(path, { headers: { "X-API-Key": store.get() } });
  if (r.status === 401) throw Object.assign(new Error("key"), { auth: true });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "The server returned an error (" + r.status + ").");
  return r.json();
}

const LABEL = { ok: "Healthy", fault: "Fault", tampering: "Possible tampering", no_data: "No data" };
function cell(row, content, cls) { const td = document.createElement("td"); if (cls) td.className = cls; td.append(content); row.append(td); return td; }
function drawHomes() {
  const body = $("homes"), rank = h => (h.status && h.status !== "ok" ? 0 : h.mode === "safe" ? 1 : 2);
  const list = homes.filter(h => !$("only").checked || rank(h) < 2).sort((a, b) => rank(a) - rank(b) || a.home_id - b.home_id);
  body.replaceChildren(...list.map(h => {
    const tr = document.createElement("tr");
    cell(tr, String(h.home_id));
    const s = document.createElement("span"), held = h.mode === "safe" && h.status === "ok";
    s.className = "st " + (rank(h) === 0 ? "bad" : held ? "watch" : "");
    s.textContent = !h.status ? "Not checked yet" : held ? "Recovering" : LABEL[h.status];
    const td = cell(tr, s);
    if (h.reason) { const w = document.createElement("span"); w.className = "why"; w.textContent = ", " + h.reason; td.append(w); }
    const soc = document.createElement("span"), fill = document.createElement("i"), pct = Math.round(100 * h.soc_kwh / 13.5);
    soc.className = "soc"; fill.style.width = pct + "%"; soc.append(fill);
    cell(tr, soc).append(pct + "%");
    const p = h.setpoint_kw;
    cell(tr, h.mode === "safe" ? "Hold (safe mode)" : p == null ? "None" : Math.abs(p) < 0.05 ? "Hold" : `${p > 0 ? "Charge" : "Discharge"} ${Math.abs(p).toFixed(1)} kW`, "n");
    cell(tr, h.kwp.toFixed(1) + " kW", "n");
    cell(tr, h.saving == null ? "None yet" : money(h.saving), "n");
    return tr;
  }));
  if (!list.length) { const tr = document.createElement("tr"); cell(tr, homes.length ? "Every home is healthy and under control." : "No homes registered. Send them to POST /ingest.").colSpan = 6; body.append(tr); }
}

function drawSummary(s) {
  $("asof").textContent = s.as_of ? "Data to " + stamp(s.as_of) + " (market time)" : "Waiting for the first data";
  const p = s.peak_import;
  $("headline").textContent = p.reduction_pct == null ? "No half-hours have been settled yet."
    : Math.abs(p.reduction_pct) < 0.5 ? `Batteries have not changed the highest fleet peak of ${p.without_kw} kW.`
    : p.reduction_pct > 0 ? `Batteries cut the highest fleet peak by ${p.reduction_pct}%, from ${p.without_kw} to ${p.with_kw} kW.`
    : `Charging raised the highest fleet peak by ${-p.reduction_pct}%, from ${p.without_kw} to ${p.with_kw} kW.`;
  const ok = s.status.ok || 0, facts = [["Saved so far", money(s.savings_to_date)], ["Energy stored", `${s.stored_kwh} of ${s.capacity_kwh} kWh`], ["Healthy homes", `${ok} of ${s.homes}`], ["Half-hours settled", String(s.half_hours_settled)]];
  $("facts").replaceChildren(...facts.map(([k, v]) => { const d = document.createElement("div"), t = document.createElement("dt"), b = document.createElement("dd"); t.textContent = k; b.textContent = v; d.append(t, b); return d; }));
  $("foot").textContent = `Model ${s.model_version}, ${s.controller.toUpperCase()} controller. Savings are measured against the same homes without batteries.`;
}

async function refresh() {
  clearTimeout(timer);
  try {
    const summary = await get("/fleet/summary");
    $("login").hidden = true; $("main").hidden = false; $("signout").hidden = !store.get();
    drawSummary(summary);
    const parts = await Promise.allSettled([get("/fleet/homes"), get("/fleet/history?hours=" + hours), get("/fleet/outlook"), get("/monitoring/accuracy")]);
    const [h, hist, out, acc] = parts.map(p => p.value);
    if (h) { homes = h; drawHomes(); }
    if (hist) {
      const g = hist.grid;
      chart("grid", g.map(r => r.ts), [{ name: "Without batteries", color: "var(--fg)", dash: "3 5", values: g.map(r => r.without_kw) }, { name: "With batteries", color: "var(--sun)", values: g.map(r => r.with_kw) }], "kW");
      const price = hist.price.filter(r => g.length && r.ts >= g[0].ts);  // same time axis as the chart above
      chart("price", price.map(r => r.ts), [{ name: "Price", color: "var(--fg)", values: price.map(r => r.price) }], "$/MWh");
    }
    if (out) for (const [id, key, color, unit] of [["f-solar", "solar_kw", "var(--fg)", "kW"], ["f-load", "load_kw", "var(--fg)", "kW"], ["f-price", "price_per_mwh", "var(--fg)", "$/MWh"]])
      chart(id, out.timestamps, [{ name: "Forecast", color, values: out[key].map(v => v[1]), bandOpacity: .5, band: [out[key].map(v => v[0]), out[key].map(v => v[2])] }], unit);
    if (acc) {
      const names = Object.keys(acc.last_7_days);
      $("drift").textContent = !names.length ? "Accuracy appears once the first stored forecasts can be checked." : acc.retrain_recommended ? "Retraining recommended: " + acc.drifting.join(", ") + " error is more than 30% above its level at release." : "No drift detected.";
      $("acc").replaceChildren(...names.map(n => { const tr = document.createElement("tr"), v = acc.last_7_days[n], ref = acc.at_release_nmae_pct[n]; cell(tr, n[0].toUpperCase() + n.slice(1)); cell(tr, v.nmae_pct + "%", "n"); cell(tr, ref == null ? "Not recorded" : ref + "%", "n"); cell(tr, v.coverage_pct + "%", "n"); return tr; }));
    }
    const bad = parts.find(p => p.status === "rejected");
    $("problem").hidden = !bad; if (bad) $("problem").textContent = "Some panels could not load: " + bad.reason.message;
  } catch (e) {
    if (e.auth) { $("login-error").textContent = store.get() ? "That key was not accepted. Check it and try again." : ""; store.clear(); $("main").hidden = true; $("signout").hidden = true; $("login").hidden = false; $("asof").textContent = "Locked"; $("key").focus(); return; }
    $("main").hidden = false; $("problem").hidden = false; $("problem").textContent = "Cannot reach the fleet service. Retrying every 30 seconds. " + e.message;
  }
  timer = setTimeout(refresh, 30000);
}

$("login").addEventListener("submit", e => { e.preventDefault(); store.set($("key").value.trim()); $("key").value = ""; refresh(); });
$("signout").addEventListener("click", () => { store.clear(); location.reload(); });
$("only").addEventListener("change", drawHomes);
document.querySelectorAll("[data-hours]").forEach(b => b.addEventListener("click", () => { hours = +b.dataset.hours; document.querySelectorAll("[data-hours]").forEach(o => o.setAttribute("aria-pressed", o === b)); refresh(); }));
let resize; addEventListener("resize", () => { clearTimeout(resize); resize = setTimeout(refresh, 200); });
refresh();
