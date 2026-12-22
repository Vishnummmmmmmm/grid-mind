"use strict";
const form = document.querySelector("form"), err = document.getElementById("error"), btn = form.querySelector("button[type=submit]"), signup = form.dataset.mode === "signup";
async function send(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (r.ok) return j;
  const d = j.detail;
  throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d[0].msg.replace(/^Value error, /, "") : "Something went wrong on our side. Try again in a minute.");
}
form.addEventListener("submit", async e => {
  e.preventDefault();
  err.textContent = "";
  const f = form.elements, email = f.email.value.trim(), password = f.password.value;
  f.email.removeAttribute("aria-invalid"); f.password.removeAttribute("aria-invalid");
  const fail = (el, msg) => { err.textContent = msg; el.setAttribute("aria-invalid", "true"); el.focus(); };
  if (!/^\S+@\S+\.\S+$/.test(email)) return fail(f.email, "Enter a full email address, such as sam@example.com.");
  if (signup && password.length < 10) return fail(f.password, "Use at least 10 characters for the password.");
  if (!password) return fail(f.password, "Enter your password.");
  if (signup && !f.accept.checked) return fail(f.accept, "Tick the box to confirm you have read the privacy page.");
  btn.disabled = true;
  try {
    await send(signup ? "/api/signup" : "/api/login", signup ? { email, password, accept_privacy: true, improve_consent: f.improve.checked } : { email, password });
    location.href = "/my-home";
  } catch (x) { err.textContent = x.message === "Failed to fetch" ? "Cannot reach GridMind. Check your connection and try again." : x.message; btn.disabled = false; }
});
