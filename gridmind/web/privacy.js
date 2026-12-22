"use strict";
fetch("/api/site").then(r => r.json()).then(s => {
  if (!s.contact) return;
  const a = document.createElement("a"); a.href = "mailto:" + s.contact; a.textContent = s.contact;
  document.getElementById("contact").replaceChildren("Questions about your data: ", a);
}).catch(() => {});
