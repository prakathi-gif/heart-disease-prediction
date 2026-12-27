/* Dashboard tab. Uses $, esc, api, recordBand, bandClass, fillForm, showTab from script.js. */

const BANDS = [
  { name: "Low risk", short: "Low", cls: "safe" },
  { name: "Elevated risk", short: "Elevated", cls: "warn" },
  { name: "High risk", short: "High", cls: "risk" },
];
const AGE_GROUPS = [
  { label: "Under 45", test: (a) => a < 45 },
  { label: "45 to 54", test: (a) => a >= 45 && a < 55 },
  { label: "55 to 64", test: (a) => a >= 55 && a < 65 },
  { label: "65 and over", test: (a) => a >= 65 },
];
// known() leaves out patients whose value was entered as 0 (unknown).
const SIGNS = [
  { label: "Flat or falling ST slope", test: (r) => r.st_slope !== "Up" },
  { label: "No chest pain (asymptomatic)", test: (r) => r.chest_pain === "ASY" },
  { label: "Angina during exercise", test: (r) => r.exercise_angina === "Y" },
  { label: "ST depression of 1 or more", test: (r) => r.oldpeak >= 1 },
  { label: "Blood pressure 140 or more", test: (r) => r.resting_bp >= 140, known: (r) => r.resting_bp > 0 },
  { label: "Cholesterol 240 or more", test: (r) => r.cholesterol >= 240, known: (r) => r.cholesterol > 0 },
  { label: "High fasting blood sugar", test: (r) => r.fasting_bs === 1 },
];
const MIN_SAVED = 5;       // with fewer saved patients, open on the example patients
const LIST_SIZE = 8;

const dash = { data: null, source: null, sex: "", age: "", days: "", selected: null, showAll: false };
const dashBox = document.getElementById("dashboard-body");

const riskOf = (r) => Math.round(r.probability * 1000) / 10;
const share = (part, whole) => (whole ? Math.round((part / whole) * 100) : 0);
const patientName = (r) => r.patient_name || (dash.source === "example" ? "Example patient " : "Patient ") + r.id;
const countBand = (rows, band) => rows.filter((r) => recordBand(r) === band.name).length;

async function loadDashboard() {
  try {
    dash.data = await api("/api/dashboard");
    if (!dash.source) dash.source = dash.data.saved.length >= MIN_SAVED ? "saved" : "example";
    renderDashboard();
  } catch (err) {
    dashBox.innerHTML = `<div class="error" role="alert">${esc(err.message)}</div>`;
  }
}

function dashRows() {
  const age = AGE_GROUPS.find((g) => g.label === dash.age);
  let since = "";
  if (dash.source === "saved" && dash.days) {
    since = dayKey(new Date(Date.now() - (Number(dash.days) - 1) * 86400000));
  }
  return dash.data[dash.source].filter((r) =>
    (!dash.sex || r.sex === dash.sex) && (!age || age.test(r.age)) && (!since || r.created_at.slice(0, 10) >= since));
}

function dayKey(d) {
  return [d.getFullYear(), String(d.getMonth() + 1).padStart(2, "0"), String(d.getDate()).padStart(2, "0")].join("-");
}

/* ---------- page ---------- */

function renderDashboard() {
  const rows = dashRows();
  const flagged = rows.filter((r) => r.prediction === 1);
  const saved = dash.data.saved.length;
  if (!rows.some((r) => r.id === dash.selected)) {
    dash.selected = rows.length ? rows.reduce((a, b) => (b.probability > a.probability ? b : a)).id : null;
  }

  let html = toolbar();
  if (dash.source === "example") {
    html += `<p class="dash-note">These are example patients from the public study data. The model never saw them in training.
      ${saved ? `You have ${saved} saved ${saved === 1 ? "patient" : "patients"}; choose Saved patients to see ${saved === 1 ? "it" : "them"}.`
        : "Your own patients appear under Saved patients after you run an assessment."}</p>`;
  }

  if (!rows.length) {
    html += dash.data[dash.source].length
      ? `<div class="empty-state"><p>No patients match these filters.</p><button type="button" class="ghost" data-dash="reset">Clear filters</button></div>`
      : `<div class="empty-state"><p>No saved patients yet.</p><button type="button" class="ghost" data-dash="assess">Assess a patient</button></div>`;
    dashBox.innerHTML = html;
    return;
  }

  const avg = rows.reduce((sum, r) => sum + r.probability * 100, 0) / rows.length;
  html += `
    <div class="dash-main">
      <section class="dash-field">
        <h3 class="dash-headline">${flagged.length} of ${rows.length} ${rows.length === 1 ? "patient" : "patients"} flagged for follow-up</h3>
        <p class="dash-sub">Average estimated risk ${avg.toFixed(1)}%. Each dot is one patient; select a dot to see the details.</p>
        <div id="dash-dots"></div>
      </section>
      <aside class="dash-patient" id="dash-patient" aria-live="polite"></aside>
    </div>
    <div class="dash-pair">
      <section class="card"><h3>Highest risk first</h3><div id="dash-list"></div></section>
      <section class="card"><h3>Warning signs in each group</h3>${signsChart(rows, flagged)}</section>
    </div>
    <div class="${dash.source === "saved" ? "dash-pair" : ""}">
      <section class="card"><h3>Risk level by age and sex</h3>${groupChart(rows)}</section>
      ${dash.source === "saved" ? `<section class="card"><h3>Patients assessed over time</h3>${timeChart(rows)}</section>` : ""}
    </div>
    <div id="dash-tip" class="dash-tip" hidden></div>`;
  dashBox.innerHTML = html;
  drawDots(rows);
  drawList(rows);
  drawPatient(rows);
}

function toolbar() {
  const source = (key, label) => `<button type="button" data-source="${key}" aria-pressed="${dash.source === key}">${label}
    <span>${dash.data[key].length}</span></button>`;
  const select = (key, label, options) => `<label>${label}<select data-filter="${key}">${options.map(([v, t]) =>
    `<option value="${v}" ${dash[key] === v ? "selected" : ""}>${t}</option>`).join("")}</select></label>`;
  return `<div class="dash-tools">
    <div class="dash-source" role="group" aria-label="Patients shown">${source("saved", "Saved patients")}${source("example", "Example patients")}</div>
    <div class="dash-filters">
      ${select("sex", "Sex", [["", "All"], ["F", "Female"], ["M", "Male"]])}
      ${select("age", "Age", [["", "All"], ...AGE_GROUPS.map((g) => [g.label, g.label])])}
      ${dash.source === "saved" ? select("days", "Period", [["", "All time"], ["7", "Last 7 days"], ["30", "Last 30 days"]]) : ""}
    </div></div>`;
}

/* ---------- one dot per patient ---------- */

function drawDots(rows) {
  const box = $("#dash-dots");
  const W = Math.max(260, box.clientWidth);
  const t = dash.data.threshold_percent;
  const limits = [0, t, 50, 100];
  const xOf = (percent) => (percent / 100) * W;

  // Stack dots in columns. Columns are laid out inside each risk band, so no dot crosses a band limit.
  let size, dots, tallest;
  for (size = W < 500 ? 14 : 20; size >= 4; size -= 1) {
    const stacks = {};
    dots = [];
    tallest = 0;
    [...rows].sort((a, b) => a.probability - b.probability).forEach((r) => {
      const b = BANDS.findIndex((band) => band.name === recordBand(r));
      const left = xOf(limits[b]);
      const width = xOf(limits[b + 1]) - left;
      const columns = Math.max(1, Math.floor(width / size));
      const place = (r.probability * 100 - limits[b]) / (limits[b + 1] - limits[b]);
      const column = Math.min(columns - 1, Math.max(0, Math.floor(place * columns)));
      const level = (stacks[b + "-" + column] = (stacks[b + "-" + column] || 0) + 1);
      tallest = Math.max(tallest, level);
      dots.push({ r, x: left + (column + 0.5) * (width / columns), level, cls: BANDS[b].cls });
    });
    if (tallest * size <= 290) break;
  }
  size = Math.max(size, 4);
  const base = Math.max(W < 500 ? 120 : 280, tallest * size + 12);
  const H = base + 26;
  const ticks = [0, t, 50, 75, 100];

  box.innerHTML = `
    <div class="zones" style="grid-template-columns:${t}fr ${50 - t}fr 50fr">${BANDS.map((band) => {
      const n = countBand(rows, band);
      return `<div class="zone ${band.cls}"><strong>${n}</strong><span>${band.short}</span></div>`;
    }).join("")}</div>
    <svg class="dots" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" tabindex="0" role="group"
      aria-label="Patients placed by estimated risk. Use the left and right arrow keys to move between patients.">
      ${[t, 50].map((v) => `<line class="limit" x1="${xOf(v)}" x2="${xOf(v)}" y1="0" y2="${base}"/>`).join("")}
      <line class="axis" x1="0" x2="${W}" y1="${base}" y2="${base}"/>
      ${ticks.map((v) => `<text x="${xOf(v)}" y="${base + 18}" text-anchor="${v === 0 ? "start" : v === 100 ? "end" : "middle"}">${v}%</text>`).join("")}
      ${dots.map((d) => `<circle class="pt ${d.cls}" data-id="${d.r.id}" cx="${d.x.toFixed(1)}" cy="${(base - 3 - (d.level - 0.5) * size).toFixed(1)}"
        r="${size / 2 - 1}" data-tip="${esc(patientName(d.r))}: ${riskOf(d.r)}% risk"/>`).join("")}
    </svg>
    <p class="axis-title">Estimated risk of heart disease. Follow-up starts at ${t}%.</p>`;
}

function selectPatient(id) {
  dash.selected = id;
  drawPatient(dashRows());
}

function drawPatient(rows) {
  const r = rows.find((row) => row.id === dash.selected);
  document.querySelectorAll("#dash-dots .pt").forEach((c) => c.classList.toggle("on", Number(c.dataset.id) === r.id));
  document.querySelectorAll("#dash-list [data-pick]").forEach((b) => b.setAttribute("aria-pressed", Number(b.dataset.pick) === r.id));
  const band = recordBand(r);
  const signs = SIGNS.filter((s) => (!s.known || s.known(r)) && s.test(r));
  const facts = [
    ["Blood pressure", r.resting_bp ? r.resting_bp + " mm Hg" : "Not known"],
    ["Cholesterol", r.cholesterol ? r.cholesterol + " mg/dL" : "Not known"],
    ["Max heart rate", r.max_hr + " bpm"],
  ];
  if (r.actual !== undefined) facts.push(["Actual diagnosis", r.actual ? "Heart disease" : "No heart disease"]);
  if (r.created_at) facts.push(["Assessed", r.created_at.slice(0, 16)]);
  $("#dash-patient").innerHTML = `
    <h3>${esc(patientName(r))}</h3>
    <p class="who">${r.sex === "M" ? "Male" : "Female"}, ${r.age} years</p>
    <p class="risk"><strong>${riskOf(r)}%</strong> <span class="band ${bandClass(band)}">${band}</span></p>
    <h4>Warning signs</h4>
    ${signs.length ? `<ul>${signs.map((s) => `<li>${s.label}</li>`).join("")}</ul>` : "<p>None of the signs tracked here.</p>"}
    <dl>${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>
    <button type="button" class="ghost" data-dash="open">Open in Assessment</button>`;
}

/* ---------- list ---------- */

function drawList(rows) {
  const sorted = [...rows].sort((a, b) => b.probability - a.probability);
  const shown = dash.showAll ? sorted : sorted.slice(0, LIST_SIZE);
  $("#dash-list").innerHTML = `<div class="dash-scroll"><table><thead><tr><th>Patient</th><th class="num">Age</th>
      <th>Sex</th><th class="num">Risk</th><th>Level</th></tr></thead><tbody>${shown.map((r) => `<tr>
      <td><button type="button" class="pick" data-pick="${r.id}" aria-pressed="${r.id === dash.selected}">${esc(patientName(r))}</button></td>
      <td class="num">${r.age}</td><td>${r.sex === "M" ? "Male" : "Female"}</td><td class="num">${riskOf(r).toFixed(1)}%</td>
      <td><span class="tag ${bandClass(recordBand(r))}">${recordBand(r).replace(" risk", "")}</span></td></tr>`).join("")}</tbody></table></div>
    ${sorted.length > LIST_SIZE ? `<button type="button" class="ghost" data-dash="all">${dash.showAll ? `Show top ${LIST_SIZE}` : `Show all ${sorted.length}`}</button>` : ""}`;
}

/* ---------- charts ---------- */

function signsChart(rows, flagged) {
  const low = rows.filter((r) => r.prediction === 0);
  const rate = (group, sign) => {
    const known = group.filter((r) => !sign.known || sign.known(r));
    return known.length ? share(known.filter(sign.test).length, known.length) : null;
  };
  const lines = SIGNS.map((s) => ({ label: s.label, a: rate(flagged, s), b: rate(low, s) }))
    .sort((x, y) => (y.a - y.b) - (x.a - x.b));
  const text = (v) => (v === null ? "no data" : v + "%");
  return `<p class="dash-sub">Share of patients who have each sign.</p>
    <ul class="keys"><li><i class="k flagged"></i>Flagged (${flagged.length})</li><li><i class="k low"></i>Low risk (${low.length})</li></ul>
    ${lines.map((l) => {
      const ends = [l.a, l.b].filter((v) => v !== null);
      const from = Math.min(...ends), to = Math.max(...ends);
      return `<div class="sign" data-tip="${l.label}: ${text(l.a)} of flagged, ${text(l.b)} of low risk">
        <span>${l.label}</span>
        <div class="track">${ends.length === 2 ? `<b style="left:${from}%;width:${to - from}%"></b>` : ""}
          ${l.b !== null ? `<i class="k low" style="left:${l.b}%"></i>` : ""}${l.a !== null ? `<i class="k flagged" style="left:${l.a}%"></i>` : ""}</div>
        <span class="num">${l.a === null ? "–" : l.a + "%"} vs ${l.b === null ? "–" : l.b + "%"}</span></div>`;
    }).join("")}`;
}

function bandKeys() {
  return `<ul class="keys">${BANDS.map((b) => `<li><i class="sw ${b.cls}"></i>${b.name}</li>`).join("")}</ul>`;
}

function groupChart(rows) {
  const groups = [...AGE_GROUPS.map((g) => [g.label, rows.filter((r) => g.test(r.age))]),
    ["Female", rows.filter((r) => r.sex === "F")], ["Male", rows.filter((r) => r.sex === "M")]];
  return bandKeys() + groups.map(([label, group], i) => `<div class="group ${i === AGE_GROUPS.length ? "gap" : ""}">
    <span>${label}</span>
    <div class="stack">${BANDS.map((b) => {
      const n = countBand(group, b);
      const p = share(n, group.length);
      return n ? `<b class="${b.cls} ${p < 25 ? "slim" : ""}" style="flex:${n}" data-tip="${label}, ${b.name.toLowerCase()}: ${n} (${p}%)">${p >= 12 ? p + "%" : ""}</b>` : "";
    }).join("")}</div>
    <span class="num">${group.length} ${group.length === 1 ? "patient" : "patients"}</span></div>`).join("");
}

function timeChart(rows) {
  const days = rows.map((r) => r.created_at.slice(0, 10)).sort();
  const first = new Date(days[0] + "T12:00"), last = new Date(days[days.length - 1] + "T12:00");
  const daily = (last - first) / 86400000 <= 30;
  const buckets = [];
  if (daily) {
    // At least a week, so a single day does not become one giant bar.
    const start = new Date(Math.min(first, new Date(last).setDate(last.getDate() - 6)));
    for (const d = start; d <= last; d.setDate(d.getDate() + 1)) {
      buckets.push({ key: dayKey(d), label: d.toLocaleDateString(undefined, { day: "numeric", month: "short" }) });
    }
  } else {
    for (const d = new Date(first.getFullYear(), first.getMonth(), 1, 12); d <= last; d.setMonth(d.getMonth() + 1)) {
      buckets.push({ key: dayKey(d).slice(0, 7), label: d.toLocaleDateString(undefined, { month: "short", year: "2-digit" }) });
    }
  }
  buckets.forEach((b) => { b.rows = rows.filter((r) => r.created_at.startsWith(b.key)); });
  const top = Math.max(...buckets.map((b) => b.rows.length));
  const every = Math.ceil(buckets.length / 6);
  return `${bandKeys()}<p class="dash-sub">Busiest ${daily ? "day" : "month"}: ${top} ${top === 1 ? "patient" : "patients"}.</p>
    <div class="cols">${buckets.map((b, i) => `<div class="col" data-tip="${b.label}: ${b.rows.length} assessed, ${b.rows.filter((r) => r.prediction).length} flagged">
      <div class="pile" style="height:${(b.rows.length / top) * 100}%">${[...BANDS].reverse().map((band) => {
        const n = countBand(b.rows, band);
        return n ? `<b class="${band.cls}" style="flex:${n}"></b>` : "";
      }).join("")}</div></div>`).join("")}</div>
    <div class="col-labels">${buckets.map((b, i) => `<span>${i % every === 0 ? `<em>${b.label}</em>` : ""}</span>`).join("")}</div>`;
}

/* ---------- events ---------- */

function renderKeepingFocus(selector) {
  renderDashboard();
  const el = dashBox.querySelector(selector);
  if (el) el.focus();
}

dashBox.addEventListener("click", (event) => {
  const el = event.target.closest("[data-source], [data-id], [data-pick], [data-dash]");
  if (!el) return;
  if (el.dataset.source) {
    Object.assign(dash, { source: el.dataset.source, selected: null, showAll: false });
    renderKeepingFocus(`[data-source="${dash.source}"]`);
  } else if (el.dataset.id || el.dataset.pick) {
    selectPatient(Number(el.dataset.id || el.dataset.pick));
  } else if (el.dataset.dash === "reset") {
    Object.assign(dash, { sex: "", age: "", days: "" });
    renderKeepingFocus('[data-filter="sex"]');
  } else if (el.dataset.dash === "all") {
    dash.showAll = !dash.showAll;
    drawList(dashRows());
    dashBox.querySelector('[data-dash="all"]').focus();
  } else if (el.dataset.dash === "assess") {
    showTab("predict");
  } else if (el.dataset.dash === "open") {
    openRecord(dash.data[dash.source].find((r) => r.id === dash.selected));
  }
});

dashBox.addEventListener("change", (event) => {
  const key = event.target.dataset.filter;
  if (!key) return;
  dash[key] = event.target.value;
  renderKeepingFocus(`[data-filter="${key}"]`);
});

dashBox.addEventListener("keydown", (event) => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  if (!step || !event.target.closest(".dots")) return;
  event.preventDefault();
  const order = dashRows().sort((a, b) => a.probability - b.probability);
  const next = order[order.findIndex((r) => r.id === dash.selected) + step];
  if (next) selectPatient(next.id);
});

dashBox.addEventListener("pointermove", (event) => {
  const tip = document.getElementById("dash-tip");
  if (!tip) return;
  const el = event.target.closest("[data-tip]");
  tip.hidden = !el;
  if (!el) return;
  tip.textContent = el.dataset.tip;
  tip.style.left = Math.max(8, Math.min(event.clientX + 12, window.innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top = Math.max(8, event.clientY - tip.offsetHeight - 10) + "px";
});
dashBox.addEventListener("pointerleave", () => {
  const tip = document.getElementById("dash-tip");
  if (tip) tip.hidden = true;
});

let dashResize = null;
window.addEventListener("resize", () => {
  clearTimeout(dashResize);
  dashResize = setTimeout(() => {
    if (!document.getElementById("dash-dots") || !dashBox.clientWidth) return;
    drawDots(dashRows());
    drawPatient(dashRows());
  }, 150);
});
