const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function esc(value) {
  return String(value).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Calls the Flask API and returns the JSON. Throws an Error with .details on failure.
async function api(url, options) {
  const response = await fetch(url, options);
  let data = {};
  try { data = await response.json(); } catch (e) { /* empty body */ }
  if (!response.ok) {
    const err = new Error(data.error || "Something went wrong. Is the server running?");
    err.details = data.details || [];
    throw err;
  }
  return data;
}

function showError(box, err) {
  const list = err.details && err.details.length
    ? "<ul>" + err.details.map((d) => `<li>${esc(d)}</li>`).join("") + "</ul>" : "";
  box.innerHTML = esc(err.message) + list;
  box.hidden = false;
}

const HEART_BODY = "M60 106 C22 76 6 54 6 37 C6 21 18 10 33 10 C45 10 54 17 60 27 C66 17 75 10 87 10 C102 10 114 21 114 37 C114 54 98 76 60 106 Z";

/* ---------- tabs ---------- */

function showTab(name) {
  $$(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
  $$(".panel").forEach((panel) => panel.classList.toggle("active", panel.id === "tab-" + name));
  if (name === "history") loadHistory();
  if (name === "dashboard") loadDashboard();
  if (name === "model") loadModelInfo();
}
$$(".tab").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));

/* ---------- form helpers ---------- */

const form = $("#patient-form");

const DEFAULTS = { PatientName: "", Age: 54, Sex: "M", ChestPainType: "ATA", RestingBP: 130, Cholesterol: 220,
  FastingBS: 0, RestingECG: "Normal", MaxHR: 140, ExerciseAngina: "N", Oldpeak: 0.6, ST_Slope: "Up" };

const PRESETS = {
  low: { Age: 35, Sex: "F", ChestPainType: "ATA", RestingBP: 118, Cholesterol: 190, FastingBS: 0,
    RestingECG: "Normal", MaxHR: 172, ExerciseAngina: "N", Oldpeak: 0, ST_Slope: "Up" },
  mixed: { Age: 52, Sex: "F", ChestPainType: "NAP", RestingBP: 138, Cholesterol: 235, FastingBS: 0,
    RestingECG: "Normal", MaxHR: 150, ExerciseAngina: "N", Oldpeak: 1, ST_Slope: "Flat" },
  high: { Age: 61, Sex: "M", ChestPainType: "ASY", RestingBP: 150, Cholesterol: 270, FastingBS: 1,
    RestingECG: "ST", MaxHR: 112, ExerciseAngina: "Y", Oldpeak: 2.4, ST_Slope: "Down" },
};

function setBeat(bpm) {
  const n = Number(bpm);
  if (!n) return;
  document.documentElement.style.setProperty("--beat", Math.max(0.4, 60 / n).toFixed(2) + "s");
  $("#bpm-out").textContent = Math.round(n);
}

function fieldChanged(name) {
  const out = document.querySelector(`[data-out="${name}"]`);
  if (out) out.textContent = form.elements[name].value;
  if (name === "MaxHR") setBeat(form.elements.MaxHR.value);
}

function setField(name, value) {
  const field = form.elements[name];
  if (!field) return;
  if (field instanceof RadioNodeList) {
    field.value = String(value);
  } else {
    field.value = value;
    const range = document.querySelector(`[data-sync="${name}"]`);
    if (range) range.value = value;
  }
  fieldChanged(name);
}

function fillForm(values) {
  Object.entries(values).forEach(([name, value]) => setField(name, value));
}

function readForm() {
  return Object.fromEntries(new FormData(form).entries());
}

$$("[data-sync]").forEach((range) => {
  const name = range.dataset.sync;
  const number = form.elements[name];
  range.addEventListener("input", () => { number.value = range.value; fieldChanged(name); });
  number.addEventListener("input", () => { range.value = number.value; fieldChanged(name); });
});
form.addEventListener("input", (e) => e.target.classList.remove("invalid"));

$$("[data-preset]").forEach((button) => button.addEventListener("click", () => {
  const key = button.dataset.preset;
  if (key === "reset") {
    fillForm(DEFAULTS);
    showEmptyResult();
    return;
  }
  fillForm({ PatientName: form.elements.PatientName.value, ...PRESETS[key] });
  form.requestSubmit();
}));

/* ---------- predict ---------- */

let lastResult = null;
let lastData = null;

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = $("#predict-btn");
  const errorBox = $("#form-error");
  errorBox.hidden = true;
  button.disabled = true;
  button.textContent = "Predicting...";

  const data = readForm();
  try {
    const result = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    lastResult = result;
    lastData = data;
    renderResult(result, data);
  } catch (err) {
    showError(errorBox, err);
    (err.details || []).forEach((d) => {
      const field = form.elements[d.split(" ")[0]];
      if (field && field.classList) field.classList.add("invalid");
    });
  } finally {
    button.disabled = false;
    button.textContent = "Predict risk";
  }
});

function showEmptyResult() {
  lastResult = null;
  $("#result").innerHTML = `<div class="res-empty">
    <img src="/static/images/heart.png" alt="Illustration of the human heart">
    <h2>Ready when you are</h2>
    <p>Fill in the patient details, or pick an example, then select Predict risk. The estimate, the reasons behind it and a what-if simulator appear here.</p></div>`;
}

function bandClass(band) {
  return band === "Low risk" ? "safe" : band === "Elevated risk" ? "warn" : "risk";
}

function heartMeter(percent) {
  return `<svg class="heart-meter beating" viewBox="0 0 120 112" aria-hidden="true">
    <defs><linearGradient id="hm-grad" x1="0" y1="1" x2="0" y2="0">
      <stop offset="${percent}%" stop-color="#d92d43"/><stop offset="${percent}%" stop-color="#f6d9de"/></linearGradient></defs>
    <path d="${HEART_BODY}" fill="url(#hm-grad)" stroke="#a8192e" stroke-width="2.5"/></svg>`;
}

function factorItem(factor, maxImpact) {
  const direction = factor.effect === "increases" ? "up" : "down";
  const width = Math.max(4, (Math.abs(factor.impact) / maxImpact) * 100);
  const sign = factor.impact > 0 ? "+" : "";
  return `<li class="factor ${direction}">
    <div class="factor-head"><strong>${esc(factor.title)}</strong><span>${esc(factor.value)}</span></div>
    <div class="bar"><b style="width:${width}%"></b></div>
    <div class="factor-note"><span>${esc(factor.why)}</span><span class="pts">${sign}${factor.impact} pts</span></div>
  </li>`;
}

const VERDICTS = {
  "Low risk": (t) => `<strong>Low risk</strong>Below the ${t}% alert threshold. Keep up regular check-ups and healthy habits.`,
  "Elevated risk": (t) => `<strong>Elevated risk</strong>At or above the ${t}% alert threshold. A doctor's review is recommended.`,
  "High risk": (t) => `<strong>High risk</strong>Well above the ${t}% alert threshold. Please see a doctor soon.`,
};

const SIM_FIELDS = [
  { name: "RestingBP", label: "Resting blood pressure", min: 80, max: 220, step: 1, unit: " mm Hg" },
  { name: "Cholesterol", label: "Cholesterol", min: 100, max: 500, step: 1, unit: " mg/dL" },
  { name: "MaxHR", label: "Max heart rate", min: 60, max: 210, step: 1, unit: " bpm" },
  { name: "Oldpeak", label: "ST depression", min: 0, max: 6, step: 0.1, unit: "" },
];

function renderResult(r, data) {
  const risk = r.probability_percent;
  const t = r.threshold_percent;
  const cls = bandClass(r.band);
  const pinLeft = Math.min(Math.max(risk, 4), 96);
  const increasing = r.factors.filter((f) => f.effect === "increases").slice(0, 5);
  const lowering = r.factors.filter((f) => f.effect === "lowers").slice(0, 3);
  const maxImpact = Math.max(5, ...r.factors.map((f) => Math.abs(f.impact)));
  const name = data.PatientName ? esc(data.PatientName) : "";

  let html = `<h2>Result${name ? " for " + name : ""}</h2>
    <div class="res-top">${heartMeter(risk)}
      <div><div class="res-num" id="res-num">${risk}%</div>
      <div class="res-label">estimated risk of heart disease</div>
      <span class="band ${cls}">${r.band}</span></div></div>
    <div class="verdict ${cls}">${VERDICTS[r.band](t)}</div>
    <div class="ruler" style="--t:${t}%">
      <div class="ruler-track"></div>
      <div class="ruler-tick" style="left:${t}%"><span>Alert threshold ${t}%</span></div>
      <div class="ruler-pin" style="left:${pinLeft}%"><span>${risk}%</span><i></i></div>
    </div>
    <div class="ruler-ends"><span>0%</span><span>100%</span></div>`;

  html += '<div class="factors">';
  if (r.reference_percent !== null && r.reference_percent !== undefined) {
    html += `<p class="shap-note">How this risk is built up (SHAP): a healthy reference person scores
      <strong>${r.reference_percent}%</strong>. Each input below adds or removes points, and together they add up to
      this patient's <strong>${risk}%</strong>.</p>`;
  }
  html += increasing.length
    ? `<h3>What raised the risk</h3><ul>${increasing.map((f) => factorItem(f, maxImpact)).join("")}</ul>`
    : "<h3>What raised the risk</h3><p class='note'>No input raised the risk noticeably compared with a low-risk reference patient.</p>";
  if (lowering.length) {
    html += `<h3>What lowered the risk</h3><ul>${lowering.map((f) => factorItem(f, maxImpact)).join("")}</ul>`;
  }
  html += "</div>";

  html += `<div class="sim"><h3>What-if simulator</h3>
    <p class="hint">Drag a slider to see how the risk would change. These tests are not saved.</p>
    ${SIM_FIELDS.map((f) => `<div class="sim-row"><label for="sim-${f.name}">${f.label}</label>
      <output id="sim-out-${f.name}">${data[f.name]}${f.unit}</output>
      <input type="range" id="sim-${f.name}" data-sim="${f.name}" min="${f.min}" max="${f.max}" step="${f.step}" value="${Math.min(Math.max(Number(data[f.name]) || f.min, f.min), f.max)}"></div>`).join("")}
    <div class="sim-out"><span>Simulated risk</span><strong id="sim-risk">${risk}%</strong><span class="delta" id="sim-delta"></span></div></div>`;

  if (r.advice.length) {
    html += `<div class="advice"><h3>What can help</h3><ul>${r.advice.map((a) =>
      `<li><strong>${esc(a.title)}</strong>${esc(a.tip)}</li>`).join("")}</ul></div>`;
  }
  if (r.imputed.length) {
    html += `<p class="note">A value of 0 for ${r.imputed.map(esc).join(" and ")} was treated as missing and estimated from similar patients.</p>`;
  }
  html += `<p class="note">Points show how much the risk would drop if that input were replaced by a low-risk reference value.</p>
    <div class="actions"><button type="button" class="ghost" id="print-btn">Print report</button>
    <button type="button" class="ghost" id="new-btn">New patient</button></div>`;

  $("#result").innerHTML = html;
  $("#print-btn").addEventListener("click", printReport);
  $("#new-btn").addEventListener("click", () => { fillForm(DEFAULTS); showEmptyResult(); window.scrollTo({ top: 0, behavior: "smooth" }); });
  $$("[data-sim]").forEach((slider) => slider.addEventListener("input", onSimInput));
}

/* what-if simulator */
let simTimer = null;
let simCounter = 0;

function onSimInput(event) {
  const field = SIM_FIELDS.find((f) => f.name === event.target.dataset.sim);
  $("#sim-out-" + field.name).textContent = event.target.value + field.unit;
  clearTimeout(simTimer);
  simTimer = setTimeout(runSimulation, 200);
}

async function runSimulation() {
  if (!lastResult) return;
  const payload = { ...lastData, save: false, explain: false };
  SIM_FIELDS.forEach((f) => { payload[f.name] = $("#sim-" + f.name).value; });
  const ticket = ++simCounter;
  try {
    const sim = await api("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    if (ticket !== simCounter) return;   // a newer slider move is already on its way
    const diff = Math.round((sim.probability_percent - lastResult.probability_percent) * 10) / 10;
    $("#sim-risk").textContent = sim.probability_percent + "%";
    const delta = $("#sim-delta");
    delta.textContent = diff === 0 ? "same as entered" : (diff > 0 ? "+" : "") + diff + " pts vs entered";
    delta.className = "delta " + (diff < 0 ? "good" : diff > 0 ? "bad" : "");
    const meterStops = $$("#hm-grad stop");
    meterStops.forEach((s) => s.setAttribute("offset", sim.probability_percent + "%"));
    $("#res-num").textContent = sim.probability_percent + "%";
    $(".ruler-pin").style.left = Math.min(Math.max(sim.probability_percent, 4), 96) + "%";
    $(".ruler-pin span").textContent = sim.probability_percent + "%";
  } catch (err) { /* ignore simulator errors */ }
}

/* printable report */
function printReport() {
  const r = lastResult, d = lastData;
  if (!r) return;
  const rows = [["Age", d.Age], ["Sex", d.Sex === "M" ? "Male" : "Female"], ["Chest pain type", d.ChestPainType],
    ["Resting blood pressure", d.RestingBP + " mm Hg"], ["Cholesterol", d.Cholesterol + " mg/dL"],
    ["Fasting blood sugar above 120", d.FastingBS === "1" ? "Yes" : "No"], ["Resting ECG", d.RestingECG],
    ["Max heart rate", d.MaxHR + " bpm"], ["Exercise angina", d.ExerciseAngina === "Y" ? "Yes" : "No"],
    ["ST depression (Oldpeak)", d.Oldpeak], ["ST slope", d.ST_Slope]];
  const heart = '<img src="/static/images/heart.png" alt="Heart">';
  $("#print-report").innerHTML = `
    <div class="rp-head"><div><h1>CardioScreen report</h1>
      <div>${new Date().toLocaleString()}</div></div>${heart}</div>
    <p><strong>Patient:</strong> ${esc(d.PatientName || "Not provided")}</p>
    <div class="rp-risk">${r.probability_percent}% <span style="font-size:14pt">(${r.band})</span></div>
    <p>Alert threshold: ${r.threshold_percent}%</p>
    <h3>Inputs</h3><table>${rows.map(([k, v]) => `<tr><th>${k}</th><td>${esc(v)}</td></tr>`).join("")}</table>
    <h3>Main factors that raised the risk</h3>
    <table>${r.factors.filter((f) => f.effect === "increases").slice(0, 5).map((f) =>
      `<tr><th>${esc(f.title)}</th><td>${esc(f.value)}</td><td>+${f.impact} pts</td></tr>`).join("") || "<tr><td>None</td></tr>"}</table>
    ${r.advice.length ? "<h3>Suggestions</h3><ul>" + r.advice.map((a) => `<li>${esc(a.tip)}</li>`).join("") + "</ul>" : ""}
    <p style="font-size:10pt">This report is a screening estimate from a student project and is not a medical diagnosis. Please consult a doctor.</p>`;
  window.print();
}

/* ---------- bulk predict ---------- */

let bulkRows = [];
const INPUT_COLUMNS = ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
  "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"];
const TABLE_COLUMNS = ["Status", "RiskPercent", ...INPUT_COLUMNS];   // results first, so they stay visible
const CSV_COLUMNS = [...INPUT_COLUMNS, "RiskPercent", "Status"];

$("#bulk-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const errorBox = $("#bulk-error");
  const button = $("#bulk-btn");
  errorBox.hidden = true;
  $("#bulk-result").innerHTML = "";

  const file = $("#bulk-file").files[0];
  if (!file) { showError(errorBox, new Error("Choose a CSV file first.")); return; }
  const body = new FormData();
  body.append("file", file);

  button.disabled = true;
  button.textContent = "Predicting...";
  try {
    renderBulk(await api("/api/predict-bulk", { method: "POST", body }));
  } catch (err) {
    showError(errorBox, err);
  } finally {
    button.disabled = false;
    button.textContent = "Predict for all patients";
  }
});

function renderBulk(data) {
  bulkRows = data.rows;
  const pct = (n) => Math.round((n / data.total) * 100);
  const head = TABLE_COLUMNS.map((c) => `<th class="${c === "RiskPercent" ? "num" : ""}">${esc(c === "RiskPercent" ? "Risk %" : c)}</th>`).join("");
  const body = data.rows.map((row) => `<tr>${TABLE_COLUMNS.map((c) => {
    if (c === "Status") return `<td><span class="tag ${row.Status === "At risk" ? "risk" : "safe"}">${esc(row.Status)}</span></td>`;
    return `<td class="${c === "RiskPercent" ? "num" : ""}">${esc(row[c])}</td>`;
  }).join("")}</tr>`).join("");

  $("#bulk-result").innerHTML = `
    <div class="summary">
      <div class="stat"><span>Total patients</span><strong>${data.total}</strong></div>
      <div class="stat"><span>At risk</span><strong>${data.at_risk} (${pct(data.at_risk)}%)</strong></div>
      <div class="stat"><span>Low risk</span><strong>${data.low_risk} (${pct(data.low_risk)}%)</strong></div>
    </div>
    <div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>
    <button type="button" class="ghost" id="download-bulk">Download results as CSV</button>`;
  $("#download-bulk").addEventListener("click", downloadBulk);
}

function downloadBulk() {
  const lines = [CSV_COLUMNS.join(",")];
  bulkRows.forEach((row) => lines.push(CSV_COLUMNS.map((c) => row[c]).join(",")));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  link.download = "heart_disease_predictions.csv";
  link.click();
  URL.revokeObjectURL(link.href);
}

/* ---------- history ---------- */

let historyRows = [];

function recordBand(r) {
  if (r.prediction === 0) return "Low risk";
  return r.probability < 0.5 ? "Elevated risk" : "High risk";
}

async function loadHistory() {
  try {
    historyRows = await api("/api/history");
    renderHistory();
  } catch (err) {
    $("#history-body").innerHTML = `<div class="error">${esc(err.message)}</div>`;
  }
}

function renderHistory() {
  const box = $("#history-body");
  const q = $("#history-search").value.trim().toLowerCase();
  const rows = historyRows.filter((r) => !q ||
    [r.patient_name || "", r.sex === "M" ? "male" : "female", recordBand(r)].join(" ").toLowerCase().includes(q));

  if (!historyRows.length) {
    box.innerHTML = '<div class="empty-state">No patients yet. Run an assessment and it will be saved here.</div>';
    return;
  }
  if (!rows.length) {
    box.innerHTML = '<div class="empty-state">No records match your search.</div>';
    return;
  }
  const body = rows.map((r) => `<tr>
    <td>${esc(r.created_at)}</td><td>${esc(r.patient_name || "-")}</td><td class="num">${r.age}</td><td>${esc(r.sex)}</td>
    <td>${esc(r.chest_pain)}</td><td class="num">${r.resting_bp}</td><td class="num">${r.cholesterol}</td>
    <td class="num">${r.max_hr}</td><td class="num">${(r.probability * 100).toFixed(1)}%</td>
    <td><span class="tag ${bandClass(recordBand(r))}">${recordBand(r)}</span></td>
    <td><button class="icon-btn" data-action="load" data-id="${r.id}">Reload</button>
        <button class="icon-btn del" data-action="delete" data-id="${r.id}">Delete</button></td>
  </tr>`).join("");
  box.innerHTML = `<div class="table-wrap"><table><thead><tr>
    <th>Time</th><th>Patient</th><th class="num">Age</th><th>Sex</th><th>Chest pain</th><th class="num">BP</th>
    <th class="num">Chol.</th><th class="num">Max HR</th><th class="num">Risk</th><th>Result</th><th></th>
    </tr></thead><tbody>${body}</tbody></table></div>`;
}

$("#history-search").addEventListener("input", renderHistory);

$("#history-body").addEventListener("click", async (event) => {
  const button = event.target.closest("[data-action]");
  if (!button) return;
  const id = Number(button.dataset.id);
  if (button.dataset.action === "delete") {
    await api("/api/history/" + id, { method: "DELETE" });
    loadHistory();
  } else {
    const r = historyRows.find((row) => row.id === id);
    fillForm({ PatientName: r.patient_name || "", Age: r.age, Sex: r.sex, ChestPainType: r.chest_pain,
      RestingBP: r.resting_bp, Cholesterol: r.cholesterol, FastingBS: r.fasting_bs, RestingECG: r.resting_ecg,
      MaxHR: r.max_hr, ExerciseAngina: r.exercise_angina, Oldpeak: r.oldpeak, ST_Slope: r.st_slope });
    showEmptyResult();
    showTab("predict");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
});

$("#clear-history").addEventListener("click", async () => {
  if (!confirm("Delete all saved patients?")) return;
  await api("/api/history", { method: "DELETE" });
  loadHistory();
});

/* ---------- dashboard ---------- */

function hbar(label, count, total, color) {
  const width = total ? (count / total) * 100 : 0;
  return `<div class="hbar"><span>${label}</span><div class="bar"><b style="width:${width}%;background:${color}"></b></div><span>${count}</span></div>`;
}

async function loadDashboard() {
  const box = $("#dashboard-body");
  try {
    const s = await api("/api/stats");
    if (!s.total) {
      box.innerHTML = '<div class="empty-state">No data yet. Run a few assessments and the charts will appear here.</div>';
      return;
    }
    const C = 2 * Math.PI * 48;
    const riskArc = (s.at_risk / s.total) * C;
    const donut = `<svg class="donut" viewBox="0 0 130 130" role="img" aria-label="${s.at_risk} of ${s.total} patients at risk">
      <circle cx="65" cy="65" r="48" fill="none" stroke="#8fd1b5" stroke-width="18"/>
      <circle cx="65" cy="65" r="48" fill="none" stroke="#d92d43" stroke-width="18"
        stroke-dasharray="${riskArc} ${C}" transform="rotate(-90 65 65)"/>
      <text x="65" y="71" text-anchor="middle">${s.total}</text></svg>`;

    const pts = s.recent.map((v, i) => {
      const x = s.recent.length === 1 ? 150 : 20 + (i * 260) / (s.recent.length - 1);
      return [x, 110 - v];
    });
    const ty = 110 - s.threshold_percent;
    const spark = `<svg class="spark" viewBox="0 0 300 130" role="img" aria-label="Recent risk estimates">
      <line x1="20" x2="280" y1="${ty}" y2="${ty}" stroke="#55707a" stroke-dasharray="4 4"/>
      <text x="282" y="${ty + 3}">${s.threshold_percent}%</text>
      <polyline fill="none" stroke="#0b6477" stroke-width="2.5" points="${pts.map((p) => p.join(",")).join(" ")}"/>
      ${pts.map((p) => `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="#d92d43"/>`).join("")}
      <text x="20" y="126">oldest</text><text x="250" y="126">latest</text></svg>`;

    box.innerHTML = `
      <div class="summary">
        <div class="stat"><span>Patients assessed</span><strong>${s.total}</strong></div>
        <div class="stat"><span>At risk</span><strong>${s.at_risk}</strong></div>
        <div class="stat"><span>Low risk</span><strong>${s.low_risk}</strong></div>
        <div class="stat"><span>Average risk</span><strong>${s.average_risk}%</strong></div>
      </div>
      <div class="dash-grid">
        <div class="card"><h3>At risk vs low risk</h3><div class="donut-wrap">${donut}
          <ul class="legend"><li><span class="dot" style="background:#d92d43"></span>At risk: ${s.at_risk}</li>
          <li><span class="dot" style="background:#8fd1b5"></span>Low risk: ${s.low_risk}</li></ul></div></div>
        <div class="card"><h3>Risk levels</h3>
          ${hbar("Low", s.buckets.low, s.total, "#1b7a58")}
          ${hbar("Elevated", s.buckets.elevated, s.total, "#d99a1a")}
          ${hbar("High", s.buckets.high, s.total, "#d92d43")}
          <h3 style="margin-top:1rem">By sex</h3>
          ${hbar("Male", s.by_sex.M, s.total, "#0b6477")}
          ${hbar("Female", s.by_sex.F, s.total, "#11808f")}</div>
        <div class="card"><h3>Last ${s.recent.length} risk estimates</h3>${spark}</div>
      </div>`;
  } catch (err) {
    box.innerHTML = `<div class="error">${esc(err.message)}</div>`;
  }
}

/* ---------- model info ---------- */

async function loadModelInfo() {
  const box = $("#model-body");
  try {
    const info = await api("/api/model-info");
    const t = info.test || {};
    const pct = (v) => (v * 100).toFixed(1) + "%";
    let html = "";

    if (info.model) {
      const settings = Object.entries(info.params || {}).map(([k, v]) => `${esc(k)}=${esc(String(v))}`).join(", ");
      const calib = info.calibration ? ` Probabilities are ${esc(info.calibration)}-calibrated, so a shown risk matches the observed disease rate.` : "";
      html += `<h3>Selected model: ${esc(info.model)}</h3>
        <p>Settings: ${settings || "defaults"}.${calib} Alert threshold ${info.threshold_percent}%, chosen by cross-validation to catch at least
        ${Math.round((info.target_recall || 0.97) * 100)}% of patients who have heart disease. Picked by nested cross-validation on the
        training patients only.</p>`;
    }

    if (t.Recall !== undefined) {
      const ci = info.test_ci || {};
      const range = (key, asPct) => {
        const r = ci[key];
        if (!r) return "";
        const f = (v) => (asPct ? (v * 100).toFixed(1) : v.toFixed(3));
        return `<small class="ci">95% range ${f(r.low)}–${f(r.high)}${asPct ? "%" : ""}</small>`;
      };
      const metrics = [
        ["Recall", pct(t.Recall), range("Recall", true)],
        ["Specificity", pct(t.Specificity), range("Specificity", true)],
        ["Accuracy", pct(t.Accuracy), range("Accuracy", true)],
        ["Precision", pct(t.Precision), range("Precision", true)],
        ["ROC-AUC", t.ROC_AUC.toFixed(3), range("ROC_AUC", false)],
        ["Missed patients", `${t.FN} / ${t.n_positive}`, ""], ["False alarms", `${t.FP} / ${t.n_negative}`, ""],
      ];
      html += `<h3>Test results (184 held-out patients)</h3><div class="metrics">` +
        metrics.map(([label, value, r]) => `<div class="stat"><span>${label}</span><strong>${value}</strong>${r}</div>`).join("") + "</div>" +
        `<p class="ci-note">With only 184 test patients each result is uncertain; the 95% range shows where the true value most likely lies.</p>`;
    }

    if (info.models.length) {
      const rows = info.models.map((m) => `<tr><td>${esc(m.Model)}</td>
        <td class="num">${m.F2_mean.toFixed(3)}</td><td class="num">${pct(m.Recall_mean)}</td>
        <td class="num">${pct(m.Specificity_mean)}</td><td class="num">${m.ROC_AUC_mean.toFixed(3)}</td>
        <td class="num">${m.FN_total}</td><td class="num">${m.FP_total}</td></tr>`).join("");
      html += `<h3>All candidate models (nested cross-validation)</h3><div class="table-wrap"><table><thead><tr>
        <th>Model</th><th class="num">F2</th><th class="num">Recall</th><th class="num">Specificity</th>
        <th class="num">ROC-AUC</th><th class="num">Missed</th><th class="num">False alarms</th></tr></thead>
        <tbody>${rows}</tbody></table></div>`;
    }

    if (info.importance.length) {
      const sorted = [...info.importance].sort((a, b) => b.ROC_AUC_Importance - a.ROC_AUC_Importance);
      const top = sorted[0].ROC_AUC_Importance;
      html += "<h3>Which inputs matter most</h3>" + sorted.map((f) => `<div class="imp">
        <span>${esc(f.Feature)}</span>
        <div class="bar"><b style="width:${Math.max(2, (Math.max(f.ROC_AUC_Importance, 0) / top) * 100)}%"></b></div>
        <span class="val">${f.ROC_AUC_Importance.toFixed(3)}</span></div>`).join("");
    }
    if (info.shap && info.shap.length) {
      const top = info.shap[0].Mean_Abs_SHAP;
      html += `<h3>SHAP: average impact on a patient's risk</h3>
        <p class="ci-note">Risk points each input moves a typical test patient, compared with a healthy reference person.</p>` +
        info.shap.map((f) => `<div class="imp">
        <span>${esc(f.Feature)}</span>
        <div class="bar"><b style="width:${Math.max(2, (f.Mean_Abs_SHAP / top) * 100)}%"></b></div>
        <span class="val">${(f.Mean_Abs_SHAP * 100).toFixed(1)} pts</span></div>`).join("");
    }
    if (info.fairness && info.fairness.length) {
      const range = (v, lo, hi) => `${pct(v)} <small>(${Math.round(lo * 100)}–${Math.round(hi * 100)}%)</small>`;
      const rows = info.fairness.map((g) => `<tr><td>${esc(g.Group)}</td><td class="num">${g.Sick} / ${g.Healthy}</td>
        <td class="num">${range(g.Recall, g.Recall_Low, g.Recall_High)}</td>
        <td class="num">${range(g.Specificity, g.Specificity_Low, g.Specificity_High)}</td>
        <td class="num">${pct(g.Mean_Predicted_Risk)}</td><td class="num">${pct(g.Observed_Disease_Rate)}</td></tr>`).join("");
      html += `<h3>Fairness check: women vs men and across ages</h3>
        <p class="ci-note">Each patient scored by a model that never saw them (repeated cross-validation, all 918 patients). Ranges are 95% intervals.</p>
        <div class="table-wrap"><table><thead><tr><th>Group</th><th class="num">Sick / healthy</th><th class="num">Sick caught</th>
        <th class="num">Healthy cleared</th><th class="num">Predicted risk</th><th class="num">Observed rate</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
        <p class="ci-note">Sick patients are caught at a similar rate in every group. Women's risk is over-estimated on average (errs on the side of caution).
        Older patients receive most false alarms, while their risk percentages stay accurate.</p>`;
    }
    box.innerHTML = html || '<div class="empty-state">No model reports found in the models folder.</div>';
  } catch (err) {
    box.innerHTML = `<div class="error">${esc(err.message)}</div>`;
  }
}

/* ---------- start ---------- */
showEmptyResult();
setBeat(form.elements.MaxHR.value);
