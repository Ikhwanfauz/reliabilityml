"use strict";

/* M08 Static Showcase — client logic only. No API, no backend, no model binaries. */

let demoData = null;
let demoSummary = null;
let monitoringData = null;
let current = null;

async function loadDemoData() {
  const res = await fetch("data/demo_data.json");
  if (!res.ok) throw new Error("Demo data unavailable");
  demoData = await res.json();
  return demoData;
}

async function loadDemoSummary() {
  const res = await fetch("data/demo_summary.json");
  if (!res.ok) throw new Error("Demo summary unavailable");
  demoSummary = await res.json();
  return demoSummary;
}

async function loadMonitoringData() {
  const res = await fetch("data/monitoring_replay.json");
  if (!res.ok) throw new Error("Monitoring data unavailable");
  monitoringData = await res.json();
  return monitoringData;
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text === null || text === undefined ? "" : text;
  return div.innerHTML;
}

function renderExamples() {
  const list = document.getElementById("example-list");
  if (!list || !demoData) return;
  list.innerHTML = "";
  for (const ex of demoData.examples) {
    const card = document.createElement("div");
    card.className = "metric-card";
    card.innerHTML = `
      <div>
        <div class="k">Engine ${ex.engine_id} — cycle ${ex.through_cycle}</div>
        <div class="v recorded">Recorded RUL: ${ex.predicted_rul_cycles.toFixed(2)} cycles</div>
      </div>
      <button type="button" class="secondary" onclick="selectExample(${ex.engine_id}, ${ex.through_cycle})">View</button>
    `;
    card.querySelector("button").dataset.engine = ex.engine_id;
    card.querySelector("button").dataset.cycle = ex.through_cycle;
    list.appendChild(card);
  }
}

function selectExample(engineId, throughCycle) {
  current = demoData.examples.find(e => e.engine_id === engineId && e.through_cycle === throughCycle);
  if (!current) return;
  document.getElementById("sel-engine").textContent = current.engine_id;
  document.getElementById("sel-cycle").textContent = current.through_cycle;
  document.getElementById("sel-prediction").textContent = current.predicted_rul_cycles.toFixed(2);
  document.getElementById("show-engine").textContent = current.engine_id;
  document.getElementById("show-cycle").textContent = current.through_cycle;
  document.getElementById("show-observed").textContent = current.observed_cycles ?? "n/a";
  document.getElementById("show-prediction").textContent = current.predicted_rul_cycles.toFixed(2);
  renderSensorTable(current);
  renderChart(current);
  document.getElementById("demo-detail").hidden = false;
}

function renderSensorTable(ex) {
  const tbody = document.getElementById("sensor-table-body");
  tbody.innerHTML = "";
  const keys = Object.keys(ex.sensors).sort();
  for (const s of keys) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${escapeHtml(s)}</td><td>${escapeHtml(ex.sensors[s].toFixed(3))}</td>`;
    tbody.appendChild(tr);
  }
}

function renderChart(ex) {
  const svg = document.getElementById("sensor-chart");
  if (!svg) return;
  const width = svg.clientWidth || 640;
  const height = 260;
  const margin = {top: 24, right: 120, bottom: 32, left: 70};

  const keys = Object.keys(ex.sensors).sort();
  const values = keys.map(k => ex.sensors[k]);
  const vmax = Math.max(...values);
  const barH = 18;
  const gap = 8;
  const innerH = keys.length * (barH + gap) - gap;

  // Normalize bar lengths to 0-1 range for visual layout (scales differ per sensor,
  // so bar length does NOT imply cross-sensor comparability)
  let bars = "";
  let labels = "";
  keys.forEach((k, i) => {
    const y = margin.top + i * (barH + gap);
    const len = (values[i] / vmax) * (width - margin.left - margin.right - 80);
    const valStr = values[i] % 1 === 0 ? values[i].toString() : values[i].toFixed(1);
    bars += `<rect x="${margin.left}" y="${y}" width="${len}" height="${barH}" fill="var(--teal)" />`;
    bars += `<text x="${margin.left + len + 5}" y="${y + barH / 2 + 5}" font-size="11" fill="#56676a">${valStr}</text>`;
    labels += `<text x="${margin.left - 8}" y="${y + barH / 2 + 5}" text-anchor="end" font-size="11" fill="#56676a">${escapeHtml(k)}</text>`;
  });

  svg.innerHTML = `
    <defs><style>.lbl{font:11px system-ui;fill:#56676a}</style></defs>
    ${labels}
    ${bars}
    <text x="${width / 2}" y="${margin.top / 2}" text-anchor="middle" class="lbl">Recorded sensor readings at cycle ${ex.through_cycle} (engine ${ex.engine_id})</text>
    <text x="${width - 10}" y="${height - 6}" text-anchor="end" class="lbl" style="font-size:10px">Bar length normalized per sensor — scales differ; not comparable across sensors</text>
  `;
  svg.setAttribute("width", width);
  svg.setAttribute("height", height);
}

function renderModelIdentity() {
  const el = document.getElementById("model-identity");
  if (!el || !demoData) return;
  const id = demoData.model_identity;
  el.innerHTML = `
    <p><strong>Model:</strong> ${escapeHtml(id.model_name)} v${escapeHtml(id.model_version)}</p>
    <p><strong>Model ID:</strong> <span class="truncate">${escapeHtml(id.model_id)}</span></p>
    <p><strong>Run ID:</strong> <span class="truncate">${escapeHtml(id.run_id)}</span></p>
    <p><strong>Artifact SHA-256:</strong> <span class="truncate">${escapeHtml(demoData.model_artifact_sha256)}</span></p>
    <p><strong>Estimator:</strong> sklearn.ensemble.RandomForestRegressor (48 features)</p>
    <p><strong>Serialization:</strong> skops</p>
  `;
}

function renderEvalSummary() {
  const el = document.getElementById("eval-summary");
  if (!el || !demoSummary) return;
  const c = demoSummary.champion_evaluation;
  const cv = demoSummary.cv_reference;
  if (!c || !cv) {
    el.innerHTML = '<p class="warn-box">Verified metrics unavailable: summary data is incomplete.</p>';
    return;
  }
  el.innerHTML = `
    <div class="kv">
      <div><span class="k">Champion MAE</span><div class="v recorded">${c.mae.toFixed(2)}</div></div>
      <div><span class="k">Champion RMSE</span><div class="v recorded">${c.rmse.toFixed(2)}</div></div>
      <div><span class="k">Mean signed error</span><div class="v recorded">${c.mean_signed_error.toFixed(2)}</div></div>
      <div><span class="k">Endpoints</span><div class="v">${c.endpoint_count}</div></div>
    </div>
    <p class="help">Source: ${escapeHtml(c.source)}</p>
    <p class="help" style="font-size:12px">${escapeHtml(c.metric_definitions.mean_signed_error)}</p>
    <div class="panel" style="margin-top:14px">
      <p style="margin:0 0 8px;font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;font-weight:750">Cross-validation reference (80 pooled fold endpoints)</p>
      <div class="kv" style="margin-top:4px">
        <div><span class="k">CV MAE</span><div class="v">${cv.pooled_mae.toFixed(2)}</div></div>
        <div><span class="k">CV RMSE</span><div class="v">${cv.pooled_rmse.toFixed(2)}</div></div>
        <div><span class="k">CV mean signed error</span><div class="v">${cv.pooled_mean_signed_error.toFixed(2)}</div></div>
        <div><span class="k">Endpoints</span><div class="v">${cv.endpoint_count}</div></div>
      </div>
      <p class="help" style="font-size:12px;margin-top:4px">Source: ${escapeHtml(cv.source)}</p>
    </div>
  `;
}

function renderMonitoringSummary() {
  const el = document.getElementById("monitoring-summary");
  if (!el || !monitoringData) return;
  const m = monitoringData;
  const n = m.normal;
  const s = m.controlled_shift;
  el.innerHTML = `
    <div class="kv">
      <div><span class="k">Scenario</span><div class="v">Normal vs Controlled Shift</div></div>
      <div><span class="k">Reference engines</span><div class="v">${m.reference.count} (engines 31-60)</div></div>
      <div><span class="k">Current engines</span><div class="v">${n.count} (engines 1-30)</div></div>
      <div><span class="k">Columns evaluated</span><div class="v">${n.total_columns}</div></div>
      <div><span class="k">Normal alerts</span><div class="v recorded">${n.alert_count} / ${n.total_columns}</div></div>
      <div><span class="k">Shifted alerts</span><div class="v recorded">${s.alert_count} / ${s.total_columns}</div></div>
      <div><span class="k">Shifted column</span><div class="v">${escapeHtml(s.alert_column)}</div></div>
      <div><span class="k">Sensor_2 shift (ref std)</span><div class="v">${s.sensor_2_shift_in_reference_std.toFixed(2)}x</div></div>
    </div>
    <p class="help">${escapeHtml(m.disclaimer)}</p>
    <p class="help">Sensor_2 offset applied: ${s.sensor_2_offset.toFixed(4)} raw units (${s.sensor_2_offset_in_reference_std.toFixed(1)} reference standard deviations). Threshold: shift >= 1.0 reference std triggers alert.</p>
  </div>
  `;
}

function renderMonitoringTable() {
  const tbody = document.getElementById("monitoring-table-body");
  if (!tbody || !monitoringData) return;
  tbody.innerHTML = "";
  const items = monitoringData.controlled_shift.items;
  for (const item of items) {
    const tr = document.createElement("tr");
    const alertClass = item.alert ? "recorded" : "";
    tr.innerHTML = `
      <td>${escapeHtml(item.column)}</td>
      <td>${item.reference_mean.toFixed(2)}</td>
      <td>${item.current_mean.toFixed(2)}</td>
      <td>${item.shift_in_reference_std.toFixed(2)}</td>
      <td class="${alertClass}">${item.alert ? "ALERT" : "—"}</td>
    `;
    tbody.appendChild(tr);
  }
}

function toggleMonitoring() {
  const section = document.getElementById("monitoring-detail");
  const btn = document.getElementById("toggle-monitoring");
  if (section.hidden) {
    section.hidden = false;
    btn.textContent = "Hide monitoring detail";
  } else {
    section.hidden = true;
    btn.textContent = "Show monitoring detail";
  }
}

function initNavToggle() {
  const btn = document.querySelector(".nav-toggle");
  const nav = document.querySelector(".nav");
  if (!btn || !nav) return;
  let open = false;
  btn.addEventListener("click", () => {
    open = !open;
    btn.setAttribute("aria-expanded", String(open));
    nav.classList.toggle("open", open);
  });
  // Close on link click
  nav.querySelectorAll("a").forEach(a => {
    a.addEventListener("click", () => { open = false; btn.setAttribute("aria-expanded", "false"); nav.classList.remove("open"); });
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  initNavToggle();

  // Load data files independently; each render is isolated so one
  // card's failure does not wipe another card's successful render.
  try { await loadDemoData(); } catch (err) { console.error(err); }
  try { await loadDemoSummary(); } catch (err) { console.error(err); }

  try { renderExamples(); } catch (err) { console.error(err); }
  try { renderModelIdentity(); } catch (err) { console.error(err); }
  try { renderEvalSummary(); } catch (err) { console.error(err); }

  try {
    await loadMonitoringData();
    renderMonitoringSummary();
    renderMonitoringTable();
    const btn = document.getElementById("toggle-monitoring");
    if (btn) btn.onclick = toggleMonitoring;
  } catch (err) {
    console.error(err);
    const box = document.getElementById("monitoring-error");
    if (box) { box.hidden = false; box.textContent = "Monitoring data unavailable."; }
  }

  window.addEventListener("resize", () => { if (current) renderChart(current); });
});
