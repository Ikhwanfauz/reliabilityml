(function (root) {
  "use strict";

  function createDashboard(document, fetchImpl) {
    const ids = ["unlock-form", "key-input", "unlock-button", "lock-button", "status",
      "engine-select", "cycle-input", "sensor-select", "predict-button", "history-button",
      "events-body", "events-next", "prediction-value", "prediction-caption", "source-label",
      "model-label", "plot", "plot-caption", "workspace", "chart-empty",
      "evidence-button", "monitoring-button",
      "evidence-status", "evidence-body",
      "monitoring-status", "monitoring-body", "monitoring-summary"];
    const ui = Object.fromEntries(ids.map((id) => [id, document.getElementById(id)]));
    const svgNS = "http://www.w3.org/2000/svg";
    const stale = Symbol("stale request");
    const controllers = new Set();
    let key = "";
    let epoch = 0;
    let engines = [];
    let history = [];
    let nextBefore = null;
    let loadingHistory = false;
    let loadingEvents = false;
    let loadingEvidence = false;
    let loadingMonitoring = false;
    let predicting = false;

    function clear(element) {
      while (element.firstChild) element.removeChild(element.firstChild);
    }

    function status(message) {
      ui.status.textContent = message;
    }

    function buttons() {
      const locked = !key;
      ui.workspace.hidden = locked;
      ui["unlock-button"].disabled = !locked;
      ui["lock-button"].disabled = locked;
      ui["engine-select"].disabled = locked || !engines.length;
      ui["cycle-input"].disabled = locked || !ui["engine-select"].value;
      ui["sensor-select"].disabled = locked || !ui["sensor-select"].options.length;
      ui["predict-button"].disabled = locked || loadingHistory || predicting || !history.length;
      ui["history-button"].disabled = locked || loadingEvents;
      ui["events-next"].disabled = locked || loadingEvents || nextBefore === null;
      if (ui["evidence-button"]) ui["evidence-button"].disabled = locked;
      if (ui["monitoring-button"]) ui["monitoring-button"].disabled = locked;
    }

    function invalidate() {
      epoch += 1;
      controllers.forEach((controller) => controller.abort());
      controllers.clear();
      if (loadingEvents) {
        nextBefore = null;
        eventMessage("Events request canceled. Refresh events to reload.");
      }
      loadingHistory = false;
      loadingEvents = false;
      predicting = false;
    }

    function clearPrediction() {
      ui["prediction-value"].textContent = "Not predicted";
      ui["prediction-caption"].textContent = "Select an engine and prefix, then click Predict. RUL is measured in cycles.";
    }

    function emptyChart(message) {
      clear(ui.plot);
      ui.plot.removeAttribute("aria-label");
      ui["chart-empty"].hidden = false;
      ui["chart-empty"].textContent = message;
      ui["plot-caption"].textContent = "X: cycles. Y: sensor dataset values; physical units are not established.";
    }

    function eventMessage(message) {
      clear(ui["events-body"]);
      const row = document.createElement("tr");
      const cell = document.createElement("td");
      cell.colSpan = 6;
      cell.textContent = message;
      row.appendChild(cell);
      ui["events-body"].appendChild(row);
    }

    function lock(message) {
      key = "";
      invalidate();
      engines = [];
      history = [];
      nextBefore = null;
      ui["key-input"].value = "";
      clear(ui["engine-select"]);
      clear(ui["sensor-select"]);
      ui["cycle-input"].value = "";
      ui["cycle-input"].removeAttribute("max");
      ui["source-label"].textContent = "Source: locked";
      ui["model-label"].textContent = "Model: locked";
      clearPrediction();
      emptyChart("Unlock to view sensor history.");
      eventMessage("Unlock to view prediction events.");
      if (ui["evidence-status"]) ui["evidence-status"].textContent = "Locked. Evaluation records are private.";
      if (ui["monitoring-status"]) ui["monitoring-status"].textContent = "Locked. Monitoring records are private.";
      if (ui["evidence-body"]) clear(ui["evidence-body"]);
      if (ui["monitoring-body"]) clear(ui["monitoring-body"]);
      if (ui["monitoring-summary"]) ui["monitoring-summary"].textContent = "";
      status(message || "Locked. Enter an API key to unlock.");
      buttons();
    }

    async function request(url, options, generation) {
      if (!key || generation !== epoch) throw stale;
      const controller = new AbortController();
      controllers.add(controller);
      try {
        const response = await fetchImpl(url, {
          ...options,
          credentials: "omit",
          cache: "no-store",
          headers: { "X-API-Key": key, ...(options.body ? { "Content-Type": "application/json" } : {}) },
          signal: controller.signal
        });
        if (generation !== epoch || !key) throw stale;
        if (response.status === 401) {
          lock("Unauthorized (401). The key and private data have been cleared.");
          throw stale;
        }
        if (!response.ok) {
          const error = new Error("Request failed (" + response.status + ").");
          error.status = response.status;
          const failure = await response.json().catch(() => null);
          if (generation !== epoch || !key) throw stale;
          const details = ["Prediction persistence unavailable", "Model unavailable", "Service configuration unavailable"];
          if (failure && details.includes(failure.detail)) error.detail = failure.detail;
          throw error;
        }
        const data = await response.json();
        // Abort alone cannot guard a response whose JSON promise has already started.
        if (generation !== epoch || !key) throw stale;
        return data;
      } finally {
        controllers.delete(controller);
      }
    }

    function active(error, generation) {
      return error !== stale && generation === epoch && !!key;
    }

    function option(select, value, label) {
      const element = document.createElement("option");
      element.value = String(value);
      element.textContent = label;
      select.appendChild(element);
    }

    function references(data) {
      const source = data.source || {};
      const model = data.model || {};
      ui["source-label"].textContent = "Source: " + [source.dataset, source.partition, source.kind, source.sha256].filter(Boolean).join(" / ");
      ui["model-label"].textContent = "Model: " + [model.name, model.version, model.model_id, model.sha256].filter(Boolean).join(" / ");
    }

    function svg(tag, attributes, text) {
      const element = document.createElementNS(svgNS, tag);
      Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, String(value)));
      if (text !== undefined) element.textContent = String(text);
      ui.plot.appendChild(element);
    }

    function plot() {
      const sensor = ui["sensor-select"].value;
      const points = history.filter((row) => Number.isFinite(row.cycle) && row.sensors && Number.isFinite(row.sensors[sensor]))
        .map((row) => [row.cycle, row.sensors[sensor]]);
      if (!points.length) {
        emptyChart("No finite sensor values are available for this selection.");
        return;
      }
      clear(ui.plot);
      ui["chart-empty"].hidden = true;
      ui.plot.setAttribute("viewBox", "0 0 800 300");
      ui.plot.setAttribute("role", "img");
      ui.plot.setAttribute("aria-label", sensor + " dataset values by cycle");
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      points.forEach(([x, y]) => {
        minX = Math.min(minX, x); maxX = Math.max(maxX, x);
        minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      });
      const count = Math.min(points.length, 300);
      const sampled = Array.from({ length: count }, (_, i) => points[count === 1 ? 0 : Math.round(i * (points.length - 1) / (count - 1))]);
      const coordinates = sampled.map(([x, y]) => {
        const px = maxX === minX ? 422 : 64 + 716 * ((x - minX) / (maxX - minX));
        const py = maxY === minY ? 140 : 250 - 220 * ((y - minY) / (maxY - minY));
        return px.toFixed(2) + "," + py.toFixed(2);
      }).join(" ");
      svg("line", { x1: 64, y1: 250, x2: 780, y2: 250, stroke: "currentColor" });
      svg("line", { x1: 64, y1: 30, x2: 64, y2: 250, stroke: "currentColor" });
      svg("polyline", { points: coordinates, fill: "none", stroke: "currentColor", "stroke-width": 2 });
      if (count === 1) svg("circle", { cx: 422, cy: 140, r: 3, fill: "currentColor" });
      svg("text", { x: 64, y: 272, fill: "currentColor" }, minX);
      svg("text", { x: 780, y: 272, fill: "currentColor", "text-anchor": "end" }, maxX);
      svg("text", { x: 56, y: 36, fill: "currentColor", "text-anchor": "end" }, Number(maxY.toPrecision(5)));
      svg("text", { x: 56, y: 250, fill: "currentColor", "text-anchor": "end" }, Number(minY.toPrecision(5)));
      svg("text", { x: 420, y: 295, fill: "currentColor", "text-anchor": "middle" }, "Cycles");
      ui["plot-caption"].textContent = sensor + " dataset values by cycle (physical units not established). " +
        points.length + " observations; " + count + " plotted points.";
    }

    async function loadHistory() {
      if (!key) return;
      invalidate();
      const generation = epoch;
      history = [];
      clearPrediction();
      const engine = ui["engine-select"].value;
      const prefix = ui["cycle-input"].value.trim();
      const selected = engines.find((item) => String(item.engine_id) === engine);
      if (!engine || !selected || !/^\d+$/.test(prefix) || !Number.isSafeInteger(Number(prefix)) || Number(prefix) < 1 || Number(prefix) > selected.observed_cycles) {
        emptyChart("Choose a cycle within the engine's observed history.");
        status("Enter a valid observed cycle before loading history.");
        buttons();
        return;
      }
      loadingHistory = true;
      emptyChart("Loading sensor history...");
      status("Loading engine history...");
      buttons();
      try {
        const data = await request("/dashboard/engines/" + encodeURIComponent(engine) + "?through_cycle=" + encodeURIComponent(prefix), { method: "GET" }, generation);
        if (generation !== epoch || !key) throw stale;
        if (!Array.isArray(data.history)) throw new Error("Invalid engine history response.");
        history = data.history;
        references(data);
        plot();
        status(history.length ? "History ready. Predict runs only when clicked." : "No history is available for this engine and prefix.");
      } catch (error) {
        if (active(error, generation)) {
          history = [];
          emptyChart("Sensor history could not be loaded.");
          status(error.status === 503 ? "Observed history unavailable (503). Ask the operator to verify source and history configuration." :
            error.status ? "History request failed (" + error.status + "). Choose a permitted observed prefix." : "Unable to load engine history. Check the connection and try selecting again.");
        }
      } finally {
        if (generation === epoch) {
          loadingHistory = false;
          buttons();
        }
      }
    }

    function selectEngine() {
      const selected = engines.find((item) => String(item.engine_id) === ui["engine-select"].value);
      ui["cycle-input"].value = selected ? String(selected.observed_cycles) : "";
      if (selected) ui["cycle-input"].setAttribute("max", String(selected.observed_cycles));
      return loadHistory();
    }

    function display(value) {
      if (value === null || value === undefined) return "-";
      return typeof value === "object" ? JSON.stringify(value) : String(value);
    }

    async function loadEvents(append) {
      if (!key || loadingEvents || (append && nextBefore === null)) return;
      const generation = epoch;
      const cursor = append ? nextBefore : null;
      loadingEvents = true;
      if (!append) {
        nextBefore = null;
        eventMessage("Loading prediction events...");
      }
      buttons();
      try {
        const data = await request("/dashboard/events?limit=25" + (cursor === null ? "" : "&before_id=" + encodeURIComponent(String(cursor))), { method: "GET" }, generation);
        if (generation !== epoch || !key) throw stale;
        if (!Array.isArray(data.items)) throw new Error("Invalid events response.");
        if (!append) clear(ui["events-body"]);
        data.items.forEach((event) => {
          const row = document.createElement("tr");
          [event.event_id, event.recorded_at_utc, event.engine_id, event.observed_cycle,
            event.predicted_rul_cycles, display(event.model_reference) + " / " + display(event.provenance)].forEach((value) => {
            const cell = document.createElement("td");
            cell.textContent = display(value);
            row.appendChild(cell);
          });
          ui["events-body"].appendChild(row);
        });
        nextBefore = data.next_before_id === undefined ? null : data.next_before_id;
        if (!ui["events-body"].firstChild) eventMessage("No prediction events have been recorded.");
      } catch (error) {
        if (active(error, generation)) {
          if (!append) eventMessage("Prediction events could not be loaded. Use Refresh to try again.");
          status(error.status === 503 ? "Prediction-event history unavailable (503). The store may be missing, locked or incompatible. No history is reconstructed." :
            error.status ? "Events request failed (" + error.status + ")." : "Unable to load events. Check the connection and refresh events.");
        }
      } finally {
        if (generation === epoch) {
          loadingEvents = false;
          buttons();
        }
      }
    }

    async function loadEvidence() {
      if (!key || loadingEvidence) return;
      const generation = epoch;
      loadingEvidence = true;
      ui["evidence-status"].textContent = "Loading evaluation evidence...";
      clear(ui["evidence-body"]);
      buttons();
      try {
        const data = await request("/dashboard/evidence", { method: "GET" }, generation);
        if (generation !== epoch || !key) throw stale;
        if (!Array.isArray(data.contexts)) throw new Error("Invalid evidence response.");
        const uncertainty = data.uncertainty || {};
        const sensitivity = data.sensitivity || {};
        const statusDiv = document.createElement("p");
        statusDiv.className = "help";
        statusDiv.textContent = "Uncertainty: " + display(uncertainty.status) + ". Intervals: " + display((uncertainty.intervals || []).length) + ". Sensitivity: " + display(sensitivity.status) + ".";
        ui["evidence-body"].appendChild(statusDiv);
        data.contexts.forEach((context) => {
          const section = document.createElement("div");
          const head = document.createElement("p");
          head.className = "help";
          head.textContent = context.id + " — " + context.protocol + " (" + context.scope + "): " + (context.status || "unknown") + ". " + (context.reason || "");
          section.appendChild(head);
          if (context.status === "available" && Array.isArray(context.items) && context.items.length) {
            const table = document.createElement("table");
            const caption = document.createElement("caption");
            caption.textContent = context.id + " items (" + context.items.length + " rows shown)";
            table.appendChild(caption);
            const thead = document.createElement("thead");
            const tr = document.createElement("tr");
            ["model", "fold", "count", "mae", "rmse", "mean_signed_error", "designation"].forEach((name) => {
              const th = document.createElement("th");
              th.scope = "col";
              th.textContent = name;
              tr.appendChild(th);
            });
            thead.appendChild(tr);
            table.appendChild(thead);
            const tbody = document.createElement("tbody");
            context.items.forEach((item) => {
              const row = document.createElement("tr");
              [item.model, item.fold === undefined ? "-" : item.fold, item.count, display(item.mae), display(item.rmse), display(item.mean_signed_error), item.designation || "-"].forEach((value) => {
                const cell = document.createElement("td");
                cell.textContent = display(value);
                row.appendChild(cell);
              });
              tbody.appendChild(row);
            });
            table.appendChild(tbody);
            section.appendChild(table);
          } else {
            const empty = document.createElement("p");
            empty.className = "empty";
            empty.textContent = "No evaluated rows are available for this context.";
            section.appendChild(empty);
          }
          ui["evidence-body"].appendChild(section);
        });
        if (Array.isArray(sensitivity.items) && sensitivity.items.length) {
          const table = document.createElement("table");
          const caption = document.createElement("caption");
          caption.textContent = "Reported cohort-level grouped sensor sensitivity (operating cycles)";
          table.appendChild(caption);
          const thead = document.createElement("thead");
          const tr = document.createElement("tr");
          ["sensor group", "reported mean absolute prediction change"].forEach((name) => {
            const th = document.createElement("th"); th.scope = "col"; th.textContent = name; tr.appendChild(th);
          });
          thead.appendChild(tr); table.appendChild(thead);
          const tbody = document.createElement("tbody");
          sensitivity.items.forEach((item) => {
            const row = document.createElement("tr");
            [item.sensor, display(item.score)].forEach((value) => {
              const cell = document.createElement("td"); cell.textContent = display(value); row.appendChild(cell);
            });
            tbody.appendChild(row);
          });
          table.appendChild(tbody);
          ui["evidence-body"].appendChild(table);
        }
        ui["evidence-status"].textContent = "Evaluation evidence loaded. Contexts are descriptive and not pooled across protocols.";
      } catch (error) {
        if (active(error, generation)) {
          ui["evidence-status"].textContent = error.status === 503 ? "Evaluation evidence unavailable (503)." : "Evidence request failed (" + (error.status || "unknown") + ").";
          clear(ui["evidence-body"]);
        }
      } finally {
        if (generation === epoch) {
          loadingEvidence = false;
          buttons();
        }
      }
    }

    async function loadMonitoring() {
      if (!key || loadingMonitoring) return;
      const generation = epoch;
      loadingMonitoring = true;
      ui["monitoring-status"].textContent = "Loading monitoring readiness...";
      clear(ui["monitoring-body"]);
      ui["monitoring-summary"].textContent = "";
      buttons();
      try {
        const data = await request("/dashboard/monitoring", { method: "GET" }, generation);
        if (generation !== epoch || !key) throw stale;
        const current = data.current || {};
        const drift = data.drift || {};
        const summary = document.createElement("p");
        summary.className = "help";
        summary.textContent = "Readiness: " + (data.status || "unknown") + ". Reference: " + ((data.reference || {}).status || "unknown") + ". Eligible engines: " + display(current.eligible_distinct_engines) + " of " + display(current.minimum_distinct_engines) + ". Drift: " + display(drift.state) + ".";
        ui["monitoring-summary"].appendChild(summary);
        if (Array.isArray(drift.items) && drift.items.length) {
          const table = document.createElement("table");
          const caption = document.createElement("caption");
          caption.textContent = "Descriptive mean-shift items (reference SD units)";
          table.appendChild(caption);
          const thead = document.createElement("thead");
          const tr = document.createElement("tr");
          ["input", "reference_mean", "current_mean", "shift_in_reference_std", "descriptive status"].forEach((name) => {
            const th = document.createElement("th"); th.scope = "col"; th.textContent = name; tr.appendChild(th);
          });
          thead.appendChild(tr); table.appendChild(thead);
          const tbody = document.createElement("tbody");
          drift.items.forEach((item) => {
            const row = document.createElement("tr");
            [item.input, display(item.reference_mean), display(item.current_mean), display(item.shift_in_reference_std), (item.alert ? "descriptive alert" : "no alert")].forEach((value) => {
              const cell = document.createElement("td"); cell.textContent = display(value); row.appendChild(cell);
            });
            tbody.appendChild(row);
          });
          table.appendChild(tbody);
          ui["monitoring-body"].appendChild(table);
        } else {
          const empty = document.createElement("p");
          empty.className = "empty";
          empty.textContent = drift.message || "No descriptive drift items are available.";
          ui["monitoring-body"].appendChild(empty);
        }
        ui["monitoring-status"].textContent = "Monitoring readiness loaded. Drift is not fault diagnosis or model failure.";
      } catch (error) {
        if (active(error, generation)) {
          ui["monitoring-status"].textContent = error.status === 503 ? "Monitoring unavailable (503)." : "Monitoring request failed (" + (error.status || "unknown") + ").";
          clear(ui["monitoring-body"]);
          ui["monitoring-summary"].textContent = "";
        }
      } finally {
        if (generation === epoch) {
          loadingMonitoring = false;
          buttons();
        }
      }
    }

    async function unlock(event) {
      event.preventDefault();
      if (key) {
        ui["key-input"].value = "";
        return;
      }
      key = ui["key-input"].value.trim();
      ui["key-input"].value = "";
      if (!key) {
        status("Enter an API key to unlock.");
        return;
      }
      invalidate();
      const generation = epoch;
      status("Loading engines...");
      buttons();
      try {
        const data = await request("/dashboard/engines", { method: "GET" }, generation);
        if (generation !== epoch || !key) throw stale;
        if (!Array.isArray(data.items) || !Array.isArray(data.sensors)) throw new Error("Invalid engines response.");
        engines = data.items;
        references(data);
        clear(ui["engine-select"]);
        clear(ui["sensor-select"]);
        engines.forEach((item) => option(ui["engine-select"], item.engine_id, "Engine " + item.engine_id + " (" + item.observed_cycles + " cycles)"));
        data.sensors.forEach((sensor) => option(ui["sensor-select"], sensor, sensor));
        if (engines.length) {
          ui["engine-select"].value = String(engines[0].engine_id);
          if (data.sensors.length) ui["sensor-select"].value = String(data.sensors[0]);
          const pending = selectEngine();
          const selectionGeneration = epoch;
          await pending;
          if (selectionGeneration !== epoch || !key) return;
        } else {
          emptyChart("No engines are available.");
          status("No engines are available for this source.");
        }
        if (key) await loadEvents(false);
      } catch (error) {
        if (active(error, generation)) {
          status(error.status === 503 ? "Observed FD001 source unavailable or unverified (503). Ask the operator to check configuration, then lock and unlock." :
            error.status ? "Engines request failed (" + error.status + "). Lock and unlock to try again." : "Unable to load engines. Lock and unlock to try again.");
          emptyChart("Engine data could not be loaded.");
          eventMessage("Events have not been loaded.");
        }
      } finally {
        buttons();
      }
    }

    async function predict() {
      if (!key || predicting || loadingHistory || !history.length) return;
      const generation = epoch;
      const selected = engines.find((item) => String(item.engine_id) === ui["engine-select"].value);
      if (!selected) return;
      predicting = true;
      clearPrediction();
      ui["prediction-caption"].textContent = "Prediction in progress...";
      status("Submitting one prediction request...");
      buttons();
      try {
        const data = await request("/predict", {
          method: "POST", body: JSON.stringify({ engine_id: selected.engine_id, history: history })
        }, generation);
        if (generation !== epoch || !key) throw stale;
        if (!Number.isFinite(data.predicted_rul_cycles)) throw new Error("Invalid prediction response.");
        ui["prediction-value"].textContent = String(data.predicted_rul_cycles);
        ui["prediction-caption"].textContent = "Predicted remaining useful life in cycles, for engine " + selected.engine_id + " through cycle " + ui["cycle-input"].value + ".";
        status("Prediction received. Refresh events to view the audit history.");
      } catch (error) {
        if (active(error, generation)) {
          clearPrediction();
          let message = error.status
            ? "Prediction failed (" + error.status + "). Check events before manually retrying."
            : "Prediction outcome is unknown after a connection or response error. Check events before manually retrying.";
          if (error.detail === "Prediction persistence unavailable") message = "Prediction failed (503): durable recording unavailable. No successful result was returned. Check events before manually retrying.";
          if (error.detail === "Model unavailable") message = "Approved serving model unavailable (503). No prediction result was returned.";
          if (error.detail === "Service configuration unavailable") message = "Private service configuration unavailable (503). No prediction result was returned.";
          ui["prediction-caption"].textContent = message;
          status(message);
        }
      } finally {
        if (generation === epoch) {
          predicting = false;
          buttons();
        }
      }
    }

    ui["key-input"].type = "password";
    ui["key-input"].setAttribute("autocomplete", "off");
    ui["unlock-form"].addEventListener("submit", unlock);
    ui["lock-button"].addEventListener("click", () => lock());
    ui["engine-select"].addEventListener("change", selectEngine);
    ui["cycle-input"].addEventListener("input", () => {
      if (!key) return;
      invalidate();
      history = [];
      clearPrediction();
      emptyChart("Prefix changed. Finish selecting an observed cycle to load history.");
      status("Prefix changed; the previous prediction has been cleared.");
      buttons();
    });
    ui["cycle-input"].addEventListener("change", loadHistory);
    ui["sensor-select"].addEventListener("change", plot);
    ui["predict-button"].addEventListener("click", predict);
    if (ui["history-button"]) ui["history-button"].addEventListener("click", () => loadEvents(false));
    if (ui["events-next"]) ui["events-next"].addEventListener("click", () => loadEvents(true));
    if (ui["evidence-button"]) ui["evidence-button"].addEventListener("click", loadEvidence);
    if (ui["monitoring-button"]) ui["monitoring-button"].addEventListener("click", loadMonitoring);
    lock();
    return { lock: lock };
  }

  if (typeof module === "object" && module.exports) module.exports = { createDashboard: createDashboard };
  if (typeof document !== "undefined") createDashboard(document, root.fetch.bind(root));
})(typeof globalThis !== "undefined" ? globalThis : this);
