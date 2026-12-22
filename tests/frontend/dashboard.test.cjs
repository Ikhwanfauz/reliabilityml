"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { createDashboard } = require("../../src/reliabilityml/static/app.js");

class Element {
  constructor(tag = "div") {
    this.tagName = tag;
    this.children = [];
    this.attributes = {};
    this.listeners = {};
    this.value = "";
    this.hidden = false;
    this.disabled = false;
    this.text = "";
  }
  get textContent() { return this.text + this.children.map((child) => child.textContent).join(""); }
  set textContent(value) { this.text = String(value); this.children = []; }
  get firstChild() { return this.children[0] || null; }
  get options() { return this.children; }
  set innerHTML(value) { this.text = String(value); this.children = []; }
  appendChild(child) { this.children.push(child); return child; }
  removeChild(child) { this.children.splice(this.children.indexOf(child), 1); return child; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; }
  addEventListener(name, listener) { (this.listeners[name] ||= []).push(listener); }
  async fire(name) {
    if (this.disabled && name === "click") return;
    await Promise.all((this.listeners[name] || []).map((listener) => listener({ preventDefault() {} })));
  }
}

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function response(data, status = 200) {
  return { ok: status >= 200 && status < 300, status, json: async () => data };
}

const source = { dataset: "CMAPSS", partition: "test", kind: "observed", sha256: "source-hash" };
const model = { name: "model", version: "1", model_id: "model-id", sha256: "model-hash" };
const rows = (count = 3) => Array.from({ length: count }, (_, index) => ({
  cycle: index + 1, setting_1: 0, setting_2: 0, sensors: { sensor_2: 50 + index, sensor_3: 100 }
}));
const engineList = { source, model, sensors: ["sensor_2", "sensor_3"],
  items: [{ engine_id: 1, observed_cycles: 3 }, { engine_id: 2, observed_cycles: 3 }], next_after: null };

function setup(handler) {
  const ids = ["unlock-form", "key-input", "unlock-button", "lock-button", "status", "engine-select",
    "cycle-input", "sensor-select", "predict-button", "history-button", "events-body", "events-next",
    "prediction-value", "prediction-caption", "source-label", "model-label", "plot", "plot-caption",
    "workspace", "chart-empty", "evidence-button", "monitoring-button",
    "evidence-status", "evidence-body", "sensitivity-body",
    "monitoring-status", "monitoring-body", "monitoring-summary"];
  const ui = Object.fromEntries(ids.map((id) => [id, new Element(id === "plot" ? "svg" : "div")]));
  const document = {
    getElementById: (id) => ui[id],
    createElement: (tag) => new Element(tag),
    createElementNS: (namespace, tag) => {
      assert.equal(namespace, "http://www.w3.org/2000/svg");
      return new Element(tag);
    }
  };
  const calls = [];
  const fetch = async (url, options) => {
    calls.push({ url, ...options });
    const custom = handler && handler(url, options, calls);
    if (custom !== undefined) return custom;
    if (url === "/dashboard/engines") return response(engineList);
    if (url.startsWith("/dashboard/engines/")) return response({ source, model, engine_id: Number(url.split("/")[3].split("?")[0]), observed_cycle: 3, history: rows() });
    if (url.startsWith("/dashboard/events?")) return response({ items: [], next_before_id: null });
    if (url === "/predict") return response({ predicted_rul_cycles: 42 });
    throw new Error("Unexpected URL: " + url);
  };
  const app = createDashboard(document, fetch);
  async function unlock() {
    ui["key-input"].value = "private-test-key";
    const pending = ui["unlock-form"].fire("submit");
    assert.equal(ui["key-input"].value, "", "key input clears synchronously");
    await pending;
  }
  return { ui, calls, app, unlock };
}

function assertLocked(ui) {
  assert.equal(ui.workspace.hidden, true);
  assert.equal(ui["key-input"].value, "");
  assert.equal(ui["engine-select"].children.length, 0);
  assert.equal(ui["sensor-select"].children.length, 0);
  assert.equal(ui["cycle-input"].value, "");
  assert.equal(ui.plot.children.length, 0);
  assert.equal(ui["source-label"].textContent, "Source: locked");
  assert.equal(ui["model-label"].textContent, "Model: locked");
  assert.equal(ui["prediction-value"].textContent, "Not predicted");
  assert.equal(ui["events-body"].textContent, "Unlock to view prediction events.");
  assert.equal(ui["predict-button"].disabled, true);
}

test("initialization, unlocking, selections and event history are read-only", async () => {
  const { ui, calls, unlock } = setup();
  assert.equal(calls.length, 0);
  assertLocked(ui);
  assert.equal(ui["key-input"].type, "password");
  await unlock();
  ui["engine-select"].value = "2";
  await ui["engine-select"].fire("change");
  ui["cycle-input"].value = "2";
  await ui["cycle-input"].fire("input");
  await ui["cycle-input"].fire("change");
  ui["sensor-select"].value = "sensor_3";
  await ui["sensor-select"].fire("change");
  await ui["history-button"].fire("click");
  assert.ok(calls.length >= 5);
  assert.ok(calls.every((call) => call.method === "GET"));
  assert.ok(calls.some((call) => call.url === "/dashboard/engines/2?through_cycle=2"));
  for (const call of calls) {
    assert.equal(call.headers["X-API-Key"], "private-test-key");
    assert.equal(call.credentials, "omit");
    assert.equal(call.cache, "no-store");
    assert.ok(!call.url.includes("private-test-key"));
    assert.ok(call.url.startsWith("/"));
  }
  assert.ok(!Object.values(ui).some((element) => element.textContent.includes("private-test-key")));
});

test("only Predict posts the selected engine and history; engine change clears the result", async () => {
  const { ui, calls, unlock } = setup();
  await unlock();
  await ui["predict-button"].fire("click");
  const posts = calls.filter((call) => call.method === "POST");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].url, "/predict");
  assert.deepEqual(JSON.parse(posts[0].body), { engine_id: 1, history: rows() });
  assert.equal(ui["prediction-value"].textContent, "42");
  assert.match(ui["prediction-caption"].textContent, /cycles/);
  ui["engine-select"].value = "2";
  const pending = ui["engine-select"].fire("change");
  assert.equal(ui["prediction-value"].textContent, "Not predicted");
  await pending;
  assert.equal(calls.filter((call) => call.method === "POST").length, 1);
});

test("lock clears all private DOM and aborts requests even when fetch ignores abort", async () => {
  const pending = deferred();
  const { ui, calls, unlock } = setup((url) => url === "/predict" ? pending.promise : undefined);
  await unlock();
  const prediction = ui["predict-button"].fire("click");
  const post = calls.find((call) => call.method === "POST");
  await ui["lock-button"].fire("click");
  assert.equal(post.signal.aborted, true);
  assertLocked(ui);
  pending.resolve(response({ predicted_rul_cycles: 999 }));
  await prediction;
  assertLocked(ui);
});

test("lock guards JSON that resolves after a new unlock", async () => {
  const json = deferred();
  const started = deferred();
  let first = true;
  const { ui, unlock } = setup((url) => {
    if (url === "/dashboard/engines" && first) {
      first = false;
      return { ok: true, status: 200, json() { started.resolve(); return json.promise; } };
    }
  });
  const initial = unlock();
  await started.promise;
  await ui["lock-button"].fire("click");
  await unlock();
  json.resolve({ ...engineList, source: { dataset: "STALE_PRIVATE_SOURCE" }, items: [{ engine_id: 999, observed_cycles: 3 }] });
  await initial;
  assert.equal(ui.workspace.hidden, false);
  assert.equal(ui["engine-select"].value, "1");
  assert.ok(!ui["source-label"].textContent.includes("STALE_PRIVATE_SOURCE"));
});

test("engine and prefix changes invalidate outstanding predictions", async () => {
  for (const selection of ["engine", "prefix"]) {
    const pending = deferred();
    const { ui, calls, unlock } = setup((url) => url === "/predict" ? pending.promise : undefined);
    await unlock();
    const prediction = ui["predict-button"].fire("click");
    if (selection === "engine") {
      ui["engine-select"].value = "2";
      await ui["engine-select"].fire("change");
    } else {
      ui["cycle-input"].value = "2";
      await ui["cycle-input"].fire("input");
      assert.equal(ui["predict-button"].disabled, true);
      await ui["cycle-input"].fire("change");
    }
    assert.equal(calls.find((call) => call.method === "POST").signal.aborted, true);
    pending.resolve(response({ predicted_rul_cycles: 999 }));
    await prediction;
    assert.equal(ui["prediction-value"].textContent, "Not predicted");
  }
});

test("old engine JSON cannot replace a newer selection or continue its unlock flow", async () => {
  const json = deferred();
  const started = deferred();
  const { ui, calls, unlock } = setup((url) => {
    if (url.startsWith("/dashboard/engines/1?")) {
      return { ok: true, status: 200, json() { started.resolve(); return json.promise; } };
    }
  });
  const initial = unlock();
  await started.promise;
  ui["engine-select"].value = "2";
  await ui["engine-select"].fire("change");
  json.resolve({ source: { dataset: "OLD_ENGINE" }, model, history: rows(40) });
  await initial;
  assert.equal(ui["engine-select"].value, "2");
  assert.ok(!ui["source-label"].textContent.includes("OLD_ENGINE"));
  assert.match(ui["plot-caption"].textContent, /3 observations/);
  assert.equal(calls.filter((call) => call.url.startsWith("/dashboard/events?")).length, 0);
  await ui["history-button"].fire("click");
  assert.equal(calls.filter((call) => call.url.startsWith("/dashboard/events?")).length, 1);
});

test("late event JSON cannot repopulate private data after lock", async () => {
  const json = deferred();
  const started = deferred();
  const { ui, calls, unlock } = setup((url) => {
    if (url.startsWith("/dashboard/events?")) {
      return { ok: true, status: 200, json() { started.resolve(); return json.promise; } };
    }
  });
  const initial = unlock();
  await started.promise;
  await ui["lock-button"].fire("click");
  assert.equal(calls.find((call) => call.url.startsWith("/dashboard/events?")).signal.aborted, true);
  json.resolve({ items: [{ event_id: 999, provenance: "PRIVATE_EVENT" }], next_before_id: 999 });
  await initial;
  assertLocked(ui);
  assert.equal(ui["events-next"].disabled, true);
});

test("one pending Predict disables submission and does not submit a duplicate", async () => {
  const pending = deferred();
  const { ui, calls, unlock } = setup((url) => url === "/predict" ? pending.promise : undefined);
  await unlock();
  const prediction = ui["predict-button"].fire("click");
  assert.equal(ui["predict-button"].disabled, true);
  assert.match(ui["prediction-caption"].textContent, /in progress/);
  await ui["predict-button"].fire("click");
  assert.equal(calls.filter((call) => call.method === "POST").length, 1);
  pending.resolve(response({ predicted_rul_cycles: 42 }));
  await prediction;
  assert.equal(ui["predict-button"].disabled, false);
});

test("401 from authenticated endpoints clears the key and private state", async () => {
  for (const endpoint of ["/dashboard/engines", "/dashboard/engines/1?through_cycle=3", "/dashboard/events?limit=25", "/predict"]) {
    const { ui, unlock } = setup((url) => url === endpoint ? response({}, 401) : undefined);
    await unlock();
    if (endpoint === "/predict") await ui["predict-button"].fire("click");
    assertLocked(ui);
    assert.match(ui.status.textContent, /Unauthorized \(401\)/);
  }
});

test("503 is a failed prediction, never a success or an automatic retry", async () => {
  const { ui, calls, unlock } = setup((url) => url === "/predict" ? response({}, 503) : undefined);
  await unlock();
  await ui["predict-button"].fire("click");
  await ui["history-button"].fire("click");
  assert.equal(ui["prediction-value"].textContent, "Not predicted");
  assert.match(ui["prediction-caption"].textContent, /Prediction failed \(503\)/);
  assert.match(ui["prediction-caption"].textContent, /Check events before manually retrying/);
  assert.equal(calls.filter((call) => call.method === "POST").length, 1);
});

test("network POST ambiguity directs the user to events without retrying", async () => {
  const { ui, calls, unlock } = setup((url) => url === "/predict" ? Promise.reject(new Error("network lost")) : undefined);
  await unlock();
  await ui["predict-button"].fire("click");
  assert.match(ui.status.textContent, /outcome is unknown/);
  assert.match(ui.status.textContent, /Check events before manually retrying/);
  await ui["history-button"].fire("click");
  assert.equal(calls.filter((call) => call.method === "POST").length, 1);
});

test("evidence and monitoring buttons enable on unlock and disable on lock", async () => {
  const { ui, unlock } = setup();
  // Initially locked and disabled.
  assert.equal(ui["evidence-button"].disabled, true);
  assert.equal(ui["monitoring-button"].disabled, true);
  await unlock();
  assert.equal(ui["evidence-button"].disabled, false);
  assert.equal(ui["monitoring-button"].disabled, false);
  await ui["lock-button"].fire("click");
  assert.equal(ui["evidence-button"].disabled, true);
  assert.equal(ui["monitoring-button"].disabled, true);
  assert.equal(ui.workspace.hidden, true);
});

test("late evidence JSON cannot repopulate private data after lock", async () => {
  const json = deferred();
  const started = deferred();
  const { ui, unlock } = setup((url) => {
    if (url === "/dashboard/evidence") {
      return { ok: true, status: 200, json() { started.resolve(); return json.promise; } };
    }
  });
  await unlock();
  const evidence = ui["evidence-button"].fire("click");
  await started.promise;
  await ui["lock-button"].fire("click");
  json.resolve({ contexts: [], sensitivity: { status: "stale", items: [] }, uncertainty: { status: "stale", intervals: [] } });
  await evidence;
  assertLocked(ui);
  assert.equal(ui["evidence-status"].textContent, "Locked. Evaluation records are private.");
  assert.equal(ui["evidence-body"].children.length, 0);
});


test("missing source and durable-recording failures have distinct safe messages", async () => {
  const missing = setup((url) => url === "/dashboard/engines" ? response({}, 503) : undefined);
  await missing.unlock();
  assert.match(missing.ui.status.textContent, /source unavailable or unverified/);
  assert.equal(missing.ui["predict-button"].disabled, true);
  const durable = setup((url) => url === "/predict"
    ? response({ detail: "Prediction persistence unavailable" }, 503) : undefined);
  await durable.unlock();
  await durable.ui["predict-button"].fire("click");
  assert.match(durable.ui["prediction-caption"].textContent, /durable recording unavailable/);
  assert.match(durable.ui["prediction-caption"].textContent, /No successful result/);
  assert.equal(durable.calls.filter((call) => call.method === "POST").length, 1);
});

test("error JSON arriving after lock cannot reveal a late private response", async () => {
  const pending = deferred();
  const { ui, unlock, app } = setup((url) => url === "/predict"
    ? { ok: false, status: 503, json: () => pending.promise } : undefined);
  await unlock();
  const submitting = ui["predict-button"].fire("click");
  await Promise.resolve();
  app.lock();
  pending.resolve({ detail: "Prediction persistence unavailable" });
  await submitting;
  assertLocked(ui);
});

test("SVG is bounded, finite and built with SVG DOM nodes", async () => {
  const { ui, unlock } = setup((url) => url.startsWith("/dashboard/engines/")
    ? response({ source, model, history: rows(2000) }) : undefined);
  await unlock();
  assert.ok(ui.plot.children.length <= 303);
  const line = ui.plot.children.find((node) => node.tagName === "polyline");
  const coordinates = line.attributes.points.split(" ");
  assert.equal(coordinates.length, 300);
  assert.ok(coordinates.every((pair) => pair.split(",").every((value) => Number.isFinite(Number(value)))));
  assert.equal(ui["chart-empty"].hidden, true);
  assert.match(ui["plot-caption"].textContent, /physical units not established/);
  ui["sensor-select"].value = "sensor_3";
  await ui["sensor-select"].fire("change");
  assert.ok(!ui.plot.children.find((node) => node.tagName === "polyline").attributes.points.includes("NaN"));
});

test("event cursors are opaque and encoded; event data is text, and paging is GET-only", async () => {
  let page = 0;
  const malicious = "<img src=x onerror=alert(1)>";
  const { ui, calls, unlock } = setup((url) => {
    if (url.startsWith("/dashboard/events?")) return response({
      items: [{ event_id: ++page, recorded_at_utc: malicious, engine_id: 1, observed_cycle: 3,
        predicted_rul_cycles: 42, model_reference: { name: malicious }, provenance: { dataset: malicious } }],
      next_before_id: page === 1 ? "opaque/id?&" : null
    });
  });
  await unlock();
  assert.ok(ui["events-body"].textContent.includes(malicious));
  assert.equal(ui["events-body"].children[0].children.length, 6);
  await ui["events-next"].fire("click");
  assert.equal(ui["events-body"].children.length, 2);
  assert.ok(calls.some((call) => call.url === "/dashboard/events?limit=25&before_id=opaque%2Fid%3F%26"));
  assert.equal(ui["events-next"].disabled, true);
  await ui["history-button"].fire("click");
  assert.equal(ui["events-body"].children.length, 1);
  assert.ok(calls.every((call) => call.method === "GET"));
});

test("empty and failed history have explicit states and cannot be predicted", async () => {
  for (const result of [response({ source, model, history: [] }), response({}, 500)]) {
    const { ui, calls, unlock } = setup((url) => url.startsWith("/dashboard/engines/") ? result : undefined);
    await unlock();
    assert.equal(ui["chart-empty"].hidden, false);
    assert.equal(ui["predict-button"].disabled, true);
    assert.match(ui.status.textContent, /No history|History request failed/);
    await ui["predict-button"].fire("click");
    assert.ok(calls.every((call) => call.method === "GET"));
  }
});

test("empty engine list shows an explicit empty state and keeps prediction disabled", async () => {
  const { ui, calls, unlock } = setup((url) => url === "/dashboard/engines"
    ? response({ ...engineList, items: [] }) : undefined);
  await unlock();
  assert.match(ui.status.textContent, /No engines/);
  assert.match(ui["chart-empty"].textContent, /No engines/);
  assert.equal(ui["predict-button"].disabled, true);
  assert.equal(ui["events-body"].textContent, "No prediction events have been recorded.");
  assert.ok(calls.every((call) => call.method === "GET"));
});

test("a single observed point is visible and missing sensor values show an empty chart", async () => {
  const { ui, unlock } = setup((url) => url.startsWith("/dashboard/engines/")
    ? response({ source, model, history: rows(1) }) : undefined);
  await unlock();
  assert.ok(ui.plot.children.some((node) => node.tagName === "circle"));
  ui["sensor-select"].value = "sensor_missing";
  await ui["sensor-select"].fire("change");
  assert.equal(ui.plot.children.length, 0);
  assert.equal(ui["chart-empty"].hidden, false);
  assert.match(ui["chart-empty"].textContent, /No finite sensor values/);
});
