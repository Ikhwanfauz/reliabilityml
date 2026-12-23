"""Runtime DOM rendering regression test for Overview cards.

Executes the actual site/app.js in a Node.js vm context with a mock DOM,
then calls renderModelIdentity() and renderEvalSummary() to verify the
Overview cards populate with real values from demo_data.json and
demo_summary.json.
"""

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "site" / "app.js"
DEMO_SUMMARY = ROOT / "site" / "data" / "demo_summary.json"
DEMO_DATA = ROOT / "site" / "data" / "demo_data.json"

NODE_TEST = Path(__file__).parent / "test_dom_render.js"


def _write_node_test():
    node_code = r"""
const vm = require('vm');
const fs = require('fs');

const rawAppJs = fs.readFileSync(process.env.APP_JS, 'utf8');
const demoSummary = JSON.parse(fs.readFileSync(process.env.DEMO_SUMMARY, 'utf8'));
const demoData = JSON.parse(fs.readFileSync(process.env.DEMO_DATA, 'utf8'));

// Remove top-level 'let' declarations so they don't overwrite sandbox globals
let appJs = rawAppJs
  .replace(/let demoData = null;/g, "")
  .replace(/let demoSummary = null;/g, "")
  .replace(/let monitoringData = null;/g, "")
  .replace(/let current = null;/g, "");

const mockWindow = { addEventListener: () => {} };
const mockDocument = {
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener: () => {},
  createElement(tag) {
    const el = {
      innerHTML: '',
      setAttribute: () => {},
      classList: { add: () => {}, remove: () => {}, toggle: () => {} },
      addEventListener: () => {},
      appendChild: (child) => { el.children = el.children || []; el.children.push(child); },
    };
    Object.defineProperty(el, 'textContent', {
      set(val) {
        el.innerHTML = String(val === null || val === undefined ? '' : val)
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;')
          .replace(/'/g, '&#039;');
      },
      get() { return el.innerHTML; },
    });
    return el;
  },
};
const elements = {};
mockDocument.getElementById = (id) => {
  if (!elements[id]) {
    elements[id] = mockDocument.createElement("div");
  }
  return elements[id];
};

const sandbox = {
  global: null,
  window: mockWindow,
  document: mockDocument,
  debugLog: [],
  console: {
    error: (...args) => { sandbox.debugLog.push('ERROR: ' + args.join(' ')); },
    log: (...args) => { sandbox.debugLog.push('LOG: ' + args.join(' ')); },
    warn: (...args) => { sandbox.debugLog.push('WARN: ' + args.join(' ')); },
  },
  demoData,
  demoSummary,
  monitoringData: null,
  current: null,
  escapeHtml: (text) => String(text === null || text === undefined ? "" : text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;"),
};
sandbox.global = sandbox;

vm.createContext(sandbox);
vm.runInContext(appJs, sandbox);

// Call render functions inside the context
const result = vm.runInContext(`
  (() => {
    try {
      renderModelIdentity();
    } catch (e) {
      debugLog.push('renderModelIdentity error: ' + e.message);
    }
    try {
      renderEvalSummary();
    } catch (e) {
      debugLog.push('renderEvalSummary error: ' + e.message);
    }
    // Test selectExample for all 5 examples
    const selections = [];
    try {
      const engines = [
        {engine_id: 1, through_cycle: 31},
        {engine_id: 5, through_cycle: 100},
        {engine_id: 10, through_cycle: 200},
        {engine_id: 20, through_cycle: 250},
        {engine_id: 50, through_cycle: 150},
      ];
      engines.forEach(e => {
        try {
          selectExample(e.engine_id, e.through_cycle);
          const engEl = document.getElementById('show-engine');
          const cycEl = document.getElementById('show-cycle');
          const obsEl = document.getElementById('show-observed');
          const predEl = document.getElementById('show-prediction');
          const chartEl = document.getElementById('sensor-chart');
          selections.push({
            engine_id: e.engine_id,
            through_cycle: e.through_cycle,
            show_engine: engEl.innerHTML,
            show_cycle: cycEl.innerHTML,
            show_observed: obsEl.innerHTML,
            show_prediction: predEl.innerHTML,
            chart_has_rect: chartEl.innerHTML.includes('<rect'),
            chart_has_line: chartEl.innerHTML.includes('<line'),
            chart_has_bar_disclaimer: chartEl.innerHTML.includes('not comparable across sensors'),
          });
        } catch (err) {
          selections.push({engine_id: e.engine_id, error: err.message});
        }
      });
    } catch (err) {
      debugLog.push('selectExample block error: ' + err.message);
    }
    const identityEl = document.getElementById('model-identity');
    const evalEl = document.getElementById('eval-summary');
    return {
      modelIdentity: identityEl.innerHTML,
      evalSummary: evalEl.innerHTML,
      selections,
      debugLog: debugLog.join('|'),
    };
  })();
`, sandbox);

process.stdout.write(JSON.stringify(result));
"""
    NODE_TEST.write_text(node_code)


@pytest.fixture(scope="module")
def node_results():
    _write_node_test()
    import os
    env = dict(os.environ)
    env["APP_JS"] = str(APP_JS)
    env["DEMO_SUMMARY"] = str(DEMO_SUMMARY)
    env["DEMO_DATA"] = str(DEMO_DATA)
    proc = subprocess.run(
        ["node", str(NODE_TEST)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    if proc.returncode != 0:
        pytest.fail(f"Node test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return json.loads(proc.stdout)


def test_node_available():
    proc = subprocess.run(["node", "--version"], capture_output=True, text=True)
    assert proc.returncode == 0, "Node.js is required for DOM rendering regression test"


def test_no_js_errors(node_results):
    """No JavaScript errors should occur during rendering."""
    assert node_results.get("debugLog", "") == "", f"JS errors: {node_results.get('debugLog', '')}"


def test_model_identity_renders_real_values(node_results):
    html = node_results["modelIdentity"]
    assert "ReliabilityML-FD001-RUL" in html, f"Model name not found in: {html}"
    assert 'v2' in html, f"Model version not found in: {html}"
    assert "437d2c985cfb9abaac766f9090c5edda622efedf542ce5efb82b8effd2faf661" in html, f"SHA-256 not found in: {html}"
    assert "RandomForestRegressor" in html
    assert "skops" in html
    assert len(html.strip()) > 100


def test_eval_summary_renders_champion(node_results):
    html = node_results["evalSummary"]
    assert "20.58" in html, f"Champion MAE not found in: {html}"
    assert "28.96" in html, f"Champion RMSE not found in: {html}"
    assert "11.08" in html, f"Champion mean signed error not found in: {html}"
    assert "100" in html, f"Champion endpoint count not found in: {html}"
    assert "evidence/m02-a-batch2/evaluation.json" in html, f"Champion source not found in: {html}"


def test_eval_summary_renders_cv_separately(node_results):
    html = node_results["evalSummary"]
    assert "Cross-validation reference" in html
    assert "24.04" in html, f"CV MAE not found in: {html}"
    assert "33.69" in html, f"CV RMSE not found in: {html}"
    assert "7.48" in html, f"CV mean signed error not found in: {html}"
    assert "80" in html, f"CV endpoint count not found in: {html}"
    assert "evidence/m02-b-batch2-v2-full/verification.json" in html


def test_no_mse_labeling(node_results):
    combined = node_results["modelIdentity"] + node_results["evalSummary"]
    # "mean squared error" may only appear as part of the "NOT mean squared error" clarification
    import re
    for mention_ctx in re.finditer(r'.{0,20}mean squared error.{0,20}', combined.lower()):
        ctx = mention_ctx.group(0)
        assert 'not mean squared error' in ctx, f"Found 'mean squared error' without 'NOT' clarification: {ctx}"


def test_elements_not_empty(node_results):
    assert len(node_results["modelIdentity"].strip()) > 100
    assert len(node_results["evalSummary"].strip()) > 200

def test_no_js_errors(node_results):
    """No JavaScript errors should occur during rendering."""
    assert node_results.get("debugLog", "") == "", f"JS errors: {node_results.get('debugLog', '')}"


def test_select_example_metadata_fields(node_results):
    """selectExample() must update all 4 metadata fields with verified values."""
    selections = node_results.get("selections", [])
    assert len(selections) == 5, f"Expected 5 selections, got {len(selections)}"

    expected = [
        {"engine_id": 1, "through_cycle": 31, "predicted_rul": 180.89, "observed_cycles": 31},
        {"engine_id": 5, "through_cycle": 100, "predicted_rul": 105.12, "observed_cycles": 98},
        {"engine_id": 10, "through_cycle": 200, "predicted_rul": 122.67, "observed_cycles": 192},
        {"engine_id": 20, "through_cycle": 250, "predicted_rul": 18.57, "observed_cycles": 184},
        {"engine_id": 50, "through_cycle": 150, "predicted_rul": 109.23, "observed_cycles": 74},
    ]

    for i, exp in enumerate(expected):
        sel = selections[i]
        assert "error" not in sel, f"Selection {exp['engine_id']} failed: {sel.get('error')}"
        assert sel["show_engine"] == str(exp["engine_id"]), f"Engine ID mismatch for {exp['engine_id']}"
        assert sel["show_cycle"] == str(exp["through_cycle"]), f"Through cycle mismatch for {exp['engine_id']}"
        assert sel["show_observed"] == str(exp["observed_cycles"]), f"Observed cycles mismatch for {exp['engine_id']}"
        assert sel["show_prediction"] == f"{exp['predicted_rul']:.2f}", f"Predicted RUL mismatch for {exp['engine_id']}"


def test_chart_is_bar_not_line(node_results):
    """Chart must render horizontal bars (rect elements), not connecting lines."""
    selections = node_results.get("selections", [])
    assert len(selections) == 5
    for sel in selections:
        assert sel["chart_has_rect"] is True, f"Chart missing rect elements for engine {sel['engine_id']}"
        assert sel["chart_has_line"] is False, f"Chart should not use line elements for engine {sel['engine_id']}"
        assert sel["chart_has_bar_disclaimer"] is True, f"Chart missing scale disclaimer for engine {sel['engine_id']}"
