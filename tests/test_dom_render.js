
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
