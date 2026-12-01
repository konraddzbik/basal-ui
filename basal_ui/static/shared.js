'use strict';

window.BasalUI = {
  reconcile(container, keyOf, items, renderNode, updateNode = () => {}) {
    const existing = new Map([...container.children].filter(node => node.hasAttribute('data-reconcile-key')).map(node => [node.dataset.reconcileKey, node]));
    let cursor = container.firstElementChild;
    for (const item of items) {
      const key = String(keyOf(item));
      let node = existing.get(key);
      if (node) existing.delete(key);
      else node = renderNode(item);
      updateNode(node, item);
      node.dataset.reconcileKey = key;
      if (node !== cursor) container.insertBefore(node, cursor);
      cursor = node.nextElementSibling;
    }
    for (const node of existing.values()) node.remove();
    for (const node of [...container.children]) if (!node.hasAttribute('data-reconcile-key')) node.remove();
  },
  stripMcpMetadata(request) {
    const copy = structuredClone(request);
    if (copy.questions && typeof copy.questions === 'object' && !Array.isArray(copy.questions)) {
      for (const question of Object.values(copy.questions)) {
        if (question && typeof question === 'object' && !Array.isArray(question)) delete question._mcp_source;
      }
    }
    return copy;
  },
  requestObjectError(request, message) {
    return request && typeof request === 'object' && !Array.isArray(request) ? null : new Error(message);
  },
  requestCardErrors(cards, emptyName) {
    const invalid = [...cards].filter(card => card._error);
    return invalid.length ? new Error(invalid.map(card => `${card.querySelector('.q-name').value || emptyName}: ${card._error}`).join('\n')) : null;
  },
  toolLimit(model) {
    const format = window.BasalUI.modelEntry(model)?.prompt_format;
    return format === 1 || format === '1' ? 10 : format === 2 || format === '2' ? 255 : null;
  },
  toolBudgetError(request, model) {
    const limit = window.BasalUI.toolLimit(model);
    if (!limit || !request?.questions || typeof request.questions !== 'object') return '';
    for (const question of Object.values(request.questions)) {
      if (question?.type !== 'tool' || !Array.isArray(question.tools)) continue;
      const extras = Array.isArray(question.extra) ? question.extra.length : question.multi ? 0 : 3;
      if (question.tools.length + extras > limit) return window.BasalUI.t('Tools and other options exceed the active model limit of {limit}.', {limit});
    }
    return '';
  },
};
const basalUI = window.BasalUI;
const fallback = {
  t: (...args) => t(...args),
  ts: (...args) => ts(...args),
  tp: (...args) => tp(...args),
};
const forwarded = name => {
  const wrapper = (...args) => {
    const target = basalUI[name] === wrapper ? fallback[name] : basalUI[name];
    if (typeof target !== 'function') throw new Error(`BasalUI.${name} is not available yet.`);
    return target(...args);
  };
  return wrapper;
};
for (const name of ['api', 'esc', 'setChecked', 'confirmDialog', 'toast', '$', 'gb', 'pct', 'num', 'shortName', 'modelEntry', 'modelLabel', 't', 'ts', 'tp']) {
  basalUI[name] = forwarded(name);
}
for (const name of ['act', 'copyText', 'refreshStatus', 'rerenderFilters', 'selectModelsTab', 'showView', 'buildRequest', 'connectionEndpoint', 'syncRequest', 'parseQuestionCard', 'updateGateReferences', 'refreshOpenGates', 'renderSelectedMedia', 'showMediaError', 'decisionBase', 'certificateGap', 'decisionView', 'modelEvidenceStamp', 'invalidateModelEvidence', 'readyModels', 'mediaTitle', 'comparisonBadge', 'readCostRows', 'renderCostMatrix', 'addQuestion', 'setSelectedMedia']) {
  basalUI[name] = forwarded(name);
}
Object.defineProperties(basalUI, {
  statusCache: {configurable: true, get: () => null},
  serveData: {configurable: true, get: () => null},
  modelData: {configurable: true, get: () => []},
  hw: {configurable: true, get: () => null},
  examples: {configurable: true, get: () => []},
});
