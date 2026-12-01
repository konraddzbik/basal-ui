'use strict';

(() => {
  const {t, esc, pct, api, $, modelEntry, modelLabel} = window.BasalUI;
  const entryFacts = (entry, answer) => {
    if (entry?.kind === 'comparison') return `<p>${t('Comparison confidence is not calibrated')}</p>`;
    const facts = [];
    if (answer?.calibration != null) facts.push(`${t('Decision calibration status')}: ${esc(answer.calibration)}`);
    for (const key of ['calibration', 'calibration_file', 'selected_calibration', 'shipped_calibration']) {
      const value = entry?.[key];
      if (value != null && value !== '') {
        const label = key === 'calibration_file' ? 'Calibration file' : key === 'selected_calibration' ? 'Selected calibration' : key === 'shipped_calibration' ? 'Shipped calibration' : 'Served calibration';
        facts.push(`${t(label)}: <code>${esc(typeof value === 'object' ? JSON.stringify(value) : value)}</code>`);
      }
    }
    if (entry?.temperature_per_prim && Object.keys(entry.temperature_per_prim).length)
      facts.push(`${t('Served calibration temperatures')}: <code>${esc(JSON.stringify(entry.temperature_per_prim))}</code>`);
    return facts.length ? `<ul class="dt-facts">${facts.map(fact => `<li>${fact}</li>`).join('')}</ul>` : `<p class="muted">${t('No selected or shipped calibration details are exposed by this model.')}</p>`;
  };

  function evidenceRail(answer, q, entry) {
    const type = window.BasalUI.decisionBase(answer, q), cert = entry?.certified || {};
    const t1 = ['choice', 'noul', 'score'].includes(type) ? cert['0.01']?.[type] : null;
    const t5 = ['choice', 'noul', 'score'].includes(type) ? cert['0.05']?.[type] : null;
    const gap = window.BasalUI.certificateGap(answer, entry);
    const reportedConfidence = answer.confidence ?? answer.set_confidence;
    const confidence = reportedConfidence == null ? null : Number(reportedConfidence);
    const applicable = Number.isFinite(confidence) && !answer.deferred && typeof answer.max_error !== 'string' && !gap && answer.confidence != null && (t1 != null || t5 != null);
    const taskItems = answer.type === 'verify' ? answer.claims : answer.type === 'extract' ? answer.fields : null;
    const taskApplicable = Boolean(entry && (Object.keys(entry.certified || {}).length || Object.keys(entry.temperature_per_prim || {}).length || entry.calibration || entry.calibration_file || entry.selected_calibration || entry.shipped_calibration) && taskItems && !answer.deferred && answer.refused == null && typeof answer.max_error !== 'string' && !gap && Object.values(taskItems).some(item => Object.values(item?.automated || {}).some(value => value === true || value === false)));
    const reasons = [];
    if (taskApplicable) reasons.push(t('This task reports automation for its individual claims or fields.'));
    else if (answer.deferred) reasons.push(t('This answer was deferred; thresholds do not change that decision.'));
    if (typeof answer.max_error === 'string') reasons.push(t('The requested max_error is not certified: {reason}', {reason: answer.max_error}));
    if (gap) reasons.push(gap);
    else if (!taskApplicable && !answer.deferred && typeof answer.max_error !== 'string' && applicable)
      reasons.push(t('The served calibration and answer scope are applicable; thresholds shown are model-reported values.'));
    else if (!taskApplicable && !answer.deferred && typeof answer.max_error !== 'string' && reportedConfidence == null)
      reasons.push(t('This answer does not report a confidence value.'));
    else if (!taskApplicable && !answer.deferred && typeof answer.max_error !== 'string' && answer.confidence == null)
      reasons.push(t('Individual confidence is not reported for this answer.'));
    else if (!taskApplicable && !answer.deferred && typeof answer.max_error !== 'string' && !Number.isFinite(confidence))
      reasons.push(t('The reported confidence is not a finite number.'));
    else if (!taskApplicable && !answer.deferred && typeof answer.max_error !== 'string' && !['choice', 'noul', 'score'].includes(type))
      reasons.push(t('No certified thresholds are available for this answer type.'));
    else if (!taskApplicable && !answer.deferred && typeof answer.max_error !== 'string' && t1 == null && t5 == null)
      reasons.push(t('No certified thresholds are reported for this model and answer type.'));
    const reason = reasons.join(' ');
    const status = taskApplicable ? t('Task automation reported for this answer') : applicable ? t('Thresholds apply to this answer') : t('Threshold applicability not established');
    const thresholds = `<dl class="dt-thresholds"><div><dt>${t('1% error threshold')}</dt><dd>${t1 == null ? t('Not reported') : esc(Number(t1).toFixed(4))}</dd></div><div><dt>${t('5% error threshold')}</dt><dd>${t5 == null ? t('Not reported') : esc(Number(t5).toFixed(4))}</dd></div></dl>`;
    return `<aside data-certification-evidence class="dt-evidence" aria-label="${t('Calibration evidence')}"><div class="dt-evidence-main"><h4>${t('Calibration evidence')}</h4><div class="dt-confidence"><span>${t('Confidence')}</span><strong>${confidence == null || !Number.isFinite(confidence) ? '—' : esc(pct(confidence))}</strong></div>${thresholds}<p class="dt-applicability ${applicable || taskApplicable ? 'is-applicable' : ''}"><strong>${status}</strong>${reason ? `<span>${esc(reason)}</span>` : ''}</p></div><details class="dt-calibration"><summary>${t('Active calibration facts')}</summary>${entryFacts(entry, answer)}</details></aside>`;
  }

  function answerPanel(name, answer, q, entry) {
    q ||= {};
    if (!answer || typeof answer !== 'object') return `<article class="answer dt-answer"><h3>${esc(name)}</h3><div class="dt-answer-layout"><div class="dt-answer-main"><pre>${esc(JSON.stringify(answer, null, 2))}</pre></div>${evidenceRail({}, q, entry)}</div></article>`;
    const type = answer.type || q.type || 'unknown', view = window.BasalUI.RESULT_VIEWS[type];
    const body = view ? view(answer, q, entry) : answer.probabilities && typeof answer.probabilities === 'object'
      ? window.BasalUI.decisionView(name, answer, q) : `<pre>${esc(JSON.stringify(answer, null, 2))}</pre>`;
    return `<article class="answer dt-answer"><h3><span>${esc(name)}</span><span class="chip">${esc(type)}</span>${answer.experimental ? `<span class="badge experimental">${t('experimental')}</span>` : ''}</h3><div class="dt-answer-layout"><div class="dt-answer-main">${safetyStrip(answer, q, entry)}${thinkBlock(answer)}${body}</div>${evidenceRail(answer, q, entry)}</div></article>`;
  }

  let sequence = 0, ready = [], readySignature = '', running = false;
  const modelById = id => ready.find(model => model.id === id);
  const requestMedia = request => Array.isArray(request.media) ? request.media : [];
  const displayRequest = request => JSON.stringify(Object.fromEntries(Object.entries(request).filter(([key]) => key !== 'source_url')), function (key, value) {
    return key === 'data' && (this?.type === 'image' || this?.type === 'audio') && typeof value === 'string'
      ? `[${this.type} data omitted from display; ${value.length} characters]` : value;
  }, 2);


  function renderResults(data, request, entry, mediaSnapshot) {
    const answers = data?.answers || data || {};
    const answerHtml = Object.entries(answers).map(([name, answer]) => `<div class="dt-result"><p class="dt-used">${t('Request')}: <code>${esc(name)}</code> · ${t('Model')}: <code>${esc(request.model)}</code></p>${(data?.usage?.skipped||[]).includes(name) ? `<article class="answer"><h3>${esc(name)}</h3><span class="badge fit-tight">${t('Skipped')}</span></article>` : answerPanel(name, answer, request.questions?.[name] || {}, entry)}</div>`).join('');
    const spans = typeof request.state === 'string' ? sourceSpans(answers, request) : [];
    const u = data?.usage, mediaUsage = u?.media ? ` · ${t('Media')}: ${esc(u.media.images ?? 0)} ${t('images')}, ${esc(u.media.audio ?? 0)} ${t('audio')}, ${esc(u.media.media_tokens ?? 0)} ${t('tokens')}` : '';
    const thinkUsage = u?.think_questions != null ? ` · ${t('Thought on')}: ${esc(u.think_questions)} · ${t('Output tokens')}: ${esc(u.output_tokens ?? 0)}` : '';
    const extraUsage = [['branches', u?.branches], ['second_order_branches', u?.second_order_branches], ['lane', u?.lane]].filter(([, value]) => value != null).map(([key, value]) => `${t(key)}: ${esc(value)}`).join(' · ');
    const usage = u ? `<p class="answer-meta">${t('Latency')}: ${esc(u.latency_ms ?? '—')} ms · ${t('Input tokens')}: ${esc(u.input_tokens ?? '—')} · ${t('Questions')}: ${esc(u.questions ?? '—')}${extraUsage ? ` · ${extraUsage}` : ''}${mediaUsage}${thinkUsage}</p>` : '';
    const meter = u && entry?.context ? `<p class="answer-meta">${t('Longest prompt')} ${esc(u.longest_prompt_tokens ?? '—')} / ${esc(entry.context.limit ?? '—')} ${t('tokens')} · ${t('policy')} ${esc(entry.context.overflow)}</p>` : '';
    return `<div class="dt-result-body"><details class="dt-request-used"><summary>${t('Exact request sent to {model}', {model: esc(request.model)})}</summary><pre>${esc(displayRequest(request))}</pre></details>${resultBanners(entry, u)}${usage}${meter}${answerHtml || `<p class="empty">${t('No answers returned.')}</p>`}${spans.length ? renderSource(request.state, spans) : ''}${imageSources(answers, request, mediaSnapshot)}<details class="dt-raw"><summary>${t('Raw response')}</summary><pre>${esc(JSON.stringify(data, null, 2))}</pre></details></div>`;
  }

  function mount() {
    const playground = $('#playground .playground-shell');
    if (!playground || $('#decisionCompare')) return;
    playground.insertAdjacentHTML('afterend', `<section id="decisionCompare" class="card dt-compare" aria-labelledby="dt-title"><header class="dt-head"><div><div class="section-index">${t('REAL MODEL COMPARISON')}</div><h2 id="dt-title">${t('Compare loaded models')}</h2><p class="muted">${t('Run the current Playground request against two ready models using the same frozen input.')}</p></div></header><div class="dt-controls"><label><span>${t('First model')}</span><select class="select dt-model" aria-label="${t('First comparison model')}"></select></label><label><span>${t('Second model')}</span><select class="select dt-model" aria-label="${t('Second comparison model')}"></select></label><button type="button" class="btn" id="dt-run">${t('Compare models')}</button></div><p class="dt-error error-box" role="alert" hidden></p><div class="dt-prompt" hidden></div><div class="dt-grid" aria-live="polite"></div></section>`);
    $('#dt-run').addEventListener('click', compare);
    $('#decisionCompare').addEventListener('change', event => {
      if (event.target.matches('.dt-model') && !running) {
        sequence++;
        clearCompareOutput();
        reconcileSelects();
      }
    });
  }

  function clearCompareOutput() {
    const grid = $('#decisionCompare .dt-grid');
    if (grid) grid.replaceChildren();
    $('#decisionCompare .dt-prompt').hidden = true;
  }
  function setError(message) {
    const node = $('#decisionCompare .dt-error');
    node.textContent = message;
    node.hidden = !message;
  }
  function reconcileSelects() {
    const selects = [...document.querySelectorAll('#decisionCompare .dt-model')];
    if (!selects.length) return;
    const old = selects.map(select => select.value), focused = selects.indexOf(document.activeElement);
    const primary = ready.filter(model => model.kind !== 'comparison');
    const first = primary.some(model => model.id === old[0]) ? old[0] : primary.some(model => model.id === window.BasalUI.selectedModel) ? window.BasalUI.selectedModel : primary[0]?.id || '';
    for (const [index, select] of selects.entries()) {
      const choices = index === 0 ? primary : ready;
      const signature = JSON.stringify(choices.map(model => [model.id, model.kind]));
      if (select.dataset.modelSignature !== signature) {
        select.innerHTML = choices.map(model => `<option value="${esc(model.id)}">${esc(modelLabel(model))}${model.kind === 'comparison' ? ` · ${t('Comparison')}` : model.kind === 'cascade' ? ` · ${t('Cascade')}` : ''}</option>`).join('') || `<option value="">${t('No model loaded')}</option>`;
        select.dataset.modelSignature = signature;
      }
      const next = index === 0 ? first : choices.some(model => model.id === old[index] && old[index] !== first) ? old[index] : choices.find(model => model.id !== first)?.id || '';
      select.value = next;
      select.disabled = !first || ready.length < 2 || running;
    }
    $('#dt-run').disabled = !first || ready.length < 2 || running;
    if (focused >= 0) selects[focused].focus();
  }

  async function compare() {
    const run = ++sequence, button = $('#dt-run'), grid = $('#decisionCompare .dt-grid');
    setError('');
    let base;
    try {
      const jsonMode = $('#editJsonToggle').checked;
      base = jsonMode ? JSON.parse($('#requestJson').value) : window.BasalUI.buildRequest();
      const objectError = window.BasalUI.requestObjectError(base, t('The request must be a JSON object.'));
      if (objectError) throw objectError;
      if (!jsonMode) {
        const cardError = window.BasalUI.requestCardErrors(document.querySelectorAll('.question'), t('question'));
        if (cardError) throw cardError;
      }
    } catch (error) { setError(error.message); return; }
    const [first, second] = [...document.querySelectorAll('#decisionCompare .dt-model')].map(select => select.value), models = [first, second].map(modelById);
    if (!models[0] || !models[1] || first === second) { setError(t('Choose two different ready models.')); return; }
    const limitError = window.BasalUI.toolBudgetError(base, first) || window.BasalUI.toolBudgetError(base, second); if (limitError) { setError(limitError); return; }
    const mediaTypes = [...new Set(requestMedia(base).map(media => media?.type).filter(type => type === 'image' || type === 'audio'))];
    const unsupported = models.filter(model => model.kind !== 'comparison').map(model => ({id: model.id, types: mediaTypes.filter(type => !(model.media || []).includes(type))})).filter(item => item.types.length);
    if (unsupported.length) {
      setError(t('The selected models cannot all accept this request media: {models}. Choose two models that support every listed media type, or remove the media.', {models: unsupported.map(item => `${item.id} (${window.BasalUI.mediaTitle(item.types)})`).join('; ')}));
      return;
    }
    const evidenceQuestions = requestMedia(base).length ? Object.entries(base.questions || {}).filter(([, q]) => q?.evidence).map(([name]) => name) : [];
    if (evidenceQuestions.length) { setError(t('Evidence spans are read from state text and cannot be used with media: {questions}.', {questions: evidenceQuestions.join(', ')})); return; }
    let snapshot;
    try { snapshot = window.BasalUI.stripMcpMetadata(base); } catch (error) { setError(error.message); return; }
    delete snapshot.model;
    const mediaSnapshot = requestMedia(snapshot).map(media => {
      const item = window.BasalUI.selectedMedia.find(current => current.data === media?.data);
      return item ? {kind: item.kind, data: item.data, file: item.file, elements: item.elements ? structuredClone(item.elements) : undefined} : null;
    });
    const entries = Object.fromEntries(models.map(model => [model.id, structuredClone(modelEntry(model.id))]));
    const stamps = Object.fromEntries(models.map(model => [model.id, window.BasalUI.modelEvidenceStamp(model.id)]));
    const prompt = $('#decisionCompare .dt-prompt');
    prompt.hidden = false;
    prompt.innerHTML = `<strong>${t('Frozen request snapshot')}</strong><pre>${esc(displayRequest(snapshot))}</pre>`;
    running = true;
    reconcileSelects();
    grid.innerHTML = models.map(model => `<article class="dt-model-result" data-model="${esc(model.id)}" data-running="true"><h3>${esc(modelLabel(model))}</h3>${model.kind==='comparison'?window.BasalUI.comparisonBadge():''}<p class="dt-used">${t('This model will receive the frozen request above.')}</p><p class="muted">${t('Running…')}</p></article>`).join('');
    try {
      await Promise.all(models.map(async (model, index) => {
        const request = structuredClone(snapshot); request.model = model.id;
        const started = performance.now();
        let data, error;
        try { data = await api('/api/decide', {method: 'POST', body: JSON.stringify(request)}); }
        catch (reason) { error = reason; }
        if (run !== sequence) return;
        const panel = grid.children[index], latency = performance.now() - started;
        panel.removeAttribute('data-running');
        panel.innerHTML = error
          ? `<h3>${esc(modelLabel(model))}</h3>${model.kind==='comparison'?window.BasalUI.comparisonBadge():''}<p class="dt-used">${t('Request sent')}: <code>${esc(model.id)}</code></p><details class="dt-request-used"><summary>${t('Exact request sent to {model}', {model: esc(model.id)})}</summary><pre>${esc(displayRequest(request))}</pre></details><div class="error-box" role="alert">${esc(error.message || String(error))}</div>`
          : `<h3>${esc(modelLabel(model))}</h3>${model.kind==='comparison'?window.BasalUI.comparisonBadge():''}<p>${t('Latency')}: ${esc(window.BasalUI.num(latency, 0))} ms</p>${renderResults(data, request, entries[model.id], mediaSnapshot)}`;
      }));
      grid.querySelectorAll('.dt-model-result').forEach(card=>{card.dataset.evidenceModel=card.dataset.model;card.dataset.evidenceStamp=stamps[card.dataset.model];window.BasalUI.invalidateModelEvidence(card);});
    } catch (error) {
      if (run === sequence) setError(error.message || String(error));
    } finally {
      if (run === sequence) {
        running = false;
        reconcileSelects();
      }
    }
  }

  function refreshModels(models) {
    mount();
    const nextReady = Array.isArray(models) ? models.filter(model => model?.id && model.state === 'ready') : [];
    const signature = JSON.stringify(nextReady.map(model => [model.id, model.kind, model.media || []]));
    if (signature !== readySignature) {
      readySignature = signature;
      if (!running) {
        sequence++;
        const grid = $('#decisionCompare .dt-grid');
        if (grid) grid.replaceChildren();
        $('#decisionCompare .dt-prompt').hidden = true;
      }
    }
    ready = nextReady;
    reconcileSelects();
  }

  function selectComparison(id) {
    const select = document.querySelectorAll('#decisionCompare .dt-model')[1];
    if (select && ready.some(model => model.id === id)) {
      select.value = id;
      select.dispatchEvent(new Event('change', {bubbles:true}));
    }
  }

  window.DecisionTools = {answerPanel, refreshModels, selectComparison, invalidateModelEvidence:()=>document.querySelectorAll('#decisionCompare .dt-model-result').forEach(window.BasalUI.invalidateModelEvidence)};
  document.addEventListener('DOMContentLoaded', () => { mount(); refreshModels(window.BasalUI.readyModels()); });
})();
