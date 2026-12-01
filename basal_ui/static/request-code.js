'use strict';

window.RequestCode = (() => {
  const {t, esc, $} = window.BasalUI;
  const formats = [['curl','System One · curl'],['python','System One · Python'],['openai','OpenAI Decisions · curl'],['mcp','MCP']];
  let root = null, format = 'curl', snippet = '', connectionSignature = '', copyFeedbackTimer = 0, generation = 0;
  const shell = value => `'${String(value).replaceAll("'", "'\\''")}'`;
  function request() {
    const json = $('#editJsonToggle').checked;
    const body = json ? JSON.parse($('#requestJson').value) : window.BasalUI.buildRequest();
    const objectError = window.BasalUI.requestObjectError(body, t('The request must be a JSON object.'));
    if (objectError) throw objectError;
    delete body.source_url;
    if (!json) {
      const cardError = window.BasalUI.requestCardErrors(document.querySelectorAll('.question'), '');
      if (cardError) throw cardError;
    }
    const model = $('#playgroundModel').value || body.model;
    if (!model) throw new Error(t('Choose a model before generating API examples.'));
    const limitError = window.BasalUI.toolBudgetError(body, model); if (limitError) throw new Error(limitError);
    return {...window.BasalUI.stripMcpMetadata(body), model};
  }
  function python(value, pad = '') {
    if (value == null) return 'None';
    if (typeof value === 'boolean') return value ? 'True' : 'False';
    if (typeof value === 'number') return Number.isFinite(value) ? String(value) : 'None';
    if (typeof value === 'string') return JSON.stringify(value);
    const inner = pad + '    ';
    if (Array.isArray(value)) return value.length ? `[\n${value.map(item => inner + python(item,inner)).join(',\n')},\n${pad}]` : '[]';
    const entries = Object.entries(value).filter(([,item]) => item !== undefined);
    return entries.length ? `{\n${entries.map(([key,item]) => `${inner}${JSON.stringify(key)}: ${python(item,inner)}`).join(',\n')},\n${pad}}` : '{}';
  }
  function refuse(fields) {
    throw new Error(t('This protocol cannot preserve these request fields: {fields}. Use System One instead.', {fields:fields.join(', ')}));
  }
  function decisions(body) {
    const extra = Object.keys(body).filter(key => !['model','state','questions','media','detail'].includes(key));
    if (extra.length) refuse(extra);
    if (typeof body.state !== 'string') refuse([`state (${t('structured')})`]);
    if (body.detail && body.detail !== 'default') refuse([`detail (${t('other than default')})`]);
    const media = body.media || [];
    if (!Array.isArray(media) || media.some(item => !item || item.type !== 'image' || typeof item.data !== 'string')) refuse([`media (${t('audio or invalid')})`]);
    if(!body.questions||typeof body.questions!=='object'||Array.isArray(body.questions))throw new Error(t('OpenAI Decisions needs between 1 and 200 questions.'));
    const questions = Object.entries(body.questions).map(([name,q]) => {
      if(!q||typeof q!=='object'||Array.isArray(q))throw new Error(t('OpenAI Decisions needs non-empty text instructions for every question.'));
      const type = q.type || 'choice';
      if (!['choice','noul','score'].includes(type)) refuse([`${name}: ${type}`]);
      const unknown = Object.keys(q).filter(key => !['type','instructions','criteria','levels','option_keys'].includes(key));
      if (unknown.length) refuse(unknown.map(key => `${name}.${key}`));
      if (q.option_keys && q.option_keys !== 'show') refuse([`${name}.option_keys`]);
      if (typeof q.instructions !== 'string' || !q.instructions.trim()) throw new Error(t('OpenAI Decisions needs non-empty text instructions for every question.'));
      const result = {name,type:type === 'noul' ? 'predicate' : type,instructions:q.instructions};
      const criteria = q.criteria ?? q.levels ?? [];
      if (type === 'noul') { if (typeof criteria !== 'object' || criteria === null || Object.keys(criteria).length) refuse([`${name}.criteria`]); return result; }
      if(typeof criteria==='string')refuse([`${name}.criteria`]);
      const entries = Array.isArray(criteria)
        ? criteria.map(item => [type === 'score' && ['string','number'].includes(typeof item) ? String(item) : item,null])
        : criteria&&typeof criteria==='object'?Object.entries(criteria):[];
      if (entries.some(([key]) => typeof key !== 'string')||entries.some(([,description])=>description!=null&&typeof description!=='string')) refuse([`${name}.criteria`]);
      const limit = type === 'choice' ? 255 : 10;
      if (entries.length < 2 || entries.length > limit) throw new Error(t('OpenAI Decisions needs between 2 and {limit} options for {question}.', {limit,question:name}));
      result[type === 'choice' ? 'choices' : 'levels'] = entries.map(([key,description]) => ({[type === 'choice' ? 'value' : 'label']:key,...(typeof description==='string' ? {description} : {})}));
      return result;
    });
    if (!questions.length || questions.length > 200) throw new Error(t('OpenAI Decisions needs between 1 and 200 questions.'));
    const input = media.length ? [{role:'user',content:[{type:'input_text',text:body.state},...media.map(item => {
      const selected = window.BasalUI.selectedMedia.find(current => current.kind === 'image' && current.data === item.data);
      return {type:'input_image',image_url:item.data.startsWith('data:') ? item.data : `data:${selected?.file?.type || 'image/png'};base64,${item.data}`};
    })]}] : body.state;
    return {model:body.model,input,questions};
  }
  const mcpAvailable = () => Boolean(window.BasalUI.serveData?.mcp_available && window.BasalUI.statusCache?.serving?.running && window.BasalUI.statusCache.serving.mcp);
  function toolCall(body) {
    if (!mcpAvailable()) throw new Error(t('Start the API server with MCP enabled to use this example.'));
    const routes = Boolean(window.BasalUI.statusCache.serving.mcp_models);  // engine 2.5.0: the tools take `model`
    const first = window.BasalUI.statusCache.serving.models?.[0];
    if (!routes && body.model !== first) throw new Error(t('MCP routes to {model}, not the selected model. Use System One to target the selected model.', {model:first || t('No model loaded')}));
    const extra = Object.keys(body).filter(key => !['model','state','questions','lang','facts'].includes(key));
    if (extra.length) refuse(extra);
    const args = {state:body.state,questions:body.questions};
    for (const key of ['lang','facts']) if (key in body) args[key] = body[key];
    if (routes) args.model = body.model;
    return {jsonrpc:'2.0',id:1,method:'tools/call',params:{name:'decide_many',arguments:args}};
  }
  function invalidate() {
    generation++;
    if (!root) return;
    snippet = '';
    $('#requestCodeText').textContent = '';
    const copy = $('#copyRequestCode');
    copy.disabled = true;
    copy.textContent = t('Copy');
    copy.setAttribute('aria-label', t('Copy {snippet} code', {snippet: t(formats.find(([key]) => key === format)[1])}));
    clearTimeout(copyFeedbackTimer);
    $('#requestCodeNote').textContent = t('Generate an example from the current request before copying.');
    $('#requestCodeNote').className = 'muted';
  }
  function setFormat(value) {
    format = value;
    root.querySelectorAll('[data-request-format]').forEach(button => {
      const active = button.dataset.requestFormat === value;
      button.setAttribute('aria-selected',String(active)); button.tabIndex = active ? 0 : -1;
    });
    $('#requestCodePanel').setAttribute('aria-labelledby',`request-code-${value}`);
    invalidate();
  }
  function connectionChanged() {
    if (!root) return;
    const next = JSON.stringify([window.BasalUI.serveData?.settings,window.BasalUI.statusCache?.serving?.url,window.BasalUI.statusCache?.serving?.require_key,window.BasalUI.statusCache?.serving?.mcp,window.BasalUI.statusCache?.serving?.running,window.BasalUI.statusCache?.serving?.models]);
    if (next === connectionSignature) return;
    connectionSignature = next;
    $('#request-code-mcp').disabled = !mcpAvailable();
    $('#requestMcpNote').hidden = mcpAvailable();
    if (format === 'mcp' && !mcpAvailable()) setFormat('curl');
    invalidate();
  }
  function generate() {
    invalidate();
    try {
      const body = request();
      if (!window.BasalUI.serveData) throw new Error(t('API server settings are unavailable. Open API server and retry.'));
      const endpoint = window.BasalUI.connectionEndpoint();
      const key = window.BasalUI.statusCache?.serving ? window.BasalUI.statusCache.serving.require_key : window.BasalUI.serveData.settings.require_key;
      const auth = key ? ' -H "Authorization: Bearer $BASAL_API_KEY"' : '';
      let note = window.BasalUI.statusCache?.serving?.running ? t('Uses the running API server configuration.') : t('Start the API server before running this example.');
      if (format === 'mcp') {
        snippet = JSON.stringify(toolCall(body),null,2);
        note = window.BasalUI.statusCache.serving.mcp_models
          ? t('Send this tools/call through an initialized MCP client at {url}. list_models names the loaded models; model selects one.', {url:`${endpoint}/mcp`})
          : t('Send this tools/call through an initialized MCP client at {url}. The gateway selects the first loaded model.', {url:`${endpoint}/mcp`});
      } else if (format === 'python') {
        snippet = `${key ? 'import os\n' : ''}import httpx\n\nresponse = httpx.post(\n    ${JSON.stringify(endpoint + '/v1/systemone')},\n    json=${python(body,'    ')},${key ? '\n    headers={"Authorization": "Bearer " + os.environ["BASAL_API_KEY"]},' : ''}\n    timeout=120,\n)\nresponse.raise_for_status()\nprint(response.json())`;
      } else {
        const exported = format === 'openai' ? decisions(body) : body;
        snippet = `curl --fail-with-body ${shell(endpoint + (format === 'openai' ? '/v1/decisions' : '/v1/systemone'))} -H 'Content-Type: application/json'${auth} \\\n  --data-binary @- <<'BASAL_REQUEST'\n${JSON.stringify(exported,null,2)}\nBASAL_REQUEST`;
      }
      $('#requestCodeText').textContent = snippet;
      $('#requestCodeNote').textContent = note + (key ? ` ${t('Set BASAL_API_KEY to an API key before running this example.')}` : '');
      const copy = $('#copyRequestCode');
      copy.disabled = false;
      copy.setAttribute('aria-label', t('Copy {snippet} code', {snippet: t(formats.find(([key]) => key === format)[1])}));
    } catch (error) {
      $('#requestCodeNote').textContent = error.message;
      $('#requestCodeNote').className = 'error-box';
    }
  }
  function open() {
    if (!root) return;
    root.scrollIntoView({block:'start'});
    $('#requestCodeTitle').focus();
    generate();
  }
  document.addEventListener('DOMContentLoaded', () => {
    root = document.createElement('section'); root.id = 'requestCode'; root.className = 'card request-code';
    root.setAttribute('aria-labelledby','requestCodeTitle');
    root.innerHTML = `<div class="section-head"><div><h2 id="requestCodeTitle">${t('API examples')}</h2><p class="muted">${t('Export the current request without sending a Decision.')}</p></div></div><div class="tabs request-code-tabs" role="tablist" aria-label="${t('API example protocol')}">${formats.map(([key,label],index) => `<button type="button" role="tab" id="request-code-${key}" data-request-format="${key}" aria-controls="requestCodePanel" aria-selected="${index === 0}" tabindex="${index === 0 ? 0 : -1}">${esc(t(label))}</button>`).join('')}</div><div id="requestCodePanel" role="tabpanel" aria-labelledby="request-code-curl"><p id="requestCodeNote" class="muted" role="status"></p><div class="request-code-snippet"><div class="request-code-copy"><button type="button" id="copyRequestCode" class="outline-action" aria-label="${t('Copy {snippet} code', {snippet: t(formats[0][1])})}" disabled>${t('Copy')}</button></div><pre><code id="requestCodeText"></code></pre></div><p id="requestCodeCopyStatus" class="sr-only" role="status"></p></div><p id="requestMcpNote" class="muted">${t('Start the API server with MCP enabled to use this example.')} <a href="#api">${t('API server')} →</a></p>`;
    $('#playground .playground-shell').insertAdjacentElement('afterend',root);
    $('#requestCodeTitle').tabIndex = -1;
    $('#requestCodeCopyStatus').remove();
    const tabs = [...root.querySelectorAll('[data-request-format]')];
    tabs.forEach((button,index) => {
      button.onclick = () => { setFormat(button.dataset.requestFormat); generate(); };
      button.onkeydown = event => {
        if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key) || event.altKey || event.ctrlKey || event.metaKey) return;
        event.preventDefault();
        const enabled = tabs.filter(tab => !tab.disabled), current = enabled.indexOf(button);
        const next = event.key === 'Home' ? 0 : event.key === 'End' ? enabled.length - 1 : (current + (event.key === 'ArrowRight' ? 1 : -1) + enabled.length) % enabled.length;
        enabled[next].focus(); enabled[next].click();
      };
    });
    $('#generateRequestCode').onclick = generate;
    $('#copyRequestCode').onclick = async () => {
      if (!snippet) return;
      const requestedSnippet = snippet, requestedGeneration = generation;
      if (!await window.BasalUI.copyText(requestedSnippet,t('Code copied')) || generation !== requestedGeneration) return;
      const copy = $('#copyRequestCode');
      copy.textContent = t('Copied');
      clearTimeout(copyFeedbackTimer);
      copyFeedbackTimer = setTimeout(() => { copy.textContent = t('Copy'); }, 2000);
    };
    $('#requestJson').addEventListener('input',invalidate);
    connectionChanged(); invalidate();
  });
  return {invalidate,connectionChanged,open};
})();
