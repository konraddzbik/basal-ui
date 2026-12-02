
'use strict';
const $ = (s, root=document) => root.querySelector(s);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const externalUrl=value=>{try{const url=new URL(value);return ['http:','https:'].includes(url.protocol)?url.href:null;}catch{return null;}};
const gb = n => n == null ? '—' : `${(Number(n) / 1e9).toFixed(1)} GB`;
let modelData = [], hw = null, examples = [], pollTimer = null, loadedMedia = [], selectedMedia = [], mediaSelection = 0, statusSequence = 0;
let trafficData=null, trafficHistory=null, trafficError=null, trafficRecentError=null, memoryHistory=null, memoryHistoryError=null, trafficRange=['1h','24h','7d','30d','all'].includes(localStorage.getItem('basal-ui.dashboard-range'))?localStorage.getItem('basal-ui.dashboard-range'):'24h', refreshSeconds=[1,2,5,15,30].includes(Number(localStorage.getItem('basal-ui.dashboard-refresh')))?Number(localStorage.getItem('basal-ui.dashboard-refresh')):1, trafficGeneration=0, trafficInFlight=false, trafficPending=false, statusAvailable=false, statsAvailable=false, statusFailureNotified=false;
let memoryData=null,memoryError=null,memorySequence=0,memoryInFlight=false;
let sourceUrl=null, fetchInfo=null, replayLocked=false, fetchOperation=null, fetchGeneration=0, applyingFetch=false;
let serveData=null, serveHost='127.0.0.1', statusCache=null, connectTab='curl';
let selectedModel=localStorage.getItem('basal-ui.model')||'', previousDownloads=new Set(), rowsSignature='', playgroundSignature='';
function setSelectedMedia(value){selectedMedia=value;}
const mcpGroup=document.createElement('fieldset');
mcpGroup.className='mcp-settings';
 mcpGroup.innerHTML=`<legend>${t('MCP')}</legend><div class="mcp-setting"></div><p id="mcpAvailability" class="muted" role="status"></p><div class="mcp-hint"></div><div class="field"><span>${t('Endpoint')}</span><code id="mcpEndpoint"></code></div><div class="field" id="mcpClient"><span>${t('Client connection')}</span><pre><code id="connectMcp"></code></pre><div class="mcp-connect-hint"></div><button id="copyMcpConnect" class="btn ghost icon-button" type="button" data-variant="outline">${t('Copy snippet')}</button></div>`;
$('.serve-actions').before(mcpGroup);
const mcpSetting=$('#serveMcp').closest('label');
mcpGroup.querySelector('.mcp-setting').append(mcpSetting);
mcpSetting.querySelector('input').setAttribute('aria-describedby','mcpHint');
mcpGroup.querySelector('.mcp-hint').append($('#mcpHint'));
mcpGroup.querySelectorAll('.field')[1].querySelector('pre code').replaceWith($('#connectMcp'));
mcpGroup.querySelector('.mcp-connect-hint').append($('#mcpConnectHint'));
$('#connectTabs [data-connect="mcp"]').remove();
$('[data-connect-panel="mcp"]').remove();
let rankAvailable=false;
Object.assign(window.BasalUI, {api: (...args) => window.api(...args), esc, setChecked, confirmDialog, toast, $, gb, t, ts, tp});
Object.defineProperties(window.BasalUI, {
  modelData: {configurable: true, get: () => modelData},
  statusCache: {configurable: true, get: () => statusCache},
  serveData: {configurable: true, get: () => serveData, set: value => { serveData = value; }},
  hw: {configurable: true, get: () => hw},
  examples: {configurable: true, get: () => examples},
  selectedModel: {configurable: true, get: () => selectedModel},
  selectedMedia: {configurable: true, get: () => selectedMedia},
});
function httpFailure(status,message,code) {
  const hint={422:t('Invalid request: revise the input.'),503:code==='OVERLOADED'?t('Model is busy. Wait and retry.'):t('Service unavailable: if GPU memory is exhausted, shorten the input or unload another model before retrying manually.'),500:t('Internal server error: inspect model logs and request ID.')}[status];
  return `${status?`HTTP ${status}. `:''}${hint?hint+' ':''}${message}`;
}
async function api(path, options={}) {
  const response = await fetch(path, {headers:{'Content-Type':'application/json',...(options.headers||{})}, ...options});
  const text = await response.text(); let data;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!response.ok) {  // basal-ui: {"detail": msg}; basal-serve 422: {"error": msg, "detail": [{"msg"}]}
    const nested=data?.detail&&typeof data.detail==='object'&&!Array.isArray(data.detail)?data.detail:null;
    const detail = typeof data?.detail === 'string' ? data.detail : typeof nested?.detail === 'string' ? nested.detail : typeof nested?.message === 'string' ? nested.message : typeof nested?.error?.message === 'string' ? nested.error.message : typeof data?.error === 'string' ? data.error : Array.isArray(data?.detail) ? data.detail.map(d => d?.msg).filter(Boolean).join('; ') : null;
    const raw=detail||data?.error?.message||(typeof data==='string'?data:JSON.stringify(data,null,2))||response.statusText;
    const code=data?.code||nested?.code||nested?.error?.code||data?.error?.code;
    const params=data?.params??nested?.params??nested?.error?.params??data?.error?.params;
    const upstream=raw.match(/^Comparison server returned HTTP (\d+)$/);
    const message=code==='UNSUPPORTED_FOR_COMPARISON'?comparisonFailure(raw):code==='CONSENT_REQUIRED'?t('Consent is required to send requests to {host}',{host:raw.split(' ').at(-1)}):upstream?t('Comparison server returned HTTP {status}',{status:upstream[1]}):code?ts(t(raw),code,params):t(raw);
    const id=response.headers.get('x-request-id');
    const error=new Error(`${httpFailure(response.status,message,code)}${id?` [request ${id}]`:''}`); error.code=code; error.params=params; error.status=response.status; error.detail=raw; throw error;
  }
  return data;
}
function comparisonFailure(raw) {
  const prefix=raw.match(/^(.*: line \d+: )/), lead=prefix?.[1]||'', reason=raw.slice(lead.length);
  if(reason==='Comparison models do not support audio')return lead+t(reason);
  let match=reason.match(/^Comparison models do not support (.+)$/);
  if(match)return lead+t('Comparison models do not support {field}',{field:match[1]});
  match=reason.match(/^(.+) has (\d+) options; this Comparison model's limit is (\d+)$/);
  if(match)return lead+t('{field} has {count} options; this Comparison model’s limit is {limit}',{field:match[1],count:match[2],limit:match[3]});
  match=reason.match(/^Decisions servers cannot preserve (.+)$/);
  if(match)return lead+t('Decisions servers cannot preserve {field}',{field:match[1]});
  match=reason.match(/^Decisions servers require text descriptions in (.+)$/);
  if(match)return lead+t('Decisions servers require text descriptions in {field}',{field:match[1]});
  match=reason.match(/^(questions\..+\.instructions) must be text for a Decisions server$/);
  if(match)return lead+t('{field} must be text for a Decisions server',{field:match[1]});
  match=reason.match(/^(questions\..+\.criteria) must list (choices|score levels)$/);
  if(match)return lead+t('{field} must list choices or score levels',{field:match[1]});
  match=reason.match(/^(questions\..+) needs distinct text options for a Decisions server$/);
  if(match)return lead+t('{field} needs distinct text options for a Decisions server',{field:match[1]});
  match=reason.match(/^basal-run would discard (.+)$/);
  if(match)return lead+t('basal-run would discard {field}',{field:match[1]});
  return lead+t(reason);
}
function toast(message, type='success') {
  if(type==='error' && [...$('#toastStack').querySelectorAll('.toast.error')].some(node=>node.firstChild?.textContent===message))return;
  const node=document.createElement('div'); node.className=`toast ${type}`; node.textContent=message;
  if(type==='error') {
    const close=document.createElement('button'); close.type='button'; close.textContent='×'; close.setAttribute('aria-label',t('Dismiss')); close.onclick=()=>node.remove(); node.append(close);
  } else {
    node.tabIndex=0;
    let remaining=4000, started, timer=null, hovered=false, focused=false;
    const pause=()=>{if(timer!==null){clearTimeout(timer);remaining-=performance.now()-started;timer=null;}};
    const resume=()=>{if(!hovered&&!focused&&timer===null){started=performance.now();timer=setTimeout(()=>node.remove(),remaining);}};
    node.addEventListener('mouseenter',()=>{hovered=true;pause();});
    node.addEventListener('mouseleave',()=>{hovered=false;resume();});
    node.addEventListener('focusin',()=>{focused=true;pause();});
    node.addEventListener('focusout',e=>{focused=node.contains(e.relatedTarget);resume();});
    $('#toastStack').append(node); hovered=node.matches(':hover'); resume(); return;
  }
  $('#toastStack').append(node);
}
function confirmDialog({title,description,confirmLabel=t('Confirm'),destructive=false}) {
  return new Promise(resolve=>{
    const dialog=$('#confirmDialog'), accept=$('#confirmAccept'), cancel=$('#confirmCancel');
    $('#confirmTitle').textContent=title; $('#confirmDescription').textContent=description;
    accept.textContent=confirmLabel; accept.classList.toggle('destructive',destructive);
    dialog.showModal();
    const finish=value=>{dialog.close();accept.removeEventListener('click',yes);cancel.removeEventListener('click',no);dialog.removeEventListener('close',closed);resolve(value);};
    const yes=()=>finish(true),no=()=>finish(false),closed=()=>finish(false);
    accept.addEventListener('click',yes);cancel.addEventListener('click',no);dialog.addEventListener('close',closed);
  });
}
function textEntryDialog({title, value='', type='text', acceptLabel}) {
  const dialog=$('#textEntryDialog'), input=$('#textEntryValue');
  $('#textEntryTitle').textContent=title;
  $('#textEntryAccept').textContent=acceptLabel;
  input.type=type;
  input.value=value;
  dialog.returnValue='';
  return new Promise(resolve=>{
    dialog.addEventListener('close',()=>resolve(dialog.returnValue==='accept'?input.value:null),{once:true});
    dialog.showModal();
    input.select();
  });
}
function applyTheme(theme) {
  const value=['light','dark','system'].includes(theme)?theme:'system';
  document.documentElement.dataset.theme=value==='system'?(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'):value;
  document.documentElement.classList.toggle('dark',document.documentElement.dataset.theme==='dark');
  document.querySelectorAll('[data-theme-choice]').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.themeChoice===value)));
  localStorage.setItem('basal-ui.theme',value);
}
document.querySelectorAll('[data-theme-choice]').forEach(b=>b.onclick=()=>{applyTheme(b.dataset.themeChoice);const menu=b.closest('.appearance-controls details');if(menu){menu.open=false;menu.querySelector('summary').focus();}});
applyTheme(localStorage.getItem('basal-ui.theme')||'system');
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{if((localStorage.getItem('basal-ui.theme')||'system')==='system')applyTheme('system');});
document.addEventListener('click',e=>{const b=e.target.closest('[data-close]');if(b)$('#'+b.dataset.close).close();});
document.addEventListener('keydown',event=>{
  const menu=document.querySelector('.nav-tools[open],.appearance-controls details[open]');
  if(event.key==='Tab'&&!event.shiftKey&&event.target===menu?.querySelector('summary')){
    const first=menu.querySelector('.header-menu-panel button:not(:disabled)');
    if(first){event.preventDefault();first.focus();}
  }
});
document.addEventListener('keydown',e=>{
  if(document.querySelector('dialog[open]'))return;
  const typing=e.target.matches('input,textarea,select,[contenteditable=true]');
  if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!$('#playground').hidden){e.preventDefault();$('#sendButton').click();}
  else if(!typing&&e.key==='?'&&!e.ctrlKey&&!e.metaKey&&!e.altKey){e.preventDefault();$('#shortcutsDialog').showModal();}
  else if(e.altKey&&!e.ctrlKey&&!e.metaKey&&/^Digit[0-9]$/.test(e.code)){const target=document.querySelector(`.side-nav [data-shortcut="${e.code.slice(5)}"]`);if(target){e.preventDefault();showView(target.dataset.view,true);}}
});
document.addEventListener('click',event=>{if(recording && event.target.closest('#dt-run')){event.preventDefault();event.stopImmediatePropagation();$('#decisionCompare .dt-error').textContent=t('Finish recording before sending.');$('#decisionCompare .dt-error').hidden=false;}},true);
document.addEventListener('click',event=>{if(!event.target.closest('.replay-request'))replayIntent++;},true);
document.addEventListener('input',event=>{if(event.target.closest('#playground')){replayIntent++;if(recording && !event.target.closest('#recordAudio'))cancelRecording();}});
document.addEventListener('change',event=>{
  if(event.target.matches('input[type=checkbox]'))event.target.setAttribute('aria-checked',String(event.target.checked));
});
document.addEventListener('keydown',event=>{
  if(event.key==='Enter'&&event.target.matches('input[type=checkbox][role=switch]')) {
    event.preventDefault(); setChecked(event.target,!event.target.checked);
    event.target.dispatchEvent(new Event('change',{bubbles:true}));
  }
});
['overview','models','manager','playground','batch','inspect','api','history','logs'].forEach((view,index)=>{$(`.side-nav [data-view="${view}"]`).dataset.shortcut=String(index+1);});
$('.side-nav [data-view=backends]').dataset.shortcut='0';
$('#shortcutViews').innerHTML=[...document.querySelectorAll('.side-nav [data-shortcut]')]
  .sort((a,b)=>Number(a.dataset.shortcut)-Number(b.dataset.shortcut))
  .map(button=>`<p><kbd>Alt + ${button.dataset.shortcut}</kbd> ${esc(t(button.textContent.trim()))}</p>`).join('');
function setChecked(input, value) {
  input.checked=Boolean(value);
  if(input.getAttribute('role')==='switch')input.setAttribute('aria-checked',String(input.checked));
}
document.querySelectorAll('input.switch').forEach(input=>input.setAttribute('role','switch'));
document.querySelectorAll('input[type=checkbox][role=switch]').forEach(input=>input.setAttribute('aria-checked',String(input.checked)));
document.querySelectorAll('.icon-button').forEach(button=>{
  const icon=button.id==='logsToggle'
    ?'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 4h12v12H4zM7 8h6M7 11h6M7 14h3"/></svg>'
    :'<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="7" y="7" width="10" height="11" rx="1"/><path d="M4 13V3h10"/></svg>';
  button.className='outline-action button-icon icon-button';
  button.innerHTML=icon+`<span>${esc(button.textContent.trim())}</span>`;
});
function renderHardware(data) {
  hw = data;
  $('#deviceName').textContent = data.device_name || t('Unknown device');
  $('#platform').textContent = data.platform || '—';
  $('#hardwareBudget').textContent = gb(data.memory_bytes);
  $('#availableMemory').textContent = gb(data.available_bytes);
  $('#systemRam').textContent = gb(data.system_ram_bytes);
  $('#engines').innerHTML = (data.engines || []).map(x => `<span class="chip">${esc(x)}</span>`).join('') || `<span class="muted">${t('No engines detected')}</span>`;
}
function familyOrder(family) {
  return ({'basal-2.0':6,'basal-omni-1.1':5,'basal-omni-1.0':4,'basal-omni':3,'basal-1.5':2,'basal-1.0':1})[family] || 0;
}
function tierOrder(tier) { return ({pico:0,mini:1,'1.5B':2,'4.5B':3,max:4,ultra:5})[tier] ?? 9; }
let backendModelFilter=null, recommendationBackend='automatic', modelSequence=0, modelCatalogError='';
function renderModels(data) {
  modelData = data.models || [];
  const backendSelect=$('#recommendationBackend'), choices=data.recommendation_backends;
  const choicesSignature=JSON.stringify(choices);
  if(backendSelect.dataset.choices!==choicesSignature){backendSelect.dataset.choices=choicesSignature;backendSelect.innerHTML=choices.map(choice=>`<option value="${esc(choice.id)}">${esc(t(choice.name))}</option>`).join('');}
  backendSelect.value=recommendationBackend;
  $('#recommendationMethod').textContent=t(data.recommendation_note);
  renderModelLoader();
  renderAttachControl();
  renderDiskModels(); renderCalibrationModels(); renderInspectModels();
  document.dispatchEvent(new CustomEvent('app:models',{detail:modelData}));
  const suggestions = data.suggestions || [];
  renderSuggestions(suggestions);
  const slots = new Map(suggestions.map(s => [s.id, s.slot]));
  const older = $('#olderToggle').checked, runAvailabilityFilter = $('#modelRunAvailabilityFilter').value;
  const query=$('#modelSearch').value.trim().toLowerCase(), downloadFilter=$('#modelDownloadFilter').value,
    loadFilter=$('#modelLoadFilter').value, compatibilityFilter=$('#modelCompatibilityFilter').value, fitFilter=$('#modelFitFilter').value;
  const activeFilters=Boolean(query||downloadFilter||loadFilter||compatibilityFilter||fitFilter||older||runAvailabilityFilter!=='available');
  $('#clearModelFilters').disabled=!activeFilters;
  const list = modelData.filter(m => {
    const download=statusAvailable?statusCache?.downloads?.[m.repo]:null, downloading=statusAvailable?Boolean(download&&!download.error&&download.id===m.id):null;
    const runner=statusCache?.models?.find(x=>x.id===m.id), loaded=statusAvailable?Boolean(runner&&['ready','starting','downloading'].includes(runner.state)):null;
    const compatible=m.model_compatible;
    const runAvailable=Boolean(m.runnable||m.media_mode);
    return (!backendModelFilter||backendModelFilter.ids.has(m.id))
      && (older || !['basal-1.0','basal-1.5'].includes(m.family))
      && (runAvailabilityFilter==='any' || runAvailable===(runAvailabilityFilter==='available'))
      && (!query || [m.id,m.repo,m.family,m.tier,m.label].some(value=>String(value||'').toLowerCase().includes(query)))
      && (!downloadFilter || (downloadFilter==='downloaded'?m.downloaded:downloadFilter==='downloading'?downloading===true:m.downloaded===false&&downloading===false))
      && (!loadFilter || (loadFilter==='loaded'?loaded===true:loaded===false))
      && (!compatibilityFilter || (compatibilityFilter==='compatible'?compatible===true:compatible===false))
      && (!fitFilter || (m.fit||'unknown')===fitFilter);
  });
  list.sort((a,b) => familyOrder(b.family)-familyOrder(a.family) || tierOrder(a.tier)-tierOrder(b.tier) || a.port.localeCompare(b.port));
  const groups = new Map(); for (const m of list) { if (!groups.has(m.family)) groups.set(m.family, []); groups.get(m.family).push(m); }
  if (!list.length) { $('#modelsTable').innerHTML = `<div class="empty"><p>${t('No models match these filters.')}</p><button type="button" class="outline-action" data-clear-model-filters>${t('Clear filters')}</button></div>`; return; }
  let html = '';
  const tableHead=`<table class="model-variants"><colgroup><col style="width:20%"><col style="width:13%"><col style="width:9%"><col style="width:11%"><col style="width:8%"><col style="width:9%"><col style="width:30%"></colgroup><thead><tr><th>${t('Tier')}</th><th>${t('Format')}</th><th>${t('Size')}</th><th>${t('Est. memory')}</th><th>${t('Fit')}</th><th>${t('Fit now')}</th><th>${t('Action')}</th></tr></thead><tbody>`;
  for (const [family, rows] of groups) {
    html += `<section class="model-family-group"><div class="disk-group-heading"><h4>${esc(family)}</h4><span class="muted">${tp(rows.length,'{n} variant','{n} variants',{n:rows.length})}</span></div><div class="table-wrap">${tableHead}`;
    for (const m of rows) {
      const classes = `fit-${esc(m.fit || 'unknown')}`;
      const nowClasses = `fit-${esc(m.fit_now || 'unknown')}`;
      const reasonText = ts(m.reason, m.reason_code, m.reason_params);
      const reason = !m.runnable && m.reason ? `<span class="reason" title="${esc(reasonText)}">${esc(reasonText)}</span>` : '';
      const slot = slots.get(m.id);
      const mediaReasonText = ts(m.media_reason, m.media_reason_code, m.media_reason_params);
      const mediaReason = !m.media_mode && (m.media || []).length ? `<small class="muted">${esc(mediaReasonText || '')}</small>` : '';
      const downloadStatus=statusAvailable?statusCache?.downloads?.[m.repo]:null, loaded=statusAvailable?statusCache?.models?.find(x=>x.id===m.id):null;
      const downloadButton=downloadControl(m,downloadStatus);
      const actions=`${m.downloaded?diskActions(m,false):m.attached?'':downloadButton}${m.runnable&&(!m.attached||m.downloaded)?optionsButton(m.id,false,'save'):''}${m.attached?`<button type="button" class="remove-attached destructive" data-id="${esc(m.id)}">${t('Remove')}</button>`:statusAvailable&&!loaded&&m.downloaded?deleteButton(m.id):''}`;
      html += `<tr class="${m.runnable||m.media_mode?'':'not-runnable'}"><td class="model-tier"><span class="model-name">${esc(m.tier)}</span>${reason}${mediaReason}</td><td class="model-format">${esc(m.label)} ${m.attached?`<span class="chip">${t('Attached')}</span>`:''}${m.community?`<span class="chip">${t('community')}</span>`:''}${m.revision?`<span class="chip">${t('revision {revision}',{revision:esc(m.revision)})}</span>`:''}${m.downloaded?`<small class="model-downloaded muted">${t('On disk')}${m.downloaded_bytes==null?'':` · ${gb(m.downloaded_bytes)}`}</small>`:''}</td><td class="model-size">${gb(m.weights_bytes)}</td><td class="model-size">${gb(m.est_memory_bytes)}</td><td><span class="badge ${classes}">${esc(t(m.fit || 'unknown'))}</span></td><td><span class="badge ${nowClasses}">${esc(t(m.fit_now || 'unknown'))}</span></td><td><div class="model-actions"><button type="button" class="model-card-open" data-id="${esc(m.id)}" aria-label="${t('Model information')}">ⓘ</button>${actions}</div></td></tr>`;
    }
    html += '</tbody></table></div></section>';
  }
  $('#modelsTable').innerHTML = html;
}
const deleteButton=id=>`<button type="button" class="delete-model" data-id="${esc(id)}">${t('Delete')}</button>`;
// the model buttons of every list (Models, Model manager, the Overview's copy of a suggestion card), bound once
document.addEventListener('click',e=>{
  const b=e.target.closest('.download-model,.unload-model,.delete-model,.load-model');
  if(!b||b.disabled)return;
  const id=b.dataset.id;
  if(b.classList.contains('download-model'))act(async()=>{await api('/api/download',{method:'POST',body:JSON.stringify({id})});await refreshStatus();});
  else if(b.classList.contains('unload-model'))act(()=>unloadOne(id));
  else if(b.classList.contains('delete-model'))deleteModel(id);
  else act(()=>loadModel(id,b.dataset.media==='true',b.dataset.mode||null));
});
async function deleteModel(id) {
  const model=modelData.find(m=>m.id===id);
  if(!model||!await confirmDialog({title:t('Delete model from disk?'),description:t('{model} will be removed from disk.',{model:`${model.family} ${model.tier} (${model.label})`}),confirmLabel:t('Delete'),destructive:true}))return;
  await act(async()=>{await api('/api/models/delete',{method:'POST',body:JSON.stringify({id})});toast(t('Model deleted'));await loadModels();});
}
// "basal-2.0" / "basal-omni-1.0" written the way basal.si5.pl writes the family names
function familyMark(family) {
  const parts = String(family).match(/^basal-(omni-)?(.+)$/);
  if (!parts) return esc(family);
  return parts[1] ? `basal<span class="family-suffix">-omni</span><small>${esc(parts[2])}</small>` : `basal<span class="family-suffix">-${esc(parts[2])}</span>`;
}
const ARROW = '<svg class="icon" viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10h11m-4-4 4 4-4 4" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>';
function downloadControl(m, progress) {
  if(progress&&!progress.error)return `<button class="download-model" data-id="${esc(m.id)}" disabled>${t('Downloading…')}</button><small class="muted download-progress">${gb(progress.done_bytes)} / ${gb(progress.total_bytes)}</small>`;
  return `<button class="download-model" data-id="${esc(m.id)}">${t('Download')}</button>${progress?.error?`<span class="reason">${esc(progress.error)}</span>`:''}`;
}
function renderSuggestions(suggestions) {
  const browseAll = `<button type="button" class="dashboard-link suggestion-catalog-link">${t('Browse all models')} →</button>`;
  if (!suggestions.length) {
    $('#suggested').innerHTML = `<div class="empty">${t('Nothing fits the memory available now; free memory or use All models')}</div>${browseAll}`;
    return;
  }
  const models = new Map(modelData.map(m => [m.id, m]));
  $('#suggested').innerHTML = `<div class="suggestion-grid">${suggestions.map(s => {
    const m=models.get(s.id);if(!m)return '';
    const why=esc(ts(s.why,s.why_code,s.why_params)).replace(/(--[a-z][\w-]*(?: [a-z][\w.-]*)?)/g,'<code>$1</code>');
    const reasons=(s.reasons||[]).map(reason=>`<li>${esc(t(reason))}</li>`).join('');
    const loaded=statusCache?.models?.find(x=>x.id===m.id), chosenMode=recommendationBackend!=='automatic'||s.media?s.mode:null, mode=chosenMode?` data-mode="${esc(chosenMode)}"`:'';
    const media=s.media&&s.media_available!==false, estimate=s.est_memory_bytes;
    const fit=s.fit_now||s.fit;
    const load=m.downloaded&&!loaded&&(s.media?media:m.runnable||s.mode)?`<button type="button" class="load-model primary" data-id="${esc(m.id)}" data-media="${media}"${mode}>${t(media?'Load with media':'Load')}</button>`:'';
    const setup=s.media_available===false?`<p class="reason">${esc(ts(s.media_reason,s.media_reason_code,s.media_reason_params))}</p><a class="dashboard-link" href="#backends">${t('Install media add-on')} →</a>`:'';
    const action=`<div class="controls">${loaded?diskActions(m):!m.downloaded?downloadControl(m,statusCache?.downloads?.[m.repo]):load}${optionsButton(m.id,false,'save')}${m.downloaded&&!loaded?deleteButton(m.id):''}</div>`;
    return `<article class="suggestion-card${m.media.length?' omni':''}"><div class="eyebrow">${esc(t(s.slot.replace('_',' ')))}</div><h3>${familyMark(m.family)}</h3><button type="button" class="model-card-open" data-id="${esc(m.id)}" aria-label="${t('Model information')}">ⓘ</button><div class="suggestion-tier">${esc(m.tier)} · ${esc(m.label)}</div><div class="chips">${m.media.map(kind=>`<span class="chip media">${esc(mediaTitle([kind]))}</span>`).join('')}${s.mode?`<span class="chip">${esc(s.mode)}</span>`:''}</div><div><span class="suggestion-meta">${gb(m.weights_bytes)} → ${gb(estimate)} ${t('est. memory')}</span></div><div><span class="badge fit-${esc(fit||'unknown')}">${esc(t(fit||'unknown'))}</span></div><p class="why">${why}</p><ul class="suggestion-reasons">${reasons}</ul><p class="suggestion-estimate-note">${t('Memory fit is an estimate, not a reservation or an Inference test.')}</p>${setup}${m.downloaded?`<div class="suggestion-downloaded">✓ ${gb(m.downloaded_bytes)} ${t('downloaded')}</div>`:''}${action}</article>`;
  }).join('')}</div>${browseAll}`;
}
$('#suggested').addEventListener('click',event=>{if(event.target.closest('.suggestion-catalog-link')){selectModelsTab('all');$('#allModelsTab').focus();}});
document.addEventListener('click',e=>{const b=e.target.closest('.model-card-open');if(b)act(()=>openModelCard(b.dataset.id));});
async function openModelCard(id) {
  const c=await api(`/api/models/card?id=${encodeURIComponent(id)}`);
  const scheme=c.quantisation?.scheme, sameScheme=[c.port,c.label].some(x=>String(x||'').toLowerCase()===String(scheme||'').toLowerCase());
  // family, tier and format are the title; the quantisation only where it says more than the format
  const assessmentReason=ts(c.assessment?.reason,c.assessment?.reason_code,c.assessment?.reason_params);
  const facts=[['Quantisation',sameScheme?null:scheme],['Size',gb(c.size_bytes)],['Media',(c.media||[]).join(', ')||t('none')],['Mode',`${c.assessment?.mode||'—'} · ${c.assessment?.runnable?t('runnable'):assessmentReason||t('not runnable')}`],['Serving',c.quantisation?.engine],['Fit',c.assessment?.fit],['Fit now',c.assessment?.fit_now],['Estimated memory',gb(c.assessment?.est_memory_bytes)],['Downloaded',c.downloaded?t('yes'):t('no')],['Local directory',c.local_dir],['Cached revisions',(c.revisions||[]).join(', ')]];
  const entry=c.loaded, shipped=c.shipped_calibration;
  $('#modelCardTitle').textContent=[c.family,c.tier,c.label].filter(Boolean).join(' · ')||c.id;
  const repoUrl=externalUrl(c.url);
  $('#modelCardRepo').innerHTML=`${repoUrl?`<a href="${esc(repoUrl)}" target="_blank" rel="noopener">${esc(c.repo)}</a>`:esc(c.repo)} · ${esc(c.author||'')}${c.community?` <span class="chip">${t('community')}</span>`:''}${c.base_repo?` · ${t('base')} ${esc(c.base_repo)}${c.base_revision?` @ ${esc(c.base_revision)}`:''}`:''}`;
  const shown=facts.filter(([,v])=>v!=null&&v!==''&&v!=='—').map(([k,v])=>[k,k==='Fit'||k==='Fit now'?t(v):v]), wide=new Set(['Local directory','Cached revisions']);  // compact: facts this checkpoint does not have are left out; paths and hashes take a whole row
  $('#modelCardBody').innerHTML=`<dl class="model-card-facts">${shown.map(([k,v])=>`<dt${wide.has(k)?' class="wide"':''}>${esc(t(k))}</dt><dd${wide.has(k)?' class="wide"':''}>${esc(v)}</dd>`).join('')}</dl>${c.quantisation?.description?`<h3>${t('Quantisation')}</h3><p>${esc(c.quantisation.description)}</p>`:''}<h3>${t('Shipped calibration')}</h3>${shipped?.error?`<p class="reason">${esc(shipped.error)}</p>`:shipped?`${shipped.fitted_on&&typeof shipped.fitted_on==='object'?`<p>${t('Fitted on {date} · {decisions} decisions',{date:esc(shipped.fitted_on.data||'—'),decisions:esc(shipped.fitted_on.decisions??'—')})}</p>`:''}<div class="chips">${thresholdCell(shipped.thresholds)}</div>`:`<p class="muted">${t('None')}</p>`}<details><summary>${t('Prompt format')}</summary><pre>${esc(JSON.stringify(c.basal_json?.prompt_format??c.basal_json??null,null,2))}</pre></details>${entry?`<details><summary>${t('Loaded entry')}</summary><pre>${esc(JSON.stringify(Object.fromEntries(['mode','orders','prompt_format','layout','vllm_preset','certified','context'].filter(k=>entry[k]!=null).map(k=>[k,entry[k]])),null,2))}</pre></details>`:''}${c.readme?`<details><summary>${t('README')}</summary><pre>${esc(c.readme)}</pre></details>`:''}`;  // the long JSON / README blocks start collapsed
  $('#modelCardDialog').showModal();
  $('#modelCardBody').scrollTop=0;  // the dialog is reused: a new card starts at its top
}
function renderDiskModels() {
  const rows = modelData.filter(m => m.downloaded || m.attached), total = rows.reduce((sum,m) => sum + (m.attached?0:(Number(m.downloaded_bytes) || 0)),0);
  const groups=new Map();
  for(const model of rows){
    const type=model.attached?'Attached':model.family||'Other';
    if(!groups.has(type))groups.set(type,[]);
    groups.get(type).push(model);
  }
  $('#diskModels').innerHTML=rows.length?[...groups].sort(([a],[b])=>familyOrder(b)-familyOrder(a)||a.localeCompare(b)).map(([type,models])=>{
    const bytes=models.reduce((sum,m)=>sum+(Number(m.downloaded_bytes)||0),0);
    return `<section class="disk-group"><div class="disk-group-heading"><h4>${esc(t(type))}</h4><span class="muted">${tp(models.length,'{n} model','{n} models',{n:models.length})} · ${type==='Attached'?t('Linked weights: {size}',{size:gb(bytes)}):gb(bytes)}</span></div>${models.map(m => `<div class="disk-row"><div class="disk-info"><strong>${esc(m.tier)} · ${esc(m.label)}</strong>${m.attached?`<span>${esc(m.repo)}</span>`:''}${m.attached?`<span class="chip">${t('Attached')}</span>${m.uncalibrated?`<span class="badge fit-tight">${t('uncalibrated')}</span>`:''}`:''}${m.community?`<span class="chip">${t('community')}</span>`:''}<span class="muted">${m.attached?t('Linked weights: {size}',{size:gb(m.downloaded_bytes)}):gb(m.downloaded_bytes)}</span>${idleUnloadText(statusCache?.idle_unloads?.[m.id])}<button type="button" class="model-card-open" data-id="${esc(m.id)}" aria-label="${t('Model information')}">ⓘ</button></div><div class="disk-actions">${m.attached?`${m.downloaded?diskActions(m):`<span class="reason">${t('Model files are missing; remove and attach again.')}</span>`}<button type="button" class="remove-attached destructive" data-id="${esc(m.id)}">${t('Remove')}</button>`:diskActions(m)}</div></div>`).join('')}</section>`;  // the family is the group's heading
  }).join(''):`<div class="empty">${t('Nothing downloaded yet')}</div>`;
  const ordinary=rows.filter(m=>m.downloaded&&!m.attached);
  $('#diskTotal').textContent=t('Total: {size} in {models}',{size:gb(total),models:tp(ordinary.length,'{n} model','{n} models',{n:ordinary.length})})+(rows.some(m=>m.attached)?` · ${t('Shared base weights are not included.')}`:'');
  renderManagerSummary();
}
function idleUnloadText(reason){return reason?.code==='idle_unload'?`<span class="muted">${esc(idleUnloadMessage(reason))}</span>`:'';}
function idleUnloadMessage(reason){return tp(reason.minutes,'Unloaded after {n} idle minute at {time}','Unloaded after {n} idle minutes at {time}',{time:new Date(reason.at*1000).toLocaleString()});}
// Model manager: load (text or media, or with options) and unload the models on disk
function diskActions(m, details=true) {
  const loaded=statusCache?.models?.find(x=>x.id===m.id);
  if(loaded)return `<span class="chip">${esc(t(loaded.state==='ready'?'loaded':loaded.state))}${statusAvailable?'':` · ${t('stale')}`}</span><button type="button" class="unload-model outline-action" data-id="${esc(m.id)}">${t('Unload')}${statusAvailable?'':` · ${t('stale')}`}</button>`;
  if(!m.runnable&&!m.media_mode){const reason=ts(m.reason,m.reason_code,m.reason_params)||t('not runnable here');return `<span class="reason" title="${esc(reason)}">${esc(reason)}</span>`;}
  if(!statusAvailable)return `<span class="muted">${t('Model status unavailable')}</span>`;
  const media=m.media_mode?`<button type="button" class="load-model load-media-model" data-id="${esc(m.id)}" data-media="true" title="${esc(mediaTitle(m.media||[]))}">${t('Load with media')}</button>`:'';
  const noMediaText=ts(m.media_reason,m.media_reason_code,m.media_reason_params);
  const noMedia=!m.media_mode&&(m.media||[]).length?`<small class="muted">${esc(noMediaText||'')}</small>`:'';
  return `${m.runnable?`<button type="button" class="load-model primary" data-id="${esc(m.id)}">${t('Load')}</button>`:''}${media}${details?optionsButton(m.id,!m.runnable&&Boolean(m.media_mode))+noMedia:''}`;
}
function renderModelLoader() {
  const container=$('#modelLoaderModels'), inspecting=location.hash.slice(1).split('/')[0]==='inspect', rows=modelData.filter(model=>model.downloaded&&(!inspecting||inspectableModel(model)));
  const html=modelCatalogError?`<p class="error-box">${esc(modelCatalogError)}</p>`:!catalogData?`<p class="muted">${t('Loading models…')}</p>`:rows.length?rows.map(model=>{
    const ready=readyModels().some(entry=>entry.id===model.id);
    return `<article class="model-loader-row"><div><strong>${esc(model.id)}</strong><p class="muted">${esc(model.label)} · ${gb(model.downloaded_bytes)}${model.media.length?` · ${esc(mediaTitle(model.media))}`:''}</p></div><div class="controls">${diskActions(model)}${ready?`<button type="button" class="use-loaded-model" data-id="${esc(model.id)}">${t('Use')}</button>`:''}</div></article>`;
  }).join(''):`<p class="muted">${t(inspecting?'Download a bf16 model first':'Nothing downloaded yet')}</p>`;
  if(container.innerHTML!==html)container.innerHTML=html;
}
async function renderAttachControl() {
  const card=$('#attachCard');
  try{
    const data=await api('/api/attach');
    card.hidden=false;
    $('#attachUnavailable').hidden=data.available;
    $('#attachControls').hidden=!data.available;
    $('#attachBase').innerHTML=(data.bases||[]).map(base=>`<option value="${esc(base)}">${esc(base)}</option>`).join('');
  }catch{card.hidden=true;}
}
$('#openAttach').onclick=()=>$('#attachDialog').showModal();
$('#attachModel').onclick=()=>act(async()=>{
  const base=$('#attachBase').value;
  await api('/api/attach',{method:'POST',body:JSON.stringify({base,format:Number($('#attachFormat').value)})});
  $('#attachDialog').close();
  toast(t('Attach job started'));
  await refreshStatus();
});
$('#cancelAttach').onclick=()=>act(async()=>{await api('/api/attach',{method:'DELETE'});await refreshStatus();});
document.addEventListener('click',event=>{
  const button=event.target.closest('.remove-attached');
  if(!button)return;
  act(async()=>{
    const id=button.dataset.id;
    if(!await confirmDialog({title:t('Remove attached model?'),description:t('{model} will be removed. Shared base weights remain in the cache.',{model:id}),confirmLabel:t('Remove'),destructive:true}))return;
    const result=await api(`/api/attach/${encodeURIComponent(id)}`,{method:'DELETE'});
    if(result.cleanup_error){
      $('#attachRecovery').textContent=t('Cleanup was incomplete. Inspect the retained directory: {path}',{path:result.retained_path});
      $('#attachRecovery').hidden=false;
      showView('manager/library',true);$('#attachRecovery').scrollIntoView({block:'center'});
    }else toast(result.retained_directory?t('Record removed; unverified model directory was retained.'):t('Attached model removed'));
    await loadModels();
  });
});
$('#openModelLoader').onclick=()=>{$('#modelLoaderDialog').showModal();renderModelLoader();};
document.addEventListener('click',event=>{
  const button=event.target.closest('.use-loaded-model');if(!button)return;
  const id=button.dataset.id;if(!readyModels().some(model=>model.id===id))return;
  selectedModel=id;localStorage.setItem('basal-ui.model',id);renderPlaygroundModels(readyModels());$('#playgroundModel').dispatchEvent(new Event('change'));
  const view=location.hash.slice(1).split('/')[0], selector={batch:'#batchModel',inspect:'#inspectModel',manager:!$('#manager-benchmarks').hidden?'#benchmarkModel':!$('#manager-calibration').hidden?'#calibrationModel':null}[view];
  const select=selector?$(selector):null;
  if(select&&[...select.options].some(option=>option.value===id&&!option.disabled)){select.value=id;select.dispatchEvent(new Event('change',{bubbles:true}));}
  if(serveData)renderConnect();
  $('#modelLoaderDialog').close();
});
let audioSettingsVersion=0, audioSettingsRead=0, audioSettingsSaving=false;
$('#keepHistoryAudio').indeterminate=true;
function audioSettingsUnknown() {
  const input=$('#keepHistoryAudio');input.indeterminate=true;input.disabled=true;
  $('#historyAudioError').textContent=t('History audio setting is unknown. Reload the page to check it.');$('#historyAudioError').hidden=false;
}
function applyAudioSettings(settings) {
  if(typeof settings?.keep_history_audio!=='boolean' || !Number.isFinite(settings.history_audio_budget_bytes))return false;
  const input=$('#keepHistoryAudio');input.indeterminate=false;setChecked(input,settings.keep_history_audio);input.disabled=settings.history_audio_available===false;
  if(input.disabled){$('#historyAudioHelp').textContent=t('History audio retention is unavailable on this platform.');return true;}
  $('#historyAudioHelp').textContent=t('Audio only; images are not retained. Oldest clips expire when the {size} MiB budget is full, while History rows remain. Turning this off stops new retention but keeps existing audio. Clear History deletes retained audio.',{size:settings.history_audio_budget_bytes/1048576});
  return true;
}
async function loadSettings() {
  const version=audioSettingsVersion, read=++audioSettingsRead, eligible=!audioSettingsSaving;
  try {
    const settings = await api('/api/settings');
    $('#modelsDir').value = settings.models_dir;
    $('#defaultModelsDirHint').textContent = t('Default: {path}',{path:settings.default_models_dir});
    setChecked($('#checkUpdates'),settings.check_updates!==false);
    if(eligible && !audioSettingsSaving && version===audioSettingsVersion && read===audioSettingsRead){if(applyAudioSettings(settings))$('#historyAudioError').hidden=true;else audioSettingsUnknown();}
  } catch (e) { $('#modelsDirError').textContent = e.code==='history_audio_policy_unavailable'?'':e.message; if(eligible && !audioSettingsSaving && version===audioSettingsVersion && read===audioSettingsRead)audioSettingsUnknown(); }
}
async function refreshUpdates() {
  try {
    const d=await api('/api/updates'),parts=[];
    const releaseUrl=d.newer?externalUrl(d.url):null;
    if(d.newer)parts.push(`<div class="card"><button type="button" data-dismiss-update aria-label="${t('Dismiss')}">×</button><strong>${t('basal-ui {latest} is available — you have {installed}',{latest:esc(d.latest),installed:esc(d.installed)})}</strong> ${releaseUrl?`<a href="${esc(releaseUrl)}" target="_blank" rel="noopener">${t('Release notes')}</a>`:''}</div>`);
    const engine=d.engine||{},engineUrl=engine.newer?externalUrl(engine.url):null;
    if(engine.newer)parts.push(`<div class="card"><button type="button" data-dismiss-update aria-label="${t('Dismiss')}">×</button><strong>${engine.latest_supported?t('basal engine {latest} is available — you have {installed}',{latest:esc(engine.latest),installed:esc(engine.version)}):t('basal engine {latest} is released; this basal-ui supports {supported}',{latest:esc(engine.latest),supported:esc(engine.supported)})}</strong> ${engineUrl?`<a href="${esc(engineUrl)}" target="_blank" rel="noopener">${t('Release notes')}</a>`:''}</div>`);
    const badge=$('#engineBadge');
    badge.hidden=!engine.experimental;
    if(engine.experimental){badge.textContent=t('experimental engine {version}',{version:`${engine.version}${engine.commit?'@'+engine.commit.slice(0,7):''}`});badge.title=t('basal-ui supports engine {supported}',{supported:engine.supported});}
    if(d.new_models?.length)parts.push(`<div class="card"><button type="button" data-dismiss-update aria-label="${t('Dismiss')}">×</button><strong>${tp(d.new_models.length,'{n} new model','{n} new models',{n:d.new_models.length})} ${t('in the catalog')}</strong> <button type="button" id="showNewModels">${t('View models')}</button></div>`);
    $('#updatesBanner').innerHTML=parts.join('');
    const b=$('#showNewModels');if(b)b.onclick=()=>act(async()=>{await api('/api/updates/seen',{method:'POST'});await refreshUpdates();showView('models',true);selectModelsTab('all');});
  } catch {}
}
$('#keepHistoryAudio').onchange=async()=>{
  const input=$('#keepHistoryAudio'), desired=input.checked, version=++audioSettingsVersion;audioSettingsRead++;audioSettingsSaving=true;input.disabled=true;$('#historyAudioError').hidden=true;
  try {
    const settings=await api('/api/settings',{method:'PUT',body:JSON.stringify({keep_history_audio:desired})});
    if(version!==audioSettingsVersion)return;
    audioSettingsSaving=false;
    if(!applyAudioSettings({...settings,keep_history_audio:desired})){audioSettingsUnknown();return;}
    toast(t('Settings saved'));
  } catch {
    try {
      const settings=await api('/api/settings');
      if(version!==audioSettingsVersion)return;
      audioSettingsSaving=false;
      if(!applyAudioSettings(settings)){audioSettingsUnknown();return;}
      $('#historyAudioError').textContent=t('The save response failed. The current History audio setting has been reloaded.');$('#historyAudioError').hidden=false;
    } catch {
      if(version!==audioSettingsVersion)return;
      audioSettingsSaving=false;audioSettingsUnknown();
    }
  }
};
$('#checkUpdates').onchange=()=>act(async()=>{await api('/api/settings',{method:'PUT',body:JSON.stringify({check_updates:$('#checkUpdates').checked})});refreshUpdates();});
async function saveModelsDir(value) {
  $('#modelsDirError').textContent = '';
  try {
    await api('/api/settings', {method:'PUT', body:JSON.stringify({models_dir:value})});
    await Promise.all([loadSettings(),loadModels()]); toast(t('Models directory saved'));
  } catch (e) { $('#modelsDirError').textContent = e.message; toast(e.message,'error'); }
}
async function loadModels(refresh=false) {
  const sequence=++modelSequence, backend=recommendationBackend, params=new URLSearchParams({backend});
  if(refresh)params.set('refresh','1');
  $('#modelsTable').innerHTML='<div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div>';
  $('#suggested').innerHTML=`<div class="empty">${t('Loading suggestions…')}</div>`;
  try {const data=await api(`/api/models?${params}`);if(sequence===modelSequence){modelCatalogError='';renderModels(data);}}
  catch(e){if(sequence!==modelSequence)return;modelCatalogError=e.message;$('#modelsTable').innerHTML=`<div class="error-box">${esc(e.message)}</div>`;$('#suggested').innerHTML=`<div class="error-box">${esc(e.message)}</div>`;renderModelLoader();toast(e.message,'error');}
}
async function loadModel(id, media=false, mode=null) {
  if(mode)return openLoadOptions(id,media,'load',mode);
  try { await api('/api/load', {method:'POST', body:JSON.stringify({id,...(media?{media:true}:{})})}); toast(t('Model load started')); await refreshStatus(); }
  catch (e) { showStatusError(e.message); await refreshStatus(); }
}
function showStatusError(text) { if(text)toast(text,'error'); }
function mediaTitle(kinds) { return kinds.map(kind => kind === 'image' ? t('images') : kind === 'audio' ? t('audio') : kind).join(` ${t('and')} `); }
function clearSelectedMedia() {
  cancelRecording();
  mediaSelection++;
  clearElementQuestions();
  selectedMedia.forEach(item => URL.revokeObjectURL(item.url));
  selectedMedia = [];
  $('#mediaInput').value = '';
  renderSelectedMedia(); syncRequest();
}
const fileSize = n => n < 1024 * 1024 ? `${Math.max(1, Math.round(n / 1024))} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`;
function renderSelectedMedia() {
  $('#mediaItems').innerHTML = selectedMedia.map((item,index) => `<div class="media-item">${item.kind === 'image'
    ? `<button type="button" class="media-preview" data-preview="${index}" title="${t('Open preview')}"><img src="${esc(item.url)}" alt="${esc(item.file.name)}"></button>`
    : `<audio class="media-audio" controls preload="metadata" src="${esc(item.url)}"></audio>`}${item.kind==='image'?`<button type="button" class="mark-elements" data-mark="${index}"${selectedMedia.some((m,i)=>i!==index&&m.elements)?' hidden':''} title="${selectedMedia.some((m,i)=>i!==index&&m.elements)?t('Only one image can have marked elements at a time'):t('Mark elements')}">${t('Mark elements')}</button>`:''}<div class="media-meta"><span><span class="media-name" title="${esc(item.file.name)}">${esc(item.file.name)}</span><small data-dims="${index}">${fileSize(item.file.size)}</small></span><button type="button" data-rename="${index}">${t('Rename')}</button><button type="button" data-remove="${index}" aria-label="${t('Remove {name}',{name:esc(item.file.name)})}">${t('Remove')}</button></div></div>`).join('');
  $('#mediaItems').querySelectorAll('[data-rename]').forEach(button=>button.onclick=async()=>{const item=selectedMedia[Number(button.dataset.rename)];const name=await textEntryDialog({title:t('File name'),value:item.file.name,acceptLabel:t('Rename')});if(name?.trim()&&selectedMedia.includes(item)){cancelRecording();item.file=new File([item.file],name.trim(),{type:item.file.type});renderSelectedMedia();syncRequest();}});
  $('#mediaItems').querySelectorAll('[data-mark]').forEach(button=>button.addEventListener('click',()=>openElementsEditor(Number(button.dataset.mark))));
  $('#mediaItems').querySelectorAll('[data-remove]').forEach(button => button.addEventListener('click', () => {
    cancelRecording();
    const item=selectedMedia[Number(button.dataset.remove)];
    if(item.elements)removeElementQuestion(item);
    URL.revokeObjectURL(item.url);
    selectedMedia.splice(Number(button.dataset.remove),1);
    syncElementIndices();
    renderSelectedMedia(); syncRequest();
  }));
  $('#mediaItems').querySelectorAll('[data-preview]').forEach(button => {
    const item = selectedMedia[Number(button.dataset.preview)], img = button.querySelector('img');
    const showDims = () => { item.dims = `${img.naturalWidth}×${img.naturalHeight} · ${fileSize(item.file.size)}`; $(`[data-dims="${button.dataset.preview}"]`).textContent = item.dims; };
    if (img.complete && img.naturalWidth) showDims(); else img.addEventListener('load', showDims, {once:true});
    button.addEventListener('click', () => {
      $('#mediaLightboxImage').src = item.url; $('#mediaLightboxImage').alt = item.file.name;
      $('#mediaLightboxName').textContent = item.file.name; $('#mediaLightboxSize').textContent = item.dims || fileSize(item.file.size);
      $('#mediaLightbox').showModal();
    });
  });
  $('#mediaOptions').hidden = !selectedMedia.some(item => item.kind === 'image');
  $('#mediaField').hidden = !loadedMedia.length && !selectedMedia.length;  // media of a loaded example stays visible
  $('#mediaInput').disabled = !loadedMedia.length;
  updateMediaEvidence();
}
function showMediaError(message='') {
  $('#mediaError').textContent = message;
  $('#mediaError').hidden = !message;
}
async function selectMedia(files, append=false) {
  if(!append)cancelRecording();
  const selection = ++mediaSelection;
  showMediaError();
  if (files.length + (append ? selectedMedia.length : 0) > 8) { showMediaError(t('at most 8 media items')); return; }
  const supported = new Set(loadedMedia);
  for (const file of files) {
    if (file.size > 20 * 1024 * 1024) { showMediaError(t('{name} is over 20 MiB',{name:file.name})); return; }
    const kind = file.type.startsWith('image/') ? 'image' : file.type.startsWith('audio/') ? 'audio' : null;
    if (!kind) { showMediaError(t('{name} must be an image or audio file',{name:file.name})); return; }
    if (!supported.has(kind)) { showMediaError(t('This model does not support {kind}',{kind})); return; }
  }
  const readFile = file => new Promise((resolve,reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({file,kind:file.type.startsWith('image/')?'image':'audio',data:String(reader.result).split(',')[1]});
    reader.onerror = () => reject(new Error(t('Could not read {name}',{name:file.name})));
    reader.readAsDataURL(file);
  });
  try {
    const filesData = await Promise.all(files.map(readFile));
    if (selection !== mediaSelection) return;
    if(!append){clearElementQuestions();selectedMedia.forEach(item => URL.revokeObjectURL(item.url));}
    const additions=filesData.map(item => ({...item,url:URL.createObjectURL(item.file)}));
    selectedMedia = append ? [...selectedMedia,...additions] : additions;
    renderSelectedMedia(); syncRequest(); return true;
  } catch (error) { if (selection === mediaSelection) showMediaError(error.message); }
}
// One capture owns its permission, tracks, recorder and decode; replacement invalidates all callbacks.
let recording=null;
$('#recordAudio').textContent=t('Record');
function recordingUI(message='') {
  $('#recordAudio').textContent=t(recording?(recording.phase==='pending'?'Cancel microphone request':recording.phase==='recording'?'Stop recording':'Cancel recording'):'Record');
  $('#recordStatus').textContent=message?t(message):'';
  $('#sendButton').disabled=Boolean(recording);
  const active=recording?.phase==='recording';
  for(const id of ['#recordTimer','#recordLevel','#recordLevelLabel'])$(id).hidden=!active;
}
function releaseCapture(session) {
  clearInterval(session.timer);cancelAnimationFrame(session.frame);
  session.stream?.getTracks().forEach(track=>track.stop());
  session.source?.disconnect();session.analyser?.disconnect();
  if(session.context && session.context.state!=='closed')session.context.close().catch(()=>{});
  if(session.decodeContext && session.decodeContext.state!=='closed')session.decodeContext.close().catch(()=>{});
}
function cancelRecording() {
  const session=recording;if(!session)return;
  recording=null;session.cancelled=true;mediaSelection++;
  if(session.recorder){session.recorder.ondataavailable=null;session.recorder.onstop=null;session.recorder.onerror=null;if(session.recorder.state!=='inactive')session.recorder.stop();}
  releaseCapture(session);recordingUI();
}
function recordingError(error) {
  return t(({NotAllowedError:'Microphone permission was denied. Allow microphone access in your browser settings and try again.',SecurityError:'Microphone access was blocked. Check your browser permissions.',NotFoundError:'No microphone was found. Connect one and try again.',NotReadableError:'The microphone is unavailable. Close other apps using it and try again.',OverconstrainedError:'The microphone cannot meet the recording requirements.',AbortError:'Microphone access was interrupted. Try again.'})[error?.name]||'Recording failed. Check your microphone and try again.');
}
function wavFile(buffer) {
  const samples=buffer.getChannelData(0), bytes=44+samples.length*2;
  if(!samples.length || bytes>20*1024*1024 || samples.length>16000*30)throw new Error('limit');
  const out=new ArrayBuffer(bytes),view=new DataView(out),write=(offset,text)=>[...text].forEach((c,i)=>view.setUint8(offset+i,c.charCodeAt(0)));
  write(0,'RIFF');view.setUint32(4,bytes-8,true);write(8,'WAVE');write(12,'fmt ');view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,1,true);view.setUint32(24,16000,true);view.setUint32(28,32000,true);view.setUint16(32,2,true);view.setUint16(34,16,true);write(36,'data');view.setUint32(40,bytes-44,true);
  samples.forEach((sample,i)=>{const v=Math.max(-1,Math.min(1,sample));view.setInt16(44+i*2,v<0?v*32768:v*32767,true);});
  return new File([out],`recording-${Date.now()}.wav`,{type:'audio/wav'});
}
async function finishRecording(session) {
  if(recording!==session || session.phase!=='recording')return;
  session.phase='preparing';recordingUI('Preparing audio…');
  // Stop the recorder and microphone before decoding; no microphone audio reaches the speakers.
  session.recorder.stop();releaseCapture(session);
}
async function startRecording() {
  if(recording){if(recording.phase==='recording')finishRecording(recording);else cancelRecording();return;}
  const model=readyModels().find(m=>m.id===selectedModel);
  if(!model || !(model.media||[]).includes('audio')){showMediaError(t('This model does not support {kind}',{kind:'audio'}));return;}
  if(!window.isSecureContext){showMediaError(t('Microphone recording requires HTTPS or a loopback address.'));return;}
  if(!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !window.AudioContext || !window.OfflineAudioContext){showMediaError(t('This browser does not support microphone recording.'));return;}
  showMediaError();const session={model:selectedModel,generation:model.generation,mediaGeneration:mediaSelection,phase:'pending',chunks:[]};recording=session;recordingUI('Waiting for microphone permission…');
  try {
    const stream=await navigator.mediaDevices.getUserMedia({audio:true});
    if(recording!==session){stream.getTracks().forEach(track=>track.stop());return;}
    session.stream=stream;stream.getAudioTracks().forEach(track=>track.addEventListener('ended',()=>{if(recording===session && session.phase==='recording'){cancelRecording();showMediaError(t('Microphone access was interrupted. Try again.'));}}));session.context=new AudioContext();session.source=session.context.createMediaStreamSource(stream);session.analyser=session.context.createAnalyser();session.source.connect(session.analyser);
    session.recorder=new MediaRecorder(stream);session.bytes=0;session.recorder.ondataavailable=e=>{if(recording!==session||session.failed||!e.data.size)return;session.bytes+=e.data.size;if(session.bytes>20*1024*1024){cancelRecording();showMediaError(t('Recording is empty or exceeds the 30-second or 20 MiB limit.'));return;}session.chunks.push(e.data);};
    session.recorder.onerror=()=>{session.failed=true;if(recording===session){recording=null;recordingUI();showMediaError(t('Recording failed. Check your microphone and try again.'));}releaseCapture(session);};
    session.recorder.onstop=async()=>{
      session.recorder.ondataavailable=null;session.recorder.onstop=null;session.recorder.onerror=null;
      if(session.failed){releaseCapture(session);return;}
      if(recording!==session){releaseCapture(session);return;}
      try{
        const blob=new Blob(session.chunks,{type:session.recorder.mimeType});if(!blob.size)throw new Error('empty');
        const context=new AudioContext();session.decodeContext=context;let decoded;
        try{decoded=await context.decodeAudioData(await blob.arrayBuffer());}finally{if(context.state!=='closed')await context.close();session.decodeContext=null;}
        if(recording!==session||mediaSelection!==session.mediaGeneration)return;
        if(decoded.duration>30 || !decoded.length)throw new Error('limit');
        const length=Math.ceil(decoded.duration*16000),offline=new OfflineAudioContext(1,length,16000),source=offline.createBufferSource();source.buffer=decoded;source.connect(offline.destination);source.start();
        const rendered=await offline.startRendering();if(recording!==session||mediaSelection!==session.mediaGeneration)return;
        const file=wavFile(rendered);const added=await selectMedia([file],true);
        if(recording!==session)return;
        recording=null;recordingUI(added?'Recording added.':'');
      }catch(e){if(recording===session){recording=null;recordingUI();showMediaError(e.message==='limit'?t('Recording is empty or exceeds the 30-second or 20 MiB limit.'):t('Could not prepare the recording. Try again.'));}}
    };
    session.recorder.start();session.phase='recording';session.start=performance.now();recordingUI('Recording started.');
    const data=new Uint8Array(session.analyser.fftSize);
    const level=()=>{if(recording!==session||session.phase!=='recording')return;session.analyser.getByteTimeDomainData(data);let sum=0;for(const n of data)sum+=((n-128)/128)**2;$('#recordLevel').value=Math.min(1,Math.sqrt(sum/data.length)*4);session.frame=requestAnimationFrame(level);};level();
    const tick=()=>{const remaining=Math.max(0,29-(performance.now()-session.start)/1000);$('#recordTimer').textContent=t('{seconds} seconds remaining',{seconds:Math.ceil(remaining)});if(remaining<=5&&!session.warned){session.warned=true;$('#recordStatus').textContent=t('Recording will stop in 5 seconds.');}if(remaining<=0)finishRecording(session);};tick();session.timer=setInterval(tick,100);
  }catch(error){if(recording===session){cancelRecording();showMediaError(recordingError(error));}}
}
$('#recordAudio').addEventListener('click',startRecording);
document.addEventListener('keydown',event=>{if(event.key==='Escape' && recording){event.preventDefault();if(recording.phase==='recording')finishRecording(recording);else cancelRecording();}});
document.addEventListener('keydown',event=>{
  const menu=document.querySelector('.nav-tools[open],.appearance-controls details[open]');
  if(event.key==='Escape'&&menu?.contains(event.target)&&!event.defaultPrevented&&!document.querySelector('dialog[open]')){
    event.preventDefault();menu.open=false;menu.querySelector('summary').focus();
  }
});

function renderDashboard() {
  window.updateDashboard({traffic:trafficData,history:trafficHistory,memoryHistory,memoryHistoryError,range:trafficRange,refreshSeconds,stats:statsAvailable?statsData:null,status:statusAvailable?statusCache:null,error:trafficError,recentError:trafficRecentError,memory:memoryData,memoryError});
}
async function refreshMemory() {
  if ($('#dashboard').hidden || memoryInFlight) return;
  memoryInFlight=true;
  const sequence=++memorySequence;
  try {
    const data=await api('/api/memory/live');
    if(sequence===memorySequence&&!$('#dashboard').hidden){memoryData=data;memoryError=null;renderDashboard();}
  } catch(error) {
    if(sequence===memorySequence&&!$('#dashboard').hidden){memoryData=null;memoryError=error.message;renderDashboard();}
  } finally {
    memoryInFlight=false;
  }
}

async function refreshTraffic() {
  if ($('#dashboard').hidden) return;
  if (trafficInFlight) { trafficPending=true; return; }
  trafficInFlight=true; trafficPending=false;
  const sequence=++trafficGeneration, range=trafficRange;
  try {
    const [recent,history,memory]=await Promise.allSettled([api('/api/traffic?minutes=15'),api(`/api/traffic/history?range=${range}`),api(`/api/memory/history?range=${range}`)]);
    if(sequence===trafficGeneration&&range===trafficRange&&!$('#dashboard').hidden){
      trafficRecentError=recent.status==='rejected'?recent.reason.message:null;
      trafficError=history.status==='rejected'?history.reason.message:null;
      memoryHistoryError=memory.status==='rejected'?memory.reason.message:null;
      if(recent.status==='fulfilled')trafficData=recent.value;
      if(history.status==='fulfilled')trafficHistory=history.value;
      if(memory.status==='fulfilled')memoryHistory=memory.value;
      renderDashboard();
    }
  } finally {
    trafficInFlight=false;
    if(trafficPending&&!$('#dashboard').hidden)refreshTraffic();
  }
}
document.addEventListener('dashboard:range',event=>{
  if(!['1h','24h','7d','30d','all'].includes(event.detail?.range))return;
  if(trafficRange!==event.detail.range){trafficRange=event.detail.range;localStorage.setItem('basal-ui.dashboard-range',trafficRange);trafficGeneration++;trafficPending=true;trafficHistory=null;memoryHistory=null;trafficError=null;memoryHistoryError=null;renderDashboard();}
  refreshTraffic();
});
document.addEventListener('dashboard:refresh',event=>{
  if(![1,2,5,15,30].includes(event.detail?.seconds))return;
  refreshSeconds=event.detail.seconds;localStorage.setItem('basal-ui.dashboard-refresh',String(refreshSeconds));
  scheduleStatusPoll();
  renderDashboard();
});
function statusPollDelay() {
  if(!$('#dashboard').hidden)return refreshSeconds*1000;
  if(!$('#manager').hidden)return 1000;
  const status=statusCache||{}, models=status.models||[];
  const busy=models.some(model=>['starting','downloading'].includes(model.state));
  const active=busy||Object.keys(status.downloads||{}).length>0||Object.values(status.jobs||{}).some(job=>job.running)||models.some(answering);
  return active?1000:5000;
}
function scheduleStatusPoll() {
  clearTimeout(pollTimer);
  pollTimer=setTimeout(refreshStatus,statusPollDelay());
}
let statusRefresh=null;
async function refreshStatus() {
  if(statusRefresh){await statusRefresh;return refreshStatus();}
  const sequence = ++statusSequence;
  const request=(async()=>{
    try {
      const status = await api('/api/status');
      if (sequence === statusSequence) { statusFailureNotified=false; renderStatus(status); if (serveData) renderServeStatus(status); if(!$('#dashboard').hidden)refreshTraffic(); }
    } catch(e) {
      if (sequence === statusSequence) { if(statusAvailable){statusAvailable=false;rerenderFilters();renderDiskModels();renderModelLoader();} $('#footerState').textContent=t('Unavailable'); $('#footerDot').className='status-dot error'; if(!statusFailureNotified){showStatusError(e.message);statusFailureNotified=true;} trafficError=e.message; trafficData=null; trafficGeneration++; trafficPending=false; renderDashboard(); if(!$('#dashboard').hidden)refreshTraffic(); scheduleStatusPoll(); }
    }
  })();
  statusRefresh=request;
  try{await request;}finally{if(statusRefresh===request)statusRefresh=null;}
  if (!$('#dashboard').hidden) refreshMemory();
}
async function loadExamples() {
  try {
    examples=await api('/api/examples');

    renderRequestPresets();
  } catch { examples=[];renderRequestPresets(); }
}
// Engine question sets are added to the current request, including in Edit JSON mode.
$('#examples').insertAdjacentHTML('afterend', `<details id="questionSets"><summary>${t('Insert question set')}</summary><div class="controls"><label>${t('Question set')} <select id="questionSet" disabled></select></label><label>${t('Language')} <select id="questionSetLang" disabled><option value="auto">${t('Auto')}</option><option value="pl">${t('Polish')}</option><option value="en">${t('English')}</option></select></label><label>${t('Max error (optional)')} <input id="questionSetError" type="number" disabled min="0" max="1" step="any"></label><button type="button" id="insertQuestionSet" disabled>${t('Insert questions')}</button></div><p id="questionSetHint" class="muted" role="status">${t('Loading question sets…')}</p></details>`);
async function loadQuestionSets() {
  try {
    const sets=await api('/api/question-sets');
    $('#questionSet').innerHTML=sets.map(set=>`<option value="${esc(set.name)}">${esc(set.name)} (${set.question_count})</option>`).join('');
    for(const selector of ['#questionSet','#questionSetLang','#questionSetError','#insertQuestionSet'])$(selector).disabled=!sets.length;
    $('#questionSetHint').textContent=sets.length?'':t('No question sets are available.');
  } catch { $('#questionSetHint').textContent=t('Question sets are unavailable in this Engine.'); }
}
$('#insertQuestionSet').onclick=()=>act(async()=>{
  const jsonMode=$('#editJsonToggle').checked;
  const request=jsonMode?JSON.parse($('#requestJson').value):buildRequest();
  if(!request||typeof request!=='object'||Array.isArray(request)||!request.questions||typeof request.questions!=='object'||Array.isArray(request.questions))throw new Error(t('Request must contain a questions object.'));
  const field=$('#questionSetError');if(!field.checkValidity()){field.reportValidity();return;}
  const state=typeof request.state==='string'?request.state:JSON.stringify(request.state??'');
  const questions=await api(`/api/question-sets/${encodeURIComponent($('#questionSet').value)}`,{method:'POST',body:JSON.stringify({lang:$('#questionSetLang').value,state,max_error:field.value===''?null:Number(field.value)})});
  if(jsonMode!==$('#editJsonToggle').checked||JSON.stringify(request)!==JSON.stringify(jsonMode?JSON.parse($('#requestJson').value):buildRequest()))throw new Error(t('Request changed while loading questions. Try again.'));
  const names=new Set(Object.keys(request.questions));
  for(const [base,q] of Object.entries(questions)){
    let name=base;for(let i=2;names.has(name);i++)name=`${base}_${i}`;names.add(name);
    if(jsonMode)request.questions[name]=q;else addQuestion(name,q);
  }
  if(jsonMode){$('#requestJson').value=JSON.stringify(request,null,2);window.RequestCode.invalidate();}else syncRequest();
});
loadQuestionSets();
// Question builder: one card per question, a type-specific fieldset; fields the builder does not own stay on the card
// (card._extra) and are merged back, so Edit JSON → builder → JSON keeps them.
const QUESTION_TYPES=['choice','noul','score','multi','act','tool','classify','verify','compress','extract','rank'];
const EVIDENCE_TYPES=['choice','noul','score','act','tool'], MAX_ERROR_TYPES=['choice','noul','score','act','tool','classify','verify','extract'];
const SHARED_QUESTION_FIELDS=['coverage','ask_if','depends_on'];
const TASK_TYPES=['classify','verify','compress','extract'], TOOL_EXTRAS=['answer_directly','ask_user','none'];
const SET_KEYS=['objective','threshold','min','max','fallback','fallback_threshold','exclusive'];
let presetData={load:{},request:{}},presetTarget='load',presetGeneration=0;
async function loadPresets(current=()=>true) {const generation=++presetGeneration;try{const data=await api('/api/presets');if(generation!==presetGeneration||!current())return;presetData=data;renderRequestPresets();renderLoadPresets();}catch{}}
function renderRequestPresets() {
  const select=$('#examples'), current=select.value;
  const saved=Object.keys(presetData.request||{});
  const mediaSuffix=e=>{const kinds=[...new Set((e.request?.media||[]).map(m=>m.type))];return kinds.length?` · ${esc(mediaTitle(kinds))}`:'';};
  select.innerHTML=`<option value="">${t('Load an example…')}</option>`+examples.map((e,i)=>`<option value="${i}">${esc(e.file||e.id||t('Example {number}',{number:i+1}))}${e.file&&e.id?` / ${esc(e.id)}`:''}${mediaSuffix(e)}</option>`).join('')+`<optgroup label="${t('Saved requests')}">${saved.map(n=>`<option value="preset:${esc(n)}">${esc(n)}</option>`).join('')}</optgroup>`;
  if(current&&[...select.options].some(o=>o.value===current))select.value=current;
}
function renderLoadPresets() {
  const select=$('#loadPresetSelect'); if(!select)return;
  select.innerHTML=`<option value="">${t('Choose load preset…')}</option>`+Object.keys(presetData.load||{}).map(n=>`<option value="${esc(n)}">${esc(n)}</option>`).join('');
}
function promptPresetName(target) {
  presetTarget=target; $('#presetNameTitle').textContent=target==='load'?t('Save load preset'):t('Save request preset');
  $('#presetName').value=''; $('#presetNameDialog').showModal(); $('#presetName').focus();
}
$('#presetNameSave').onclick=()=>act(async()=>{
  const name=$('#presetName').value.trim(); if(!name)return;
  let value;
  try { value=presetTarget==='load'?collectOptions():$('#editJsonToggle').checked?JSON.parse($('#requestJson').value):buildRequest(); if(presetTarget==='request')value._elements=elementPresetData(); }
  catch(e) { toast(e.message,'error');$('.q-name:invalid')?.reportValidity();return; }
  const data=await api('/api/presets',{method:'PUT',body:JSON.stringify({kind:presetTarget,name,value})});
  ++presetGeneration;presetData=data;
  $('#presetNameDialog').close(); renderLoadPresets();renderRequestPresets();toast(t('Preset saved'));
});
$('#examples').addEventListener('change',e=>{
  const val=e.target.value;
  if(val.startsWith('preset:')){const name=val.slice(7),stored=presetData.request?.[name];if(stored){const {_elements:metadata={},...request}=stored;let mediaNames=metadata.mediaNames||[],records=metadata.marked||[];if(Array.isArray(metadata)){records=metadata;mediaNames=[];metadata.forEach(record=>{mediaNames[record.index]=record.markedName;});}if(!setRequest(request,mediaNames))restorePresetMediaFallback(request,mediaNames);restoreElementMarks(records);}return;}
  const item=examples[Number(val)];
  if(item?.request){
    const request={...item.request};delete request.id;delete request.gold;setRequest(request,item.media_files||[]);
    if(item.elements&&selectedMedia[item.elements.image]){const media=selectedMedia[item.elements.image];media.elements=item.elements;const card=[...document.querySelectorAll('.question')].find(q=>$('.q-name',q).value===item.elements.question);if(card){card._elementOwner=item.elements.image;card._elementItem=media;card.dataset.elementOwner=item.elements.image;card.querySelector('.q-name').addEventListener('input',event=>{media.elements.question=event.target.value;});}}
    const needs=[...new Set((request.media||[]).map(m=>m.type))].filter(k=>!loadedMedia.includes(k));
    if(needs.length)showMediaError(t('This example carries {media}: load a basal-omni model with "Load with media", then pick this example again to send it.',{media:mediaTitle(needs)}));
  }else if(item)setRequest({state:item.state,questions:item.questions});
});
async function deletePreset(kind,name) {
  const data=await api('/api/presets',{method:'PUT',body:JSON.stringify({kind,name,value:null})});
  ++presetGeneration;presetData=data;
  renderLoadPresets();renderRequestPresets();toast(t('Preset deleted'));
}
$('#exportPresets').onclick=()=>act(async()=>{
  const data=await api('/api/presets'),a=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.href=url;a.download='presets.json';a.click();URL.revokeObjectURL(url);
});
$('#importPresetsButton').onclick=()=>$('#importPresets').click();
$('#importPresetsUrl').onclick=()=>act(async()=>{
  const url=await textEntryDialog({title:t('Enter the presets URL'),type:'url',acceptLabel:t('Import from URL')});if(url===null)return;
  const button=$('#importPresetsUrl');button.disabled=true;button.textContent=t('Importing…');
  try {const result=await api('/api/presets/import-url',{method:'POST',body:JSON.stringify({url})});await loadPresets();toast(t('Imported {count} presets',{count:result.count}));}
  catch(e){await loadPresets();throw e;}
  finally {button.disabled=false;button.textContent=t('Import from URL');}
});
$('#importPresets').onchange=()=>act(async()=>{
  const file=$('#importPresets').files[0];if(!file)return;
  const data=JSON.parse(await file.text());let count=0;
  for(const kind of ['load','request'])for(const [name,value] of Object.entries(data[kind]||{})){await api('/api/presets',{method:'PUT',body:JSON.stringify({kind,name,value})});count++;}
  await loadPresets();toast(t('Imported {count} presets',{count}));$('#importPresets').value='';
});
$('#examples').insertAdjacentHTML('afterend',`<button type="button" id="saveRequestPreset">${t('Save request…')}</button><button type="button" id="deleteRequestPreset">${t('Delete request')}</button>`);
$('#saveRequestPreset').onclick=()=>promptPresetName('request');
$('#deleteRequestPreset').onclick=()=>act(async()=>{const v=$('#examples').value;if(!v.startsWith('preset:'))return toast(t('Choose a saved request first'),'error');await deletePreset('request',v.slice(7));$('#examples').value='';});
const OWNED={choice:['criteria','levels','option_keys'],noul:['criteria','option_keys'],score:['criteria','levels','option_keys'],
  multi:['criteria','option_keys',...SET_KEYS],act:['criteria','base','costs','defer_action','option_keys'],
  tool:['tools','extra','rank','multi','description_chars',...SET_KEYS],classify:['labels','criteria','multi_label','none','threshold','min','max','objective'],
  verify:['claims','binary'],compress:['unit','threshold','keep_ratio','min_keep'],extract:['schema'],rank:['candidates','top','chunk','prior','choice_context','order']};
const KEYED=/^([^\s:]{1,40}):\s*(\S.*)$/;  // "key: description"; a plain option text may contain colons too
const textOf=v=>typeof v==='string'?v:JSON.stringify(v);
const splitLines=text=>String(text||'').split('\n').map(x=>x.trim()).filter(Boolean);
function parseOptions(text, type) {
  const lines=splitLines(text);
  if(type==='noul') { const c={}; if(lines[0]) c.true=lines[0]; if(lines[1]) c.false=lines[1]; return Object.keys(c).length?{criteria:c}:{}; }
  if(type==='score') return {criteria:lines};
  const hasDescriptions=lines.length>0&&lines.every(x=>KEYED.test(x));
  const criteria={};
  lines.forEach((line,i)=>{const m=line.match(KEYED); if(hasDescriptions) criteria[m[1]]=m[2]; else criteria[String(i)]=line;});
  return {criteria,option_keys:hasDescriptions?'show':'hide'};
}
// lines -> {key: description} when every line is "key: description", else the plain lines (a list)
function parseKeyedList(text) {
  const lines=splitLines(text);
  if(lines.length&&lines.every(x=>KEYED.test(x)))return Object.fromEntries(lines.map(x=>{const m=x.match(KEYED);return [m[1],m[2]];}));
  return lines;
}
function keyedText(value, hideKeys=false) {
  if(Array.isArray(value))return value.map(textOf).join('\n');
  if(value&&typeof value==='object')return hideKeys?Object.values(value).map(textOf).join('\n'):Object.entries(value).map(([k,v])=>v==null?String(k):`${k}: ${textOf(v)}`).join('\n');
  return '';
}
const isYesNo=q=>q.base==='noul'||Boolean(q.criteria&&!Array.isArray(q.criteria)&&typeof q.criteria==='object'&&Object.keys(q.criteria).length&&Object.keys(q.criteria).every(k=>k==='true'||k==='false'));
function criteriaText(q, type) {
  const criteria=q.criteria ?? q.levels ?? {};
  if(type==='noul'||(type==='act'&&isYesNo(q)))return Array.isArray(criteria)?'':[criteria.true,criteria.false].filter(x=>x!=null).map(textOf).join('\n');
  return keyedText(criteria, q.option_keys==='hide'&&!Array.isArray(criteria));
}
function parseStructuredText(text) { const trimmed=text.trim(); if(trimmed.startsWith('{')||trimmed.startsWith('[')) { try{return JSON.parse(trimmed);}catch{}} return text; }
let questionFieldId=0;
const qField=(label,input,help='',cls='')=>{const id=`question-field-${++questionFieldId}`;return `<div class="qf${cls?` ${cls}`:''}"><label id="${id}-label" for="${id}">${t(label)}</label>${input.replace(/<(input|textarea|select)\b/,`<$1 id="${id}" aria-labelledby="${id}-label"`)}${help?`<small class="muted">${t(help)}</small>`:''}</div>`};
const qNum=(f,v,attrs='')=>`<input class="input" type="number" data-f="${f}" aria-label="${esc(t(f.replaceAll('_',' ')))}" value="${esc(v??'')}" ${attrs}>`;
const qText=(f,v,ph='')=>`<input class="input" type="text" data-f="${f}" aria-label="${esc(t(f.replaceAll('_',' ')))}" value="${esc(v??'')}" placeholder="${esc(t(ph))}">`;
const qArea=(f,v,ph='',cls='')=>`<textarea class="textarea${cls?` ${cls}`:''}" data-f="${f}" aria-label="${esc(t(f.replaceAll('_',' ')))}" placeholder="${esc(cls==='json'?ph:t(ph))}">${esc(v??'')}</textarea>`;
const qSwitch=(f,v,label,cls='')=>`<label class="qf-switch${cls?` ${cls}`:''}"><input class="switch" type="checkbox" role="switch" aria-checked="${String(Boolean(v))}" data-f="${f}"${v?' checked':''}> ${t(label)}</label>`;
const qSelect=(f,options,v)=>`<select class="select" data-f="${f}" aria-label="${esc(t(f.replaceAll('_',' ')))}">${options.map(([value,label])=>`<option value="${esc(value)}"${String(value)===String(v??'')?' selected':''}>${esc(t(label))}</option>`).join('')}</select>`;
// the set options of multi, multi-label classify and multi tool; constraints: fallback and exclusive keys (multi and
// tool only: classify takes objective, threshold, min and max)
function setFields(q, constraints=true) {
  const objective=q.objective||'threshold';
  const extra=constraints?`${qField('Fallback key',qText('fallback',q.fallback,'none'))}${qField('Fallback threshold',qNum('fallback_threshold',q.fallback_threshold,'min="0" max="1" step="0.01"'))}${qField('Exclusive keys',qText('exclusive',(q.exclusive||[]).join(', '),'comma-separated'))}`:'';
  return `<div class="qf-row set-fields">${qField('Objective',qSelect('objective',[['threshold','threshold'],['exact','exact'],['iou','iou'],['f1','f1']],objective))}${qField('Threshold',qNum('threshold',q.threshold??'','min="0" max="1" step="0.01" placeholder="0.5"'),'','set-threshold')}${qField('Min',qNum('min',q.min,'min="0" step="1"'))}${qField('Max',qNum('max',q.max,'min="1" step="1"'))}${extra}</div>`;
}
function costRowsOf(costs) {
  return costs&&typeof costs==='object'&&!(Object.keys(costs).every(k=>k==='wrong'||k==='defer')&&typeof costs.wrong!=='object')
    ?Object.entries(costs).map(([action,row])=>({action,costs:{...(row||{})}})):null;
}
function actFields(card, q) {
  const simple=q.costs&&!costRowsOf(q.costs)?q.costs:{wrong:10,defer:1};
  card._costMode=costRowsOf(q.costs)?'matrix':'simple'; card._costRows=costRowsOf(q.costs)||[]; card._costOutcomes=null;
  return qSwitch('yesno',isYesNo(q),'Yes / no outcomes')+qField('Outcomes',qArea('criteria',criteriaText(q,'act'),'key: description, one outcome per line'),'Yes / no: first line describes true, second false.')
    +`<div class="qf"><span class="qf-label">${t('Costs')}</span><div class="tabs cost-mode"><button type="button" data-cost-mode="simple">${t('Simple')}</button><button type="button" data-cost-mode="matrix">${t('Matrix')}</button></div>`
    +`<div class="qf-row cost-simple">${qField('Wrong action',qNum('cost_wrong',simple.wrong,'step="any"'))}${qField('Defer to a person',qNum('cost_defer',simple.defer,'step="any" placeholder="none"'))}</div>`
    +`<div class="cost-matrix"><div class="table-wrap"><table class="cost-table"></table></div><button type="button" class="add-action">${t('Add action')}</button>${qField('Defer action',qText('defer_action',q.defer_action,'defer or human'),'The action max_error falls back to.')}</div></div>`;
}
function renderTypeFields(card, type, q) {
  let html='';
  if(type==='choice')html=qField('Options / descriptions',qArea('criteria',criteriaText(q,type),'key: description, or one option per line'),'key: description uses explicit keys; plain lines use hidden keys 0…n.');
  else if(type==='noul')html=qField('Yes / no descriptions',qArea('criteria',criteriaText(q,type),'true description\nfalse description'),'Optional: first line describes true, second describes false.');
  else if(type==='score')html=qField('Score levels',qArea('criteria',criteriaText(q,type),'one level per line'),'Ordered from lowest to highest score.');
  else if(type==='multi')html=qField('Labels',qArea('criteria',keyedText(q.criteria),'key: description, or one label per line'),'Each label is its own yes/no decision; the selected set follows the objective.')+setFields(q);
  else if(type==='act')html=actFields(card,q);
  else if(type==='tool'){
    const extra=q.extra??(q.multi?[]:TOOL_EXTRAS);
    html=qField('Tools (JSON array)',qArea('tools',q.tools?JSON.stringify(q.tools,null,2):'','[{"name": "get_weather", "description": "…", "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}}}]','json'),'OpenAI function, OpenAI Responses, MCP tools/list or Anthropic definitions.')
      +`<button type="button" class="mcp-open">${t('Import or refresh MCP tools')}</button>`
      +`<div class="qf"><span class="qf-label">${t('Other options')}</span><div class="controls">${TOOL_EXTRAS.map(x=>`<label><input class="switch" type="checkbox" role="switch" aria-checked="${String(extra.includes(x))}" data-extra="${x}"${extra.includes(x)?' checked':''}> ${t(x)}</label>`).join('')}</div></div>`
      +`<div class="qf-row">${qField('Rank',qNum('rank',q.rank,'min="1" step="1" placeholder="off"'),'also the k most probable options')}${qField('Description chars',qNum('description_chars',q.description_chars,'min="0" step="1" placeholder="300"'),'0 = no cap')}</div>`+qSwitch('multi',q.multi,'Several tools (multi)')
      +`<div class="multi-tool-only">${setFields(q)}<small class="muted">${t('The other options (answer directly, ask the user, none) are always exclusive.')}</small></div>`;
  }
  else if(type==='classify')html=qField('Labels',qArea('labels',labelsText(q.labels??q.criteria),'key: description, or one label per line'))+qSwitch('multi_label',q.multi_label,'Several labels (multi-label)')+' '+qSwitch('none',q.none,'Add a "none" label','single-only')+`<div class="multi-only">${setFields(q,false)}</div>`;
  else if(type==='verify')html=qField('Claims',qArea('claims',keyedText(q.claims),'key: claim text, or one claim per line'))+qSwitch('binary',q.binary,'Binary (supported / not supported)');
  else if(type==='compress')html=`<div class="qf-row">${qField('Unit',qSelect('unit',[['sentence','sentence'],['line','line'],['paragraph','paragraph']],q.unit||'sentence'))}${qField('Threshold',qNum('threshold',q.threshold,'min="0" max="1" step="0.05" placeholder="0.5"'))}${qField('Keep ratio',qNum('keep_ratio',q.keep_ratio,'min="0" max="1" step="0.05" placeholder="off"'),'share of the characters kept (overrides threshold)')}${qField('Min keep',qNum('min_keep',q.min_keep,'min="0" step="1" placeholder="1"'))}</div>`;
  else if(type==='rank'){
    const candidates=Array.isArray(q.candidates)?q.candidates.map((c,i)=>typeof c==='object'&&c!==null?`${c.key??i}: ${textOf(c.text)}`:String(c)).join('\n'):keyedText(q.candidates);
    const groups=Array.isArray(q.candidates)?Object.fromEntries(q.candidates.flatMap((c,i)=>c&&typeof c==='object'&&c.group!=null?[[String(c.key??i),c.group]]:[])):{};
    html=`<span class="badge experimental">${t('experimental')}</span><p class="rank-unavailable reason" hidden>${t('This Engine does not support rank questions.')}</p>`+qField('Candidates',qArea('candidates',candidates,'key: text, or one candidate per line'),'Use one candidate per line; keys default to line numbers.')
      +qField('Groups (JSON object)',qArea('groups',Object.keys(groups).length?JSON.stringify(groups,null,2):'','{"key": "group"}','json'),'Map candidate keys to optional groups.')
      +qField('Priors (JSON object)',qArea('prior',q.prior?JSON.stringify(q.prior,null,2):'','{"key": 1.0}','json'),'Map candidate keys to non-negative weights.')
      +`<div class="qf-row">${qField('Top',qNum('top',q.top,'step="1" placeholder="'+esc(t('Engine default'))+'"'))}${qField('Chunk',qNum('chunk',q.chunk,'step="1" placeholder="50"'))}${qField('Choice context',qSelect('choice_context',[['auto','auto'],['screen','screen'],['shortlist','shortlist']],q.choice_context||'auto'))}${qField('Order',qSelect('order',[['state_first','state_first'],['candidates_first','candidates_first']],q.order||'state_first'))}</div>`;
  }
  else if(type==='extract')html=qField('Schema (JSON)',qArea('schema',q.schema?JSON.stringify(q.schema,null,2):'','{"type": "object", "properties": {"total": {"type": "number"}}}','json'),'string, number, integer, boolean, enum and arrays of enums; nested objects as dotted paths.');
  const me=q.max_error, preset=me==null||Array.isArray(me)?'':[0.01,0.05].includes(Number(me))?String(Number(me)):'custom', maxErrorId=`question-field-${++questionFieldId}`;
  html+=`<div class="qf-row common-fields">${qSwitch('evidence',q.evidence===true,'Evidence spans','evidence-only')}<div class="qf max-error-only"><label for="${maxErrorId}">max_error</label><div class="controls">${qSelect('max_error',[['','none'],['0.01','0.01'],['0.05','0.05'],['custom','custom…']],preset).replace('<select ',`<select id="${maxErrorId}" `)}${qNum('max_error_custom',preset==='custom'?me:'','min="0" max="1" step="0.001"')}</div></div></div><div class="q-error reason wide" role="alert" hidden></div>`;
  $('.q-fields',card).innerHTML=html;
  delete card._choiceEditor;
  ChoiceEditor.mount(card,type,q);
  $('.q-instructions-input',card).placeholder=type==='rank'?t('Does {candidate} match?'):['tool',...TASK_TYPES].includes(type)?t('optional'):t('What should the model decide?');
  if(type==='act')renderCostMatrix(card);
  updateCardVisibility(card);
}
function actOutcomes(card) {
  if($('[data-f="yesno"]',card)?.checked)return ['true','false'];
  const outcomes=ChoiceEditor.costOutcomes(card);
  if(outcomes)return outcomes;
  return Object.keys(parseOptions($('[data-f="criteria"]',card)?.value||'','choice').criteria);
}
function readCostRows(card) {
  return [...card.querySelectorAll('.cost-table tbody tr')].map(tr=>({action:$('.cost-action',tr).value,costs:Object.fromEntries([...tr.querySelectorAll('.cost-cell')].map(i=>[i.dataset.outcome,i.value]))}));
}
function renderCostMatrix(card, force=false) {
  const outcomes=actOutcomes(card), table=$('.cost-table',card);
  if(!table)return;
  if(!force&&JSON.stringify(outcomes)===JSON.stringify(card._costOutcomes))return;
  if(!force&&card._costOutcomes)card._costRows=readCostRows(card);  // forced callers set _costRows themselves
  card._costOutcomes=outcomes;
  table.innerHTML=`<thead><tr><th>${t('Action')}</th>${outcomes.map(o=>`<th>${esc(o)}</th>`).join('')}<th></th></tr></thead><tbody>${card._costRows.map((row,i)=>`<tr><td><input class="input cost-action" type="text" aria-label="${t('Action {number}',{number:i+1})}" value="${esc(row.action)}"></td>${outcomes.map(o=>`<td><input class="input cost-cell" type="number" step="any" aria-label="${t('{outcome} cost for {action}',{outcome:esc(o),action:esc(row.action)})}" data-outcome="${esc(o)}" value="${esc(row.costs[o]??'')}"></td>`).join('')}<td><button type="button" class="remove-action" data-row="${i}" aria-label="${t('Remove action {number}',{number:i+1})}">${t('Remove')}</button></td></tr>`).join('')}</tbody>`;
  ChoiceEditor.costsRendered(card);
}
function setCostMode(card, mode) {
  if(card._costOutcomes)card._costRows=readCostRows(card);
  if(mode==='matrix'&&card._costMode==='simple'&&!card._costRows.length){  // start from the simple costs
    const outcomes=actOutcomes(card), w=$('[data-f="cost_wrong"]',card).value, d=$('[data-f="cost_defer"]',card).value;
    card._costRows=outcomes.map(y=>({action:y,costs:Object.fromEntries(outcomes.map(z=>[z,z===y?0:w]))}));
    if(d!=='')card._costRows.push({action:'defer',costs:Object.fromEntries(outcomes.map(z=>[z,d]))});
    card._costOutcomes=null;
  }
  card._costMode=mode; renderCostMatrix(card,true); updateCardVisibility(card);
}
function updateRankAvailability(card) {
  const unavailable=$('.q-type',card).value==='rank'&&!rankAvailable;
  card.querySelectorAll('.q-instructions-input,.q-fields input,.q-fields textarea,.q-fields select').forEach(input=>{
    if(unavailable&&!input.disabled){input.disabled=true;input._rankDisabled=true;}
    else if(!unavailable&&input._rankDisabled){input.disabled=false;delete input._rankDisabled;}
  });
  const reason=$('.rank-unavailable',card);if(reason)reason.hidden=!unavailable;
}
function updateCardVisibility(card) {
  const type=$('.q-type',card).value, on=f=>Boolean($(`[data-f="${f}"]`,card)?.checked), show=(sel,visible)=>card.querySelectorAll(sel).forEach(x=>x.hidden=!visible);
  const multiTool=type==='tool'&&on('multi');
  if(type==='rank'||$('.q-instructions-input',card)._rankDisabled)updateRankAvailability(card);
  show('.q-shared',type!=='rank');
  show('.evidence-only',EVIDENCE_TYPES.includes(type)&&!multiTool);
  show('.max-error-only',MAX_ERROR_TYPES.includes(type)&&!multiTool);
  const maxError=$('[data-f="max_error"]',card), plain=['choice','noul','score'].includes(type);
  if(maxError){maxError.disabled=plain&&!statusCache?.features?.answer_sets;maxError.title=maxError.disabled?t('This Engine does not support answer sets and abstention.'):'';}
  const custom=$('[data-f="max_error_custom"]',card); if(custom){custom.hidden=$('[data-f="max_error"]',card).value!=='custom';custom.disabled=plain&&!statusCache?.features?.answer_sets;}
  const objective=$('[data-f="objective"]',card); show('.set-threshold',!objective||objective.value==='threshold');
  show('.multi-only',on('multi_label')); show('.single-only',type==='classify'&&!on('multi_label'));
  show('.multi-tool-only',multiTool);
  if(type==='act'){
    show('.cost-simple',card._costMode==='simple'); show('.cost-matrix',card._costMode==='matrix');
    card.querySelectorAll('[data-cost-mode]').forEach(b=>b.classList.toggle('active',b.dataset.costMode===card._costMode));
  }
}
// every value the user can change on a card (the cost matrix too): equal to the rendered one = nothing was edited
function cardSnapshot(card) {
  return JSON.stringify([...card.querySelectorAll('input,select,textarea')].filter(x=>!x.matches('.q-name')&&!x.closest('.q-shared'))
    .map(x=>x.type==='checkbox'||x.type==='radio'?x.checked:x.value).concat([card._costMode??null]));
}
// the request a card was made from, to give it back exactly where the user did not edit it: the builder's own text
// forms (lines, defaults left out) cannot hold every request (a list of {name, rubric} labels, option_keys given as
// the default, non-string descriptions)
function rememberOriginal(card, type, q) {
  const value=f=>$(`[data-f="${f}"]`,card)?.value;
  card._orig={type,q:structuredClone(q),snapshot:cardSnapshot(card),
    lines:{criteria:value('criteria'),labels:value('labels'),claims:value('claims'),yesno:$('[data-f="yesno"]',card)?.checked,
           instructions:$('.q-instructions-input',card).value,candidates:value('candidates'),groups:value('groups')}};
}
const labelObjects=v=>Array.isArray(v)&&v.length>0&&v.every(x=>x&&typeof x==='object'&&!Array.isArray(x)&&'name' in x);
function labelsText(v) {  // classify labels: {key: rubric}, [keys] or [{"name", "rubric" | "description"}]
  if(!labelObjects(v))return keyedText(v);
  return v.map(x=>{const d=x.rubric??x.description;return d==null?String(x.name):`${x.name}: ${textOf(d)}`;}).join('\n');
}
function parseLabels(text, original) {
  if(!labelObjects(original))return parseKeyedList(text);
  const key=original.some(x=>'rubric' in x)||!original.some(x=>'description' in x)?'rubric':'description';
  return splitLines(text).map(line=>{const m=line.match(KEYED);return m?{name:m[1],[key]:m[2]}:{name:line};});
}
function parseQuestionCard(card, type=$('.q-type',card).value) {
  const name=$('.q-name',card).value.trim() || 'question';
  const orig=card._orig&&card._orig.type===type?card._orig:null, box=$('.q-error',card);
  if(orig&&cardSnapshot(card)===orig.snapshot){  // nothing edited: the request as it came
    card._error=null; if(box){box.textContent='';box.hidden=true;}
    const unchanged=structuredClone(orig.q);
    SHARED_QUESTION_FIELDS.forEach(k=>{if(Object.hasOwn(card._extra,k))unchanged[k]=structuredClone(card._extra[k]);else delete unchanged[k];});
    return [name,unchanged];
  }
  const el=f=>$(`[data-f="${f}"]`,card), str=f=>(el(f)?.value??'').trim(), num=f=>str(f)===''?undefined:Number(str(f)), on=f=>Boolean(el(f)?.checked);
  const q={type}, errors=ChoiceEditor.errors(card), editor=ChoiceEditor.read(card), set=(k,v)=>{if(v!==undefined&&v!==''&&!(Array.isArray(v)&&!v.length))q[k]=v;};
  const json=(f,check,message)=>{const text=str(f);if(!text){errors.push(t(message));return undefined;}try{const v=JSON.parse(text);if(check(v))return v;}catch{}errors.push(t(message));return undefined;};
  // a field whose text the user did not edit keeps the original's keys and values (none of them when it had none)
  const unedited=f=>orig!=null&&el(f)!=null&&el(f).value===orig.lines[f]&&(f!=='criteria'||type!=='act'||on('yesno')===orig.lines.yesno);
  const keep=(...keys)=>{keys.forEach(k=>{if(k in orig.q)q[k]=structuredClone(orig.q[k]);});};
  if(orig&&$('.q-instructions-input',card).value===orig.lines.instructions)keep('instructions');
  else{
    const instructions=parseStructuredText($('.q-instructions-input',card).value);
    if(instructions!==''||!['tool',...TASK_TYPES].includes(type))q.instructions=instructions;
  }
  const setOptions=(constraints=true)=>{
    const objective=str('objective');
    if(objective&&objective!=='threshold')q.objective=objective; else set('threshold',num('threshold'));
    set('min',num('min')); set('max',num('max'));
    if(!constraints)return;
    set('fallback',str('fallback')); set('fallback_threshold',num('fallback_threshold'));
    set('exclusive',str('exclusive').split(',').map(x=>x.trim()).filter(Boolean));
  };
  if(['choice','noul','score'].includes(type)){
    if(unedited('criteria')){keep('criteria','levels','option_keys');if(editor&&editor.option_keys!==(orig.q.option_keys??'show'))q.option_keys=editor.option_keys;}
    else if(editor)Object.assign(q,editor);
    else Object.assign(q,parseOptions(str('criteria'),type));
  }
  else if(type==='multi'){
    if(unedited('criteria')){keep('criteria','option_keys');if(editor&&editor.option_keys!==(orig.q.option_keys??'show'))q.option_keys=editor.option_keys;}
    else if(editor)Object.assign(q,editor);
    else set('criteria',parseKeyedList(str('criteria')));
    setOptions();
  }
  else if(type==='act'){
    if(unedited('criteria')){keep('criteria','base','option_keys');if(editor&&editor.option_keys!==(orig.q.option_keys??'show'))q.option_keys=editor.option_keys;}
    else if(editor&&!on('yesno'))Object.assign(q,editor);
    else if(on('yesno')){const c=parseOptions(str('criteria'),'noul').criteria;if(c)q.criteria=c;else q.base='noul';}
    else Object.assign(q,parseOptions(str('criteria'),'choice'));
    if(card._costMode==='matrix'){
      const rows=readCostRows(card).filter(r=>r.action.trim());
      const missing=rows.some(r=>Object.values(r.costs).some(v=>v===''));
      if(missing)errors.push(t('every cost cell needs a number'));
      q.costs=Object.fromEntries(rows.map(r=>[r.action.trim(),Object.fromEntries(Object.entries(r.costs).filter(([,v])=>v!=='').map(([o,v])=>[o,Number(v)]))]));
      set('defer_action',str('defer_action'));
    } else {
      q.costs={wrong:num('cost_wrong')??0}; if(num('cost_defer')!==undefined)q.costs.defer=num('cost_defer');
    }
  }
  else if(type==='tool'){
    set('tools',json('tools',v=>Array.isArray(v)&&v.length>0,'tools must be a JSON array of tool definitions'));
    const multi=on('multi'), extra=TOOL_EXTRAS.filter(x=>$(`[data-extra="${x}"]`,card)?.checked);
    if(multi){q.multi=true; if(extra.length)q.extra=extra; setOptions();} else if(extra.length!==TOOL_EXTRAS.length)q.extra=extra;
    set('rank',num('rank')); if(num('description_chars')!==undefined&&num('description_chars')!==300)q.description_chars=num('description_chars');
  }
  else if(type==='classify'){
    if(unedited('labels'))keep('labels','criteria','option_keys'); else set('labels',parseLabels(str('labels'),orig?.q.labels));
    if(on('multi_label')){q.multi_label=true;setOptions(false);} else if(on('none'))q.none=true;
  }
  else if(type==='verify'){if(unedited('claims'))keep('claims');else set('claims',parseKeyedList(str('claims'))); if(on('binary'))q.binary=true;}
  else if(type==='compress'){
    if(str('unit')&&str('unit')!=='sentence')q.unit=str('unit');
    if(num('threshold')!==undefined&&num('threshold')!==0.5)q.threshold=num('threshold');
    set('keep_ratio',num('keep_ratio')); if(num('min_keep')!==undefined&&num('min_keep')!==1)q.min_keep=num('min_keep');
  }
  else if(type==='rank'){
    const object=v=>v&&typeof v==='object'&&!Array.isArray(v);
    const groups=str('groups')?json('groups',object,'groups must be a JSON object'):{};
    if(unedited('candidates')&&unedited('groups'))keep('candidates');
    else {
      const original=unedited('candidates')?orig.q.candidates:null;
      const candidates=Array.isArray(original)?original:original&&object(original)
        ?Object.entries(original).map(([key,text])=>({key,text}))
        :splitLines(str('candidates')).map((line,i)=>{const m=line.match(KEYED);return {key:m?m[1]:String(i),text:m?m[2]:line};});
      q.candidates=candidates.map((candidate,i)=>{
        const key=candidate?.key??String(i), hasGroup=groups&&Object.hasOwn(groups,key);
        if(!object(candidate))return hasGroup?{key,text:candidate,group:groups[key]}:candidate;
        const updated={...candidate};
        if(hasGroup)updated.group=groups[key];else delete updated.group;
        return updated;
      });
    }
    if(str('prior'))set('prior',json('prior',object,'prior must be a JSON object'));
    set('top',num('top'));set('chunk',num('chunk'));set('choice_context',str('choice_context'));set('order',str('order'));
  }
  else if(type==='extract')set('schema',json('schema',v=>v&&typeof v==='object'&&!Array.isArray(v)&&v.properties&&typeof v.properties==='object','schema must be a JSON object with properties'));
  const multiTool=type==='tool'&&q.multi;
  if(EVIDENCE_TYPES.includes(type)&&!multiTool&&on('evidence'))q.evidence=true;
  if(MAX_ERROR_TYPES.includes(type)&&!multiTool){const me=str('max_error');if(me==='custom')set('max_error',num('max_error_custom'));else if(me)q.max_error=Number(me);}
  card._error=errors.join('\n')||null;
  if(box){box.textContent=card._error||'';box.hidden=!card._error;}
  return [name,{...card._extra,...q}];
}
function extraOf(q, type) {
  const owned=new Set(['type','instructions','evidence',...OWNED[type]]);
  if(MAX_ERROR_TYPES.includes(type)&&!Array.isArray(q.max_error))owned.add('max_error');  // uneditable targets stay as given
  return Object.fromEntries(Object.entries(q||{}).filter(([k])=>!owned.has(k)));
}
function mediaRequestFields() {
  const fields = {};
  if (selectedMedia.length) fields.media = selectedMedia.map(({kind,data}) => ({type:kind,data}));
  if (selectedMedia.some(item => item.kind === 'image')) fields.detail = $('#mediaDetail').value;
  return fields;
}
// request-level options of the playground head; in Edit JSON mode they patch the JSON
function requestOptionFields() {
  const fields={};
  if($('#factsToggle').checked)fields.facts='auto';
  if($('#langSelect').value!=='auto')fields.lang=$('#langSelect').value;
  if(!$('#thinkSelect').hidden&&$('#thinkSelect').value)fields.think=$('#thinkSelect').value;
  if(!$('#thinkTextLabel').hidden&&$('#thinkTextToggle').checked)fields.think_text=true;
  if(!$('#earlyExitSelect').hidden&&$('#earlyExitSelect').value)fields.early_exit=$('#earlyExitSelect').value;
  return fields;
}
const REQUEST_OPTION_KEYS=['facts','lang','think','think_text','early_exit'];
function renderFetchProvenance() {
  const note=$('#fetchProvenance');
  $('#openFetchDialog').hidden=replayLocked;
  note.hidden=sourceUrl===null;
  if(sourceUrl===null){note.textContent='';return;}
  note.textContent=replayLocked?t('Recorded source: {url}',{url:sourceUrl}):t('Source: {url}',{url:sourceUrl});
  if(fetchInfo&&fetchInfo.final_url===sourceUrl)note.textContent+='\n'+t('Original: {url}',{url:fetchInfo.url})+'\n'+
    t('Final: {url}',{url:fetchInfo.final_url})+'\n'+t('Type: {type} · {bytes} bytes · {truncation}',{
      type:fetchInfo.content_type,bytes:fetchInfo.bytes,truncation:fetchInfo.truncated?t('Text truncated to 200,000 characters'):t('Text not truncated')});
}
function renderStateEstimate() {
  let state;
  try {
    if($('#editJsonToggle').checked)state=JSON.parse($('#requestJson').value).state;
    else {const input=$('#stateInput');state=input._requestState&&input.value===input._requestState.text?input._requestState.value:parseStructuredText(input.value);}
    if(state===undefined)throw new Error();
    const text=typeof state==='string'?state:JSON.stringify(state);
    const tokens=Math.ceil(new TextEncoder().encode(text).length/4);
    const context=(statusCache?.models||[]).find(model=>model.id===selectedModel)?.entry?.context;
    $('#stateEstimate').textContent=t('Estimated State tokens: {tokens} · Active context limit: {limit} · policy: {policy}',{
      tokens,limit:context?.limit??t('unknown'),policy:context?.overflow??t('unknown')});
  } catch {$('#stateEstimate').textContent=t('State estimate unavailable until request JSON is valid.');}
}
function cancelFetch() {
  fetchGeneration++;
  if(fetchOperation)fetchOperation.abort();
  fetchOperation=null;
  $('#fetchSubmit').disabled=false;$('#fetchUrl').disabled=false;$('#fetchStatus').textContent='';
}
function closeFetch() {
  cancelFetch();
  if($('#fetchDialog').open)$('#fetchDialog').close();
  if(!$('#openFetchDialog').hidden)$('#openFetchDialog').focus();
}
$('#openFetchDialog').addEventListener('click',()=>{
  if(replayLocked)return;
  cancelFetch();$('#fetchError').hidden=true;$('#fetchUrl').removeAttribute('aria-invalid');
  $('#fetchDialog').showModal();$('#fetchUrl').focus();
});
$('#fetchCancel').addEventListener('click',closeFetch);
$('#fetchDialog').addEventListener('cancel',event=>{event.preventDefault();closeFetch();});
$('#fetchForm').addEventListener('submit',async event=>{
  event.preventDefault();
  if(fetchOperation||replayLocked)return;
  let jsonRequest;
  if($('#editJsonToggle').checked){
    try {jsonRequest=JSON.parse($('#requestJson').value);if(!jsonRequest||typeof jsonRequest!=='object'||Array.isArray(jsonRequest))throw new Error();}
    catch {$('#fetchError').textContent=t('Fix the request JSON before fetching.');$('#fetchError').hidden=false;return;}
  }
  const controller=new AbortController(), generation=++fetchGeneration;
  fetchOperation=controller;$('#fetchSubmit').disabled=true;$('#fetchUrl').disabled=true;
  $('#fetchError').hidden=true;$('#fetchUrl').removeAttribute('aria-invalid');$('#fetchStatus').textContent=t('Fetching…');
  try {
    const result=await api('/api/fetch',{method:'POST',body:JSON.stringify({url:$('#fetchUrl').value}),signal:controller.signal});
    if(generation!==fetchGeneration||fetchOperation!==controller)return;
    sourceUrl=result.final_url;fetchInfo={url:result.url,final_url:result.final_url,content_type:result.content_type,bytes:result.bytes,truncated:result.truncated};renderFetchProvenance();
    applyingFetch=true;
    try {
      if(jsonRequest){jsonRequest.state=result.state;jsonRequest.source_url=sourceUrl;$('#requestJson').value=JSON.stringify(jsonRequest,null,2);$('#requestJson').dispatchEvent(new Event('input',{bubbles:true}));renderStateEstimate();}
      else {const input=$('#stateInput');input.value=typeof result.state==='string'?result.state:JSON.stringify(result.state,null,2);input._requestState={text:input.value,value:structuredClone(result.state)};input.dispatchEvent(new Event('input',{bubbles:true}));}
    } finally {applyingFetch=false;}
    closeFetch();
  } catch(error) {
    if(generation!==fetchGeneration||fetchOperation!==controller||error.name==='AbortError')return;
    $('#fetchError').textContent=error.message;$('#fetchError').hidden=false;$('#fetchUrl').setAttribute('aria-invalid','true');
  } finally {
    if(generation===fetchGeneration&&fetchOperation===controller){fetchOperation=null;$('#fetchSubmit').disabled=false;$('#fetchUrl').disabled=false;$('#fetchStatus').textContent='';}
  }
});
['input','change'].forEach(type=>$('#playground').addEventListener(type,event=>{
  if(applyingFetch)return;
  cancelFetch();
  if(event.target.id==='requestJson'){
    try {const request=JSON.parse(event.target.value);const next=typeof request?.source_url==='string'?request.source_url:null;if(next!==sourceUrl)fetchInfo=null;sourceUrl=next;renderFetchProvenance();}catch{}
  }
  if(event.target.id==='requestJson')renderStateEstimate();
},true));
// think / early_exit appear for a model loaded with Thinking / with early-exit levels (--mode fast-exit)
function setPlaygroundExperimental(model) {
  const think=Boolean(model?.options?.think), levels=model?.entry?.early_exit||[], select=$('#earlyExitSelect');
  $('#thinkSelect').hidden=$('#thinkTextLabel').hidden=!think;
  if(JSON.stringify([...select.options].map(o=>o.value))!==JSON.stringify(['',...levels]))select.innerHTML=['',...levels].map(l=>`<option value="${esc(l)}">${l?t('Early exit: {level}',{level:esc(l)}):t('Early exit: server default')}</option>`).join('');
  select.hidden=!levels.length;
}
function buildRequest() {
  const questions=Object.create(null), names=new Set();
  for(const card of document.querySelectorAll('.question')) {
    const input=$('.q-name',card), name=input.value, duplicate=names.has(name), invalid=!name.trim()||duplicate;
    input.setCustomValidity(!name.trim()?t('Enter a question name.'):duplicate?t('Question names must be unique.'):'');
    if(invalid)input.setAttribute('aria-invalid','true');else input.removeAttribute('aria-invalid');
    names.add(name);
    const [,q]=parseQuestionCard(card);
    if(card._hideCoverage)delete q.coverage;
    const rowErrors=ChoiceEditor.errors(card);
    if(rowErrors.length)throw new Error(`${name}: ${rowErrors.join(' ')}`);
    if(!invalid)questions[name]=q;
  }
  if([...document.querySelectorAll('.q-name')].some(input=>!input.checkValidity()))throw new Error(t('Question names must be non-blank and unique.'));
  const stateInput=$('#stateInput'), state=stateInput._requestState;
  return {state:state!==undefined&&stateInput.value===state.text?state.value:parseStructuredText(stateInput.value),questions,...requestOptionFields(),...mediaRequestFields(),...(sourceUrl!==null?{source_url:sourceUrl}:{})};
}
function syncRequest(force=false, keys=['media','detail']) {
  if(fetchOperation&&!applyingFetch)cancelFetch();
  window.RequestCode.invalidate();
  const textarea = $('#requestJson');
  if ($('#editJsonToggle').checked && !force) {
    let request;
    try { request = JSON.parse(textarea.value); }
    catch (e) { showMediaError(e.message); return; }
    if (!request || typeof request !== 'object' || Array.isArray(request)) { showMediaError(t('request JSON must be an object')); return; }
    keys.forEach(k=>delete request[k]);
    const fields={...requestOptionFields(),...mediaRequestFields()};
    keys.forEach(k=>{if(k in fields)request[k]=fields[k];});
    textarea.value = JSON.stringify(request, null, 2);
    showMediaError();
  } else if (force || !$('#editJsonToggle').checked) {
    try { textarea.value = JSON.stringify(buildRequest(), null, 2); }
    catch (e) { showMediaError(e.message); }
  }
  renderStateEstimate();
}
function renderSharedFields(card) {
  const host=$('.q-shared',card), type=$('.q-type',card).value, features=statusCache?.features||{};
  if(!host)return;
  const coverage=['choice','noul','score'].includes(type)
    ?qField('Coverage',`<input class="input" type="number" data-shared-coverage min="0" max="1" step="0.01" value="${esc(card._extra.coverage??'')}" ${features.answer_sets?'':'disabled'}>`):'';
  host.innerHTML=`${coverage}${coverage&&!features.answer_sets?`<small class="muted">${t('This Engine does not support answer sets and abstention.')}</small>`:''}<details class="q-gates"><summary>${t('Conditional question')}</summary><div class="q-gate-options"></div></details>`;
  const details=$('.q-gates',host);
  details.addEventListener('toggle',()=>{if(details.open)renderGateOptions(card);});
}
function refreshOpenGates(except) {
  document.querySelectorAll('.question').forEach(card=>{if(card!==except&&$('.q-gates',card)?.open)renderGateOptions(card);});
}
function updateGateReferences(name, replacement) {
  if(name===replacement||[...document.querySelectorAll('.q-name')].some(input=>input.value===name))return;
  for(const card of document.querySelectorAll('.question')){
    const extra=card._extra;
    if(Array.isArray(extra.depends_on)&&extra.depends_on.includes(name)){
      const deps=[...new Set(extra.depends_on.map(key=>key===name?replacement:key).filter(key=>key!==undefined))];
      if(deps.length)extra.depends_on=deps;else delete extra.depends_on;
    }
    if(extra.ask_if&&Object.hasOwn(extra.ask_if,name)){
      const gates=Object.entries(extra.ask_if).filter(([key])=>key!==name);
      if(replacement!==undefined&&!Object.hasOwn(extra.ask_if,replacement))gates.push([replacement,extra.ask_if[name]]);
      if(gates.length)extra.ask_if=Object.fromEntries(gates);else delete extra.ask_if;
    }
  }
}
function renderGateOptions(card) {
  const host=$('.q-gate-options',card), supported=statusCache?.features?.conditional_questions;
  if(!supported){host.innerHTML=`<p class="muted">${t('This Engine does not support conditional questions.')}</p>`;return;}
  const extra=card._extra, deps=Array.isArray(extra.depends_on)?extra.depends_on:[], rawGates=extra.ask_if;
  const gates=rawGates&&typeof rawGates==='object'&&!Array.isArray(rawGates)?rawGates:{};
  const unlisted=new Map(Object.entries(gates).filter(([,values])=>Array.isArray(values)&&values.length));
  const candidates=[...document.querySelectorAll('.question')].filter(other=>other!==card&&['choice','noul','score'].includes($('.q-type',other).value));
  const fields=candidates.map(other=>{
    const [name,q]=parseQuestionCard(other), selected=unlisted.get(name)||[], recognized=new Set();
    const criteria=q.criteria??q.levels??[], answers=q.type==='noul'?['true','false']:q.type==='score'&&Array.isArray(criteria)?criteria.map((_,i)=>String(i)):Array.isArray(criteria)?criteria.map(String):Object.keys(criteria);
    const options=answers.map(value=>{
      const aliases=q.type==='noul'?(value==='true'?['true','yes',true]:['false','no',false]):q.type==='score'&&Array.isArray(criteria)?[value,criteria[Number(value)]]:[value];
      aliases.forEach(alias=>recognized.add(alias));
      return `<label><input type="checkbox" data-gate-question="${esc(name)}" data-gate-answer="${esc(value)}" data-gate-aliases="${esc(JSON.stringify(aliases))}" ${selected.some(v=>aliases.includes(v))?'checked':''}> ${esc(value)}</label>`;
    }).join(' ');
    const missing=selected.filter(value=>!recognized.has(value));
    if(missing.length)unlisted.set(name,missing);else unlisted.delete(name);
    return `<fieldset><legend>${esc(name)}</legend><label><input type="checkbox" data-dependency="${esc(name)}" ${deps.includes(name)?'checked':''}> ${t('Depends on this question')}</label>${options?`<div>${t('Ask if answer is')}: ${options}</div>`:''}</fieldset>`;
  }).join('');
  host.innerHTML=fields||`<p class="muted">${t('Add another question to create a condition.')}</p>`;
  if(!unlisted.size)return;
  const other=document.createElement('fieldset'), legend=document.createElement('legend');
  legend.textContent=t('Other condition answers');other.append(legend);
  for(const [name,values] of unlisted)for(const value of values){
    const remove=document.createElement('button');
    remove.type='button';
    remove.textContent=t('Remove condition on {question}: {answer}',{question:name,answer:typeof value==='string'?value:JSON.stringify(value)});
    remove.onclick=()=>{
      const remaining={...extra.ask_if}, answers=remaining[name];
      if(!Array.isArray(answers))return;
      const kept=answers.filter(answer=>answer!==value);
      if(kept.length)remaining[name]=kept;else delete remaining[name];
      if(Object.keys(remaining).length)extra.ask_if=remaining;else delete extra.ask_if;
      renderGateOptions(card);$('.q-gates summary',card).focus();syncRequest();
    };
    other.append(remove);
  }
  host.append(other);
}
function addQuestion(name, q={type:'choice',instructions:'',criteria:{}}) {
  if(name===undefined){const names=new Set([...document.querySelectorAll('.q-name')].map(input=>input.value));name='question';for(let i=2;names.has(name);i++)name=`question${i}`;}
  const card=document.createElement('div'); card.className='question'; const fieldId=`question-card-${++questionFieldId}`;
  const type=QUESTION_TYPES.includes(q.type)?q.type:'choice';
  let gateName=name;
  card._extra=extraOf(q,type); card._type=type;
  card.innerHTML=`<div class="q-head"><div><label for="${fieldId}-name">${t('Name')}</label><input id="${fieldId}-name" class="input q-name" type="text" value="${esc(name)}"></div><div><label for="${fieldId}-type">${t('Type')}</label><select id="${fieldId}-type" class="select q-type">${QUESTION_TYPES.map(type=>`<option value="${type}"${type==='rank'&&!rankAvailable?` disabled title="${t('This Engine does not support rank questions.')}"`:""}>${type==='rank'?t('rank (experimental)'):type}</option>`).join('')}</select><small class="rank-gate-reason reason"${rankAvailable?' hidden':''}>${t('This Engine does not support rank questions.')}</small></div><button type="button" class="remove-question">${t('Remove')}</button></div><div class="q-instructions"><label for="${fieldId}-instructions">${t('Instructions')}</label><textarea id="${fieldId}-instructions" class="textarea q-instructions-input" placeholder="${t('What should the model decide?')}">${esc(typeof q.instructions==='string'?q.instructions:q.instructions==null?'':JSON.stringify(q.instructions))}</textarea></div><div class="q-fields"></div><div class="q-shared"></div>`;
  $('.q-type',card).value=type;
  renderTypeFields(card,type,q); renderSharedFields(card); rememberOriginal(card,type,q);
  card.addEventListener('input',e=>{
    if(!['choice','noul','score'].includes(card._type))card._hideCoverage=true;
    if(e.target.matches('[data-shared-coverage]')){const value=e.target.value;if(value==='')delete card._extra.coverage;else card._extra.coverage=Number(value);}
    if(e.target.closest('.q-shared'))return syncRequest();
    if(e.target.matches('.q-name,[data-f="criteria"],.choice-editor input'))refreshOpenGates(card);
    if(e.target.matches('[data-f="criteria"]')&&$('.q-type',card).value==='act')renderCostMatrix(card);
    syncRequest();
  });
  card.addEventListener('change',e=>{
    if(!e.target.matches('.q-type')&&!['choice','noul','score'].includes(card._type))card._hideCoverage=true;
    if(e.target.matches('.q-name')){
      const next=e.target.value;
      if(next.trim()&&![...document.querySelectorAll('.q-name')].some(input=>input!==e.target&&input.value===next)){
        updateGateReferences(gateName,next);gateName=next;refreshOpenGates();
      }
    } else if(e.target.matches('[data-dependency]')){
      const name=e.target.dataset.dependency, deps=new Set(Array.isArray(card._extra.depends_on)?card._extra.depends_on:[]);e.target.checked?deps.add(name):deps.delete(name);
      if(deps.size)card._extra.depends_on=[...deps];else delete card._extra.depends_on;
    } else if(e.target.matches('[data-gate-question]')){
      const name=e.target.dataset.gateQuestion, value=e.target.dataset.gateAnswer, aliases=JSON.parse(e.target.dataset.gateAliases), rawGates=card._extra.ask_if, gates=Object.assign(Object.create(null),rawGates&&typeof rawGates==='object'&&!Array.isArray(rawGates)?rawGates:{}), values=Object.hasOwn(gates,name)&&Array.isArray(gates[name])?gates[name].filter(v=>!aliases.includes(v)):[];
      if(e.target.checked)values.push(value);if(values.length)gates[name]=values;else delete gates[name];
      if(Object.keys(gates).length)card._extra.ask_if=gates;else delete card._extra.ask_if;
    } else if(e.target.matches('.q-type')){
      if(ChoiceEditor.errors(card).length){e.target.value=card._type;syncRequest();return;}
      const next=e.target.value, [,current]=parseQuestionCard(card,card._type);
      if(next!=='tool'){delete card._extra._mcp_source;delete current._mcp_source;if(card._orig?.q)delete card._orig.q._mcp_source;}
      card._type=next; card._hideCoverage=!['choice','noul','score'].includes(next); card._extra=Object.fromEntries(Object.entries(card._extra).filter(([k])=>!OWNED[next].includes(k)&&!(next==='rank'&&['coverage','max_error','evidence','ask_if','depends_on','media'].includes(k))));
      renderTypeFields(card,next,{...current,type:next}); renderSharedFields(card); refreshOpenGates(card);
    } else {
      if(e.target.matches('[data-f="yesno"]')){
        if(ChoiceEditor.errors(card).length){setChecked(e.target,!e.target.checked);syncRequest();return;}
        const [,current]=parseQuestionCard(card,card._type);
        if(e.target.checked){delete card._choiceEditor;card.querySelector('.choice-editor')?.remove();$('[data-f="criteria"]',card).closest('.qf').hidden=false;}
        else ChoiceEditor.mount(card,'act',{...current,base:'choice'});
        renderCostMatrix(card);
      }
      updateCardVisibility(card);
    }
    syncRequest();
  });
  card.addEventListener('click',e=>{
    const b=e.target.closest('button'); if(!b)return;
    if(b.closest('.choice-editor'))refreshOpenGates(card);
    if(b.matches('.remove-question')){if(card._elementItem)removeElementQuestion(card._elementItem);card.remove();updateGateReferences(gateName);refreshOpenGates();syncRequest();}
    else if(b.dataset.costMode){setCostMode(card,b.dataset.costMode);syncRequest();}
    else if(b.matches('.add-action')){card._costRows=readCostRows(card);card._costRows.push({action:'',costs:{}});renderCostMatrix(card,true);syncRequest();}
    else if(b.matches('.remove-action')){card._costRows=readCostRows(card);card._costRows.splice(Number(b.dataset.row),1);renderCostMatrix(card,true);syncRequest();}
  });
  $('#questions').append(card); updateMediaEvidence(); syncRequest();
}
function setRequest(req, names=[], replay=false) {  // names: file names of req.media (bundled examples); otherwise replay.<ext>
  replayIntent++;
  cancelFetch();
  sourceUrl=typeof req?.source_url==='string'?req.source_url:null;
  fetchInfo=null; replayLocked=replay; renderFetchProvenance();
  clearSelectedMedia();
  const preserveJson=()=>{
    setChecked($('#editJsonToggle'),true);$('#editJsonArea').hidden=false;$('#builder').hidden=true;
    $('#requestJson').value=JSON.stringify(req,null,2);
    renderStateEstimate();
    showMediaError(t('This request contains fields or values the Playground builder cannot edit. It remains in Edit JSON mode.'));
    return false;
  };
  if(!req||typeof req!=='object'||Array.isArray(req)||!Object.hasOwn(req,'state')||
     !Object.hasOwn(req,'questions')||!req.questions||typeof req.questions!=='object'||Array.isArray(req.questions))return preserveJson();
  const known=new Set(['state','questions','facts','lang','think','think_text','early_exit','media','detail','model','source_url']);
  const media=Array.isArray(req.media)?req.media:[];
  let restored=[];
  try {
    if(Object.keys(req).some(key=>!known.has(key))||(Object.hasOwn(req,'source_url')&&typeof req.source_url!=='string')||
       Object.values(req.questions).some(q=>!q||typeof q!=='object'||Array.isArray(q)||!QUESTION_TYPES.includes(q.type))||
       (Object.hasOwn(req,'media')&&!Array.isArray(req.media))||
       media.some(item=>!item||typeof item!=='object'||Array.isArray(item)||Object.keys(item).some(k=>!['type','data'].includes(k))||
         !['image','audio'].includes(item.type)||typeof item.data!=='string'||!(/^(?:[A-Za-z0-9+/]+={0,2}|data:[^,]+;base64,[A-Za-z0-9+/]+={0,2})$/).test(item.data))||
       (Object.hasOwn(req,'detail')&&(!['default','high'].includes(req.detail)||(media.length>0&&!media.some(item=>item.type==='image'))))||
       (Object.hasOwn(req,'facts')&&req.facts!=='auto')||(Object.hasOwn(req,'lang')&&!['auto','pl','en'].includes(req.lang))||
       (Object.hasOwn(req,'think')&&!['','off','force'].includes(req.think))||(Object.hasOwn(req,'think_text')&&typeof req.think_text!=='boolean')||
       (Object.hasOwn(req,'model')&&![...$('#playgroundModel').options].some(o=>o.value===req.model))||
       (Object.hasOwn(req,'early_exit')&&!([...$('#earlyExitSelect').options].some(o=>o.value===req.early_exit))))throw new Error();
    media.forEach((item,i)=>{
      const match=item.data.match(/^data:([^;]+);base64,(.*)$/),mime=match?.[1]|| (item.type==='image'?'image/png':'audio/wav'),data=match?.[2]||item.data;
      const bytes=Uint8Array.from(atob(data),char=>char.charCodeAt(0)),file=new File([bytes],names[i]||`replay.${item.type==='image'?'png':'wav'}`,{type:mime});
      restored.push({kind:item.type,data,file,url:URL.createObjectURL(file)});
    });
  } catch {
    restored.forEach(item=>URL.revokeObjectURL(item.url));
    return preserveJson();
  }
  selectedMedia=restored;renderSelectedMedia();
  setChecked($('#editJsonToggle'),false);$('#editJsonArea').hidden=true;$('#builder').hidden=false;showMediaError();
  if(req.model&&[...$('#playgroundModel').options].some(o=>o.value===req.model)){
    selectedModel=req.model;localStorage.setItem('basal-ui.model',selectedModel);$('#playgroundModel').value=selectedModel;
    const model=readyModels().find(m=>m.id===selectedModel);setPlaygroundMedia(model?.media||[]);setPlaygroundExperimental(model);
  }
  const stateInput=$('#stateInput');
  stateInput.value=typeof req.state==='string'?req.state:JSON.stringify(req.state,null,2);
  stateInput._requestState={text:stateInput.value,value:structuredClone(req.state)};
  setChecked($('#factsToggle'),req.facts==='auto'); $('#langSelect').value=['pl','en'].includes(req.lang)?req.lang:'auto';
  $('#thinkSelect').value=['off','force'].includes(req.think)?req.think:''; setChecked($('#thinkTextToggle'),req.think_text===true);
  if([...$('#earlyExitSelect').options].some(o=>o.value===req.early_exit))$('#earlyExitSelect').value=req.early_exit; else $('#earlyExitSelect').value='';
  $('#mediaDetail').value=req.detail||'default';
  $('#questions').innerHTML='';
  for(const [name,q] of Object.entries(req.questions||{})) addQuestion(name,q);
  syncRequest(true);
  return true;
}
const PLAYGROUND_DRAFT='basal-ui.language-draft';
window.preparePlaygroundLanguageSwitch=()=>{
  cancelRecording();
  let hadMedia=selectedMedia.length>0;
  if($('#editJsonToggle').checked){
    let text=$('#requestJson').value;
    try {const request=JSON.parse(text);if(request&&typeof request==='object'&&!Array.isArray(request)){hadMedia=hadMedia||(Array.isArray(request.media)&&request.media.length>0);if('media' in request||'_elements' in request){delete request.media;delete request._elements;text=JSON.stringify(request,null,2);}}} catch {}
    sessionStorage.setItem(PLAYGROUND_DRAFT,JSON.stringify({json:true,text,hadMedia,replayLocked,fetchInfo}));
    return;
  }
  const cards=[...document.querySelectorAll('#questions .question')];
  const stateInput=$('#stateInput'), state=stateInput._requestState&&stateInput.value===stateInput._requestState.text
    ?stateInput._requestState.value:parseStructuredText(stateInput.value);
  const request={state,questions:{},...requestOptionFields(),detail:$('#mediaDetail').value||'default',...(sourceUrl!==null?{source_url:sourceUrl}:{})};
  const names=cards.map(card=>$('.q-name',card).value);
  const controls=cards.map(card=>[...card.querySelectorAll('input,select,textarea')].filter(el=>!el.closest('.choice-editor')).map(el=>el.type==='checkbox'?{checked:el.checked}:{value:el.value}));
  const choiceRows=cards.map(card=>ChoiceEditor.snapshot(card));
  const costModes=cards.map(card=>card._costMode);
  const costRows=cards.map(card=>card._costMode==='matrix'?readCostRows(card):null);
  cards.forEach((card,i)=>{request.questions[`__language_draft_${i}`]=parseQuestionCard(card)[1];});
  const model=selectedModel||$('#playgroundModel').value;
  if(model)request.model=model;
  sessionStorage.setItem(PLAYGROUND_DRAFT,JSON.stringify({request,hadMedia,names,controls,costModes,costRows,choiceRows,replayLocked,fetchInfo}));
};
function restorePlaygroundLanguageDraft(){
  const saved=sessionStorage.getItem(PLAYGROUND_DRAFT);if(!saved)return;
  sessionStorage.removeItem(PLAYGROUND_DRAFT);
  try{
    const draft=JSON.parse(saved);
    if(draft.json){setChecked($('#editJsonToggle'),true);$('#editJsonArea').hidden=false;$('#builder').hidden=true;$('#requestJson').value=draft.text;try{const request=JSON.parse(draft.text);sourceUrl=typeof request?.source_url==='string'?request.source_url:null;}catch{sourceUrl=null;}replayLocked=Boolean(draft.replayLocked);}
    else if(draft.request){
      setRequest(draft.request,[],Boolean(draft.replayLocked));
      const cards=[...document.querySelectorAll('#questions .question')];
      cards.forEach((card,i)=>{
        ChoiceEditor.restore(card,draft.choiceRows?.[i]);
        if(draft.costModes?.[i]==='matrix'&&$('.q-type',card).value==='act'){
          card._costMode='matrix';
          card._costRows=draft.costRows?.[i]||[];
          card._costOutcomes=null;
          renderCostMatrix(card,true);
        }
        const controls=[...card.querySelectorAll('input,select,textarea')].filter(el=>!el.closest('.choice-editor'));
        (draft.controls?.[i]||[]).forEach((value,j)=>{
          const el=controls[j];if(!el)return;
          if('checked' in value){if(el.getAttribute('role')==='switch')setChecked(el,value.checked);else el.checked=value.checked;}else el.value=value.value;
        });
        $('.q-name',card).value=draft.names?.[i]??$('.q-name',card).value;
        updateCardVisibility(card);
      });
      syncRequest(true);
    }
    fetchInfo=draft.fetchInfo||null;renderFetchProvenance();
    if(draft.hadMedia)showMediaError(t('Media must be attached again after changing language.'));
  }catch{}
}
function resultHeadline(name, answer, requestQuestion) {
  const type=answer.type || requestQuestion?.type || 'unknown';
  if(type==='choice') { const key=answer.choice ?? answer.answer ?? ''; const criteria=requestQuestion?.criteria; const desc=criteria && !Array.isArray(criteria) ? criteria[key] : null; const text=withoutKey(desc==null?'':typeof desc==='string'?desc:JSON.stringify(desc),key); return `${key}${text?` · ${text}`:''}`; }
  if(type==='noul') { const p=Number(answer.noul ?? answer.probabilities?.true); return Number.isFinite(p)?t('P(yes) {value}',{value:`${(p*100).toFixed(1)}%`}):t('P(yes) —'); }
  if(type==='score') { const legend=answer.legend; const score=Number(answer.score ?? answer.expected_score); const top=legend&&Number.isFinite(score)?legend[String(Math.round(score))]:null; return `${t('Expected level {value}',{value:Number.isFinite(score)?score.toFixed(2):'—'})}${top?` · ${t('nearest: {value}',{value:top})}`:''}`; }
  return null;
}
// decision safety: deferral, automation against the served model's certified thresholds, calibration validity
const modelEntry=id=>{const model=(statusCache?.models||[]).find(m=>m.id===id),entry=model?.entry;if(String(id).startsWith('attached/'))return {...entry,attached_uncalibrated:!entry||model.uncalibrated!==false||model.restart_required||Boolean(entry.calibration_warning)||!Object.keys(entry.certified||{}).length};return entry||null;};
const uncalibrated=entry=>Boolean(entry?.attached_uncalibrated)||(Boolean(entry?.temperature_per_prim)&&!Object.keys(entry.temperature_per_prim).length);
const modelLabel=m=>m?.kind==='comparison'?`${(statusCache?.decision_servers||[]).find(s=>s.id===m.entry?.server)?.name||t('Decision server')} / ${m.entry?.upstream_model||m.id}`:m.id;
function decisionBase(answer,q) {
  const type=answer.type||q.type;
  if(type==='tool')return 'choice';  // a single tool decision is deferred against the choice threshold
  if(type!=='act')return type;
  if(q.base)return q.base;
  const keys=q.criteria&&!Array.isArray(q.criteria)?Object.keys(q.criteria):[];
  return keys.length&&keys.every(k=>k==='true'||k==='false')?'noul':'choice';
}
// why the model's certified thresholds do not hold for this answer (null: they do). The thresholds are certified on
// text decisions with the served option orders; a media answer ("text"), one fitted on other option orders or an act
// question shape the calibration was not validated for ("unvalidated") and uncalibrated probabilities get no claim.
function certificateGap(answer, entry) {
  if(entry?.kind==='comparison')return t('Comparison confidence is not calibrated');
  if(answer.calibrated===false)return t('this Cascade answer is not calibrated');
  if(entry?.calibration_warning)return t('calibration warning: {warning}',{warning:entry.calibration_warning});
  if(answer.calibration==='text')return t('the thresholds are certified on text decisions, not on media');
  if(answer.calibration==='unvalidated')return t(answer.type==='act'?'the calibration is not validated for this question shape':'the calibration was fitted on other option orders');
  if(answer.calibration!=null&&answer.calibration!=='validated')return t('calibration: {value}',{value:answer.calibration});
  if(entry?.attached_uncalibrated)return t('no active certified thresholds for this Attached model');
  if(uncalibrated(entry))return t('the probabilities are not calibrated');
  return null;
}
function automationBadge(answer,q,entry) {
  const type=decisionBase(answer,q);
  const gap=certificateGap(answer,entry);
  if(answer.deferred===true||typeof answer.max_error==='string'||gap)return `<span class="badge fit-tight" title="${esc(gap||t('this answer was deferred or its requested max_error is uncertified'))}">${t('Not certified for this answer — review')}</span>`;
  if(!entry||!['choice','noul','score'].includes(type)||answer.confidence==null)return '';
  const cert=entry.certified||{}, t1=cert['0.01']?.[type], t5=cert['0.05']?.[type];
  if(t1==null&&t5==null)return `<span class="muted">${t('No certificate for this type')}</span>`;
  const c=Number(answer.confidence), shown=t=>t==null?'—':Number(t).toFixed(4);
  const title=t('certified {type} thresholds: 1% error ≥ {one}, 5% error ≥ {five}',{type,one:shown(t1),five:shown(t5)});
  const [cls,text]=t1!=null&&c>=t1?['fit-fits',t('Automatable at 1% error')]:t5!=null&&c>=t5?['fit-tight',t('Automatable at 5% error')]:['fit-too_large',t('Below the certified thresholds — review')];
  return `<span class="badge ${cls}" title="${esc(title)}">${text}</span>`;
}
function calibrationChip(answer,entry) {
  if(answer.calibrated===false)return `<span class="badge fit-tight">${t('uncalibrated probabilities')}</span>`;
  const c=answer.calibration;
  if(entry?.attached_uncalibrated)return `<span class="badge fit-tight">${t('uncalibrated')}</span>`;
  if(c==='validated')return `<span class="badge fit-fits">${t('calibrated')}</span>`;
  if(c==='unvalidated')return `<span class="badge fit-tight">${t(answer.type==='act'?'calibration not validated for this question shape':'unvalidated — fitted on other option orders')}</span>`;
  if(c==='text')return `<span class="badge fit-tight">${t('fitted on text (media request)')}</span>`;
  if(c==='per decision')return `<span class="badge fit-unknown">${t('per decision')}</span>`;
  if(c==null&&uncalibrated(entry))return `<span class="badge fit-tight">${t('uncalibrated probabilities')}</span>`;
  return '';
}
// a task answer's `automated`: {max_error: true (use as is) | false (review) | null (no certificate for the task)}
function automatedChips(automated,entry,answer) {
  const hasCalibration=Boolean(entry&&(Object.keys(entry.certified||{}).length||Object.keys(entry.temperature_per_prim||{}).length||entry.calibration||entry.calibration_file||entry.selected_calibration||entry.shipped_calibration));
  if((answer&&(!hasCalibration||answer.deferred===true||answer.refused!=null||typeof answer.max_error==='string'||certificateGap(answer,entry)))||entry?.attached_uncalibrated||!automated||typeof automated!=='object')return '';
  return Object.entries(automated).map(([risk,v])=>{
    const at=`${(Number(risk)*100).toFixed(0)}%`;
    return v===true?`<span data-certification-evidence class="badge fit-fits" title="max_error ${esc(risk)}">${at}: ${t('automated')}</span>`:v===false?`<span data-certification-evidence class="badge fit-tight" title="max_error ${esc(risk)}">${at}: ${t('review')}</span>`:`<span data-certification-evidence class="badge fit-unknown" title="max_error ${esc(risk)}">${at}: ${t('no certificate')}</span>`;
  }).join(' ');
}
function safetyStrip(answer,q,entry) {
  const parts=[];
  if(Array.isArray(answer.answer_set))parts.push(`<span class="chip">${t('Answer set')}: ${esc(answer.answer_set.join(', '))}</span>`);
  if(typeof answer.abstain==='boolean')parts.push(`<span class="chip">${t('Abstain')}: ${answer.abstain?t('yes'):t('no')}</span>`);
  if(answer.coverage_note)parts.push(`<span class="reason">${esc(answer.coverage_note)}</span>`);
  if(answer.deferred===true)parts.push(`<span class="badge fit-too_large">${t('Deferred to a person')}</span>${answer.refused!=null?` <span class="muted"><code>refused</code>: ${esc(answer.refused)}</span>`:''}`);
  for(const evidence of [automationBadge(answer,q,entry),calibrationChip(answer,entry)])if(evidence)parts.push(`<span data-certification-evidence>${evidence}</span>`);
  parts.push(automatedChips(answer.automated,entry,answer));
  if(answer.answered_by){const names={first:t('first'),escalated:t('escalated'),fallback:t('fallback')};parts.push(`<span class="chip">${t('Answered by')} ${esc(names[answer.answered_by]??answer.answered_by)}</span>`);}
  const levels=entry?.kind==='cascade'?entry.levels:null;
  const inferred=levels?.length===2&&['first','escalated'].includes(answer.answered_by)?(answer.answered_by==='first'?1:2):null;
  const level=answer.level??(levels&&answer.answered_by==='fallback'?levels.length+1:inferred);
  const model=answer.model??(inferred?levels[inferred-1]?.model:null);
  if(level!=null)parts.push(`<span class="chip">${t('Cascade level')} ${esc(level)}</span>`);
  if(model)parts.push(`<span class="chip">${t('Answer model')} ${esc(model)}</span>`);
  const html=parts.filter(Boolean).join(' ');
  const reason=typeof answer.max_error==='string'?`<span class="reason">${esc(answer.max_error)}</span>`:'';
  return html||reason?`<div class="chips safety">${html}</div>${reason}`:'';
}
function resultBanners(entry,u) {
  let html=entry?.calibration_warning?`<div data-certification-evidence class="error-box">${esc(entry.calibration_warning)}</div>`:'';
  const truncated=u?.truncated;
  if(truncated)html+=`<div class="error-box">${t('State truncated to the context: dropped {dropped} of {total} tokens (kept {head} from the start, {tail} from the end)',{dropped:esc(truncated.dropped_tokens),total:esc(truncated.state_tokens),head:esc(truncated.head_tokens),tail:esc(truncated.tail_tokens)})}</div>`;
  return html;
}
const clamp01=v=>Math.max(0,Math.min(1,Number(v)||0));
// an option's description without what only repeats its key: "88412": "88412" → none, "4": "[4] Payment status" →
// "Payment status" (marked elements carry their badge number for the model)
const withoutKey=(text,k)=>{const tag=`[${k}]`;return text===String(k)||text===tag?'':text.startsWith(`${tag} `)?text.slice(tag.length+1):text;};
function labelOf(q,k) {
  const c=q.labels??q.criteria;
  return c&&typeof c==='object'&&!Array.isArray(c)&&c[k]!=null?withoutKey(textOf(c[k]),k)||null:null;
}
// probability bars, most probable first; `marked` = the keys drawn as chosen (default: the most probable)
function probBars(probs, q={}, marked=null) {
  const entries=Object.entries(probs||{}).sort((a,b)=>Number(b[1])-Number(a[1]));
  const chosen=marked??new Set(entries.length?[entries[0][0]]:[]);
  return entries.map(([k,v])=>{const p=clamp01(v), d=labelOf(q,k);return `<div class="prob ${chosen.has(k)?'winner':''}"><span title="${esc(d?`${k} · ${d}`:k)}">${esc(k)}${d?` · ${esc(d)}`:''}</span><div class="bar"><span style="width:${p*100}%"></span></div><strong>${(p*100).toFixed(1)}%</strong></div>`;}).join('');
}
const metaLine=text=>`<div class="answer-meta">${text}</div>`;
const confidenceLine=answer=>metaLine(`${t('Confidence')}: ${answer.confidence==null?'—':pct(answer.confidence)}`);
const chipList=(items,empty)=>items.length?`<div class="chips">${items.map(x=>`<span class="chip">${esc(x)}</span>`).join('')}</div>`:`<div class="muted">${esc(t(empty))}</div>`;
const headlineDiv=text=>`<div class="headline">${text}</div>`;
const RESULT_VIEWS={
  rank(a){
    const rows=(a.ranking||[]).map((r,i)=>`<tr><td>${i+1}</td><td><code>${esc(r.key)}</code></td><td>${r.score==null?'—':num(r.score,4)}</td><td>${r.choice==null?'—':num(r.choice,4)}</td><td>${r.yes==null?'—':num(r.yes,4)}</td></tr>`).join('');
    return metaLine(`${t('Top')}: ${esc(a.top)} · ${t('Candidates')}: ${esc(a.candidates)} · ${t('Requests')}: ${esc(a.requests)}`)+`<div class="table-wrap"><table class="mini-table"><thead><tr><th>${t('Rank')}</th><th>${t('Key')}</th><th>${t('Score')}</th><th>${t('Choice')}</th><th>${t('Yes')}</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  },
  multi(a,q){
    const sel=a.selected||[], objective=a.objective&&a.objective!=='threshold';
    const constraints=Object.entries(a.constraints_applied||{}).map(([k,v])=>`<span class="chip muted">${esc(k)}: ${esc(textOf(v))}</span>`).join('');
    return chipList(sel.map(k=>labelOf(q,k)?`${k} · ${labelOf(q,k)}`:k),'none selected')+metaLine(`${objective?`${t('expected {objective} score {score}',{objective:esc(a.objective),score:num(a.expected_score,3)})} · `:''}${t('set confidence {confidence}',{confidence:pct(a.set_confidence)})}${a.threshold!=null?` · ${t('threshold {value}',{value:esc(a.threshold)})}`:''}`)+(constraints?`<div class="chips">${constraints}</div>`:'')+probBars(a.probabilities,q,new Set(sel));
  },
  act(a,q){
    const costs=Object.entries(a.expected_costs||{}).sort((x,y)=>x[1]-y[1]);
    const table=costs.length?`<table class="mini-table"><thead><tr><th>${t('Action')}</th><th>${t('Expected cost')}</th></tr></thead><tbody>${costs.map(([k,v])=>`<tr${k===a.action?' class="chosen"':''}><td>${esc(k)}</td><td>${num(v,3)}</td></tr>`).join('')}</tbody></table>`:'';
    return headlineDiv(`${esc(a.action)}${a.deferred?` <span class="badge fit-too_large">${t('deferred')}</span>`:''}`)+confidenceLine(a)+table+metaLine(t('Most probable outcome: {answer}',{answer:esc(a.answer)}))+probBars(a.probabilities,q,new Set([a.answer]));
  },
  tool(a){
    const head=a.multi?chipList(a.tools||[],'no tool'):headlineDiv(esc(a.tool??t('no tool')));
    const ranking=a.ranking?`<ol class="ranking">${a.ranking.map(r=>`<li><code>${esc(r.tool)}</code> · ${pct(r.probability)}</li>`).join('')}</ol>`:'';
    return head+`<div class="chips"><span class="chip">${t('call')}: ${a.call?t('true'):t('false')}</span></div>`+metaLine(a.multi?t('set confidence {confidence}',{confidence:pct(a.set_confidence)}):`${t('Confidence')}: ${pct(a.confidence)}`)+ranking+probBars(a.probabilities,{},new Set(a.multi?a.tools||[]:[a.tool]));
  },
  classify(a,q){
    const multi=Array.isArray(a.labels);
    const head=multi?chipList(a.labels,'no label'):headlineDiv(`${esc(a.label)}${labelOf(q,a.label)?` · ${esc(labelOf(q,a.label))}`:''}`);
    return head+metaLine(multi?t('set confidence {confidence}',{confidence:pct(a.set_confidence)}):`${t('Confidence')}: ${pct(a.confidence)}`)+probBars(a.scores,q,new Set(multi?a.labels:[a.label]));
  },
  verify(a,q,entry){
    const claims=q.claims, text=k=>Array.isArray(claims)?claims[Number(k)]:claims?.[k];
    const verdict=v=>`<span class="badge ${v==='supported'?'fit-fits':v==='contradicted'?'fit-too_large':'fit-tight'}">${esc(t(v))}</span>`;
    const rows=Object.entries(a.claims||{}).map(([k,c])=>`<tr><td><code>${esc(k)}</code> ${esc(textOf(text(k)??''))}</td><td>${verdict(c.verdict)}</td><td>${pct(c.confidence)}</td><td>${automatedChips(c.automated,entry,a)}</td></tr>`).join('');
    return `<div class="table-wrap"><table class="mini-table"><thead><tr><th>${t('Claim')}</th><th>${t('Verdict')}</th><th>${t('Confidence')}</th><th>${t('Automated')}</th></tr></thead><tbody>${rows}</tbody></table></div>`+metaLine(t('All supported: {answer}',{answer:a.all_supported?t('yes'):t('no')})+((a.not_supported||[]).length?` · ${t('not supported: {items}',{items:esc(a.not_supported.join(', '))})}`:''));
  },
  compress(a){
    return `<pre class="compressed">${esc(a.compressed)}</pre>`+metaLine(t('kept {kept} of {total} {unit}s · {compressed}/{original} chars ({ratio})',{kept:(a.kept||[]).length,total:(a.units||[]).length,unit:esc(a.unit),compressed:esc(a.compressed_chars),original:esc(a.original_chars),ratio:esc(a.ratio)}));
  },
  extract(a,q,entry){
    const rows=Object.entries(a.fields||{}).map(([path,f])=>`<tr><td><code>${esc(path)}</code></td><td>${esc(f.value==null?'—':textOf(f.value))}${f.error?`<span class="reason">${esc(f.error)}</span>`:''}</td><td>${pct(f.confidence)}</td><td>${esc(f.source)}</td><td>${automatedChips(f.automated,entry,a)}</td></tr>`).join('');
    return `<div class="table-wrap"><table class="mini-table"><thead><tr><th>${t('Field')}</th><th>${t('Value')}</th><th>${t('Confidence')}</th><th>${t('Source')}</th><th>${t('Automated')}</th></tr></thead><tbody>${rows}</tbody></table></div><details><summary>${t('data')}</summary><pre>${esc(JSON.stringify(a.data,null,2))}</pre></details>`;
  },
};
function decisionView(name, a, q) {
  const headline=resultHeadline(name,a,q);
  return (headline?headlineDiv(esc(headline)):'')+confidenceLine(a)+probBars(a.probabilities,q);
}
// the request's state with spans marked: evidence of decisions, kept / dropped compress units, extracted fields
function sourceSpans(answers, request) {
  const spans=[];
  for(const [name,a] of Object.entries(answers||{})) {
    if(!a||typeof a!=='object')continue;
    (Array.isArray(a.evidence)?a.evidence:[]).forEach(e=>spans.push({start:e.start,end:e.end,kind:'evidence',label:name,probability:e.probability}));
    if(a.type==='compress'){const kept=new Set(a.kept||[]);(a.units||[]).forEach((u,i)=>spans.push({...u,kind:kept.has(i)?'kept':'dropped',label:`${name} · ${a.unit} ${i}`}));}
    if(a.type==='extract')Object.entries(a.fields||{}).forEach(([path,f])=>{if(Number.isInteger(f.start)&&Number.isInteger(f.end))spans.push({start:f.start,end:f.end,kind:'field',label:`${name} · ${path}`,probability:f.confidence});});
  }
  return spans.filter(s=>Number.isInteger(s.start)&&Number.isInteger(s.end)&&s.end>s.start);
}
function renderSource(state, spans) {
  const accepted=[];
  for(const s of [...spans].sort((a,b)=>(Number(b.probability)||0)-(Number(a.probability)||0)))  // overlaps: the more probable span
    if(!accepted.some(x=>s.start<x.end&&x.start<s.end))accepted.push(s);
  accepted.sort((a,b)=>a.start-b.start);
  let html='', at=0;
  for(const s of accepted) {
    const title=`${s.label}${s.probability==null?'':` · ${pct(s.probability)}`}`, text=esc(state.slice(s.start,s.end));
    html+=esc(state.slice(at,s.start))+`<mark class="${s.kind}" title="${esc(title)}">${s.kind==='dropped'?`<s>${text}</s>`:text}</mark>`; at=s.end;
  }
  html+=esc(state.slice(at));
  const kinds=[...new Set(accepted.map(s=>s.kind))];
  return `<div class="source-view"><div class="section-head"><strong>${t('Source')}</strong><span class="chips">${kinds.map(k=>`<mark class="${k}">${esc(t(k))}</mark>`).join(' ')}</span></div><pre class="source">${html}</pre></div>`;
}
// the probabilities of a choice over the boxes of its options in an image (bundled examples carry the boxes); the
// colours are fixed (app.css .image-source): the image is the background in both themes
function imageSources(answers, request, mediaSnapshot=selectedMedia) {
  return mediaSnapshot.map((item,i)=>({item,i}))
    .filter(({item,i})=>item?.kind==='image'&&validElementGeometry(item.elements)&&request.media?.[i]?.data===item.data&&answers?.[item.elements.question]?.probabilities)
    .map(({item})=>{
      const {question,boxes,size:[w,h]}=item.elements, a=answers[question], probs=a.probabilities, chosen=String(a.choice??a.answer??'');
      const badge=Math.max(20,Math.min(32,w/28));  // the painted badge's size (elements.js): labels start after it
      const rects=Object.entries(boxes).map(([k,[x,y,bw,bh]])=>{
        const p=Number(probs[k])||0, win=k===chosen;
        return `<rect class="${win?'chosen':''}" x="${x}" y="${y}" width="${bw}" height="${bh}" fill-opacity="${(0.08+0.5*p).toFixed(3)}"><title>${esc(k)} · ${pct(p)}</title></rect><text x="${x+badge+6}" y="${Math.max(16,y-4)}">${esc(k)} · ${pct(p)}</text>`;
      }).join('');
      return `<div class="source-view image-source"><div class="section-head"><strong>${t('Image · {question}',{question:esc(question)})}</strong><span class="chips"><span class="chip">${t('element probabilities')}</span></span></div><svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${t('Element probabilities over {name}',{name:esc(item.file.name)})}"><image href="data:${esc(item.file.type)};base64,${esc(item.data)}" width="${w}" height="${h}"/>${rects}</svg></div>`;  // not the blob URL: it is revoked when the media change
    }).join('');
}
// thinking (basal/think.py): readout 2 after the reasoning, with the answer it replaced
function thinkBlock(a) {
  const think=a.think, used=a.meta?.think;
  if(think?.skipped)return `<div class="chips"><span class="chip muted">${t('thinking skipped ({reason})',{reason:esc(think.skipped)})}</span></div>`;
  if(!think||think.tokens==null)return used?`<div class="chips"><span class="chip muted">${t('no reasoning')}</span></div>`:'';
  return `<div class="think-block"><span class="chip">${t('reasoned')}</span> ${esc(think.tokens)} ${t('tokens')} · ${num(think.ms,0)} ms · <span data-certification-evidence>${t('calibration')} ${esc(t(think.calibration??'—'))}; </span>${t('without thinking')}: ${pct(think.no_think?.confidence)}${think.text?`<details><summary>${t('Reasoning')}</summary><pre>${esc(think.text)}</pre></details>`:''}</div>`;
}
function modelEvidenceStamp(id) {
  const m=(statusCache?.models||[]).find(item=>item.id===id);
  return JSON.stringify(m?[m.id,m.state,m.generation,m.mode,m.options,m.uncalibrated,m.restart_required,m.entry?.certified,m.entry?.temperature_per_prim,m.entry?.calibration,m.entry?.calibration_file,m.entry?.calibration_warning,m.entry?.adapter,m.entry?.orders,m.entry?.layout,m.entry?.context]:null);
}
function invalidateModelEvidence(node) {
  if(!node?.hasChildNodes()||!node.dataset.evidenceModel||node.dataset.evidenceStale||node.dataset.evidenceStamp===modelEvidenceStamp(node.dataset.evidenceModel))return;
  node.querySelectorAll('[data-certification-evidence]').forEach(element=>element.remove());
  const notice=document.createElement('p');notice.className='reason evidence-stale';notice.textContent=t('Calibration or model state changed; previous certification evidence is no longer current.');
  node.prepend(notice);node.dataset.evidenceStale='1';
}
function inspectBlockedReason(id) {
  const variant=modelData.find(m=>m.id===id);
  return variant?.attached||String(id||'').startsWith('attached/')?t(variant?.inspect_reason||'attached models cannot be inspected'):null;
}
function renderResults(data, request, mediaSnapshot=selectedMedia, evidenceStamp=modelEvidenceStamp(request.model)) {
  const answers=data?.answers || data || {}, entry=modelEntry(request.model); let html='';
  for(const [name,answer] of Object.entries(answers)) {
    const q=request.questions?.[name]||{};
    html+=(data?.usage?.skipped||[]).includes(name)?`<article class="answer"><h3>${esc(name)}</h3><span class="badge fit-tight">${t('Skipped')}</span></article>`:DecisionTools.answerPanel(name,answer,q,entry);
  }
  const spans=typeof request.state==='string'?sourceSpans(answers,request):[];
  const u=data?.usage, mediaUsage=u?.media;
  const mediaSummary=mediaUsage?` · ${t('Media')}: ${esc(mediaUsage.images??0)} ${t('images')}, ${esc(mediaUsage.audio??0)} ${t('audio')}, ${esc(mediaUsage.media_tokens??0)} ${t('tokens')}`:'';
  const thinkUsage=u?.think_questions!=null?` · ${t('Thought on')}: ${esc(u.think_questions)} · ${t('Output tokens')}: ${esc(u.output_tokens??0)}`:'';
  const extraUsage=[['branches',u?.branches],['second_order_branches',u?.second_order_branches],['lane',u?.lane]].filter(([,v])=>v!=null).map(([k,v])=>`${k}: ${esc(v)}`).join(' · ');
  const usage=u?`<div class="answer-meta">${t('Latency')}: ${esc(u.latency_ms??'—')} ms · ${t('Input tokens')}: ${esc(u.input_tokens??'—')} · ${t('Questions')}: ${esc(u.questions??'—')}${extraUsage?` · ${extraUsage}`:''}${mediaSummary}${thinkUsage}</div>`:'';
  const meter=u&&entry?.context?`<div class="answer-meta">${t('Longest prompt')} ${esc(u.longest_prompt_tokens??'—')} / ${esc(entry.context.limit??'—')} ${t('tokens')} · ${t('policy')} ${esc(entry.context.overflow)}</div>`:'';
  const inspectReason=inspectBlockedReason(request.model);
  $('#results').innerHTML=`<div class="section-head"><strong>${esc(request.model||'')}</strong>${html&&!request.media&&entry?.kind!=='cascade'?(inspectReason?`<span class="reason">${esc(inspectReason)}</span>`:`<button type="button" id="inspectDecision">${t('Inspect this decision')}</button>`):''}</div>`+resultBanners(entry,u)+(html ? usage+meter+html+(spans.length?renderSource(request.state,spans):'')+imageSources(answers,request,mediaSnapshot) : `<div class="empty">${t('No answers returned.')}</div>`);
  const results=$('#results');results.dataset.evidenceModel=request.model||'';results.dataset.evidenceStamp=evidenceStamp;delete results.dataset.evidenceStale;invalidateModelEvidence(results);
  const inspectButton=$('#inspectDecision'); if(inspectButton)inspectButton.onclick=()=>inspectDecision(request);
  $('#rawResponse').textContent=JSON.stringify(data,null,2); $('#rawDetails').hidden=false;
}
function showDecideError(message) { $('#decideError').textContent=message; $('#decideError').hidden=false; }
// Engine formats question names with Python repr, choosing double quotes when that avoids escaping a single quote.
function engineName(name) {
  const quote=name.includes("'")&&!name.includes('"')?'"':"'";
  const escaped=name.replace(/[\\'"\x00-\x1f\x7f]/g,c=>{
    if(c===quote||c==='\\')return '\\'+c;
    if(c==='\n')return '\\n';if(c==='\r')return '\\r';if(c==='\t')return '\\t';
    return c.charCodeAt(0)<32||c.charCodeAt(0)===127?`\\x${c.charCodeAt(0).toString(16).padStart(2,'0')}`:c;
  });
  return quote+escaped+quote;
}
function showQuestionErrors(detail, request) {
  const rankError=detail==='rank questions do not take media'||/^\d+ rank candidates in this request, more than the \d+ this server takes per request \(basal-serve --rank-max-candidates\)$/.test(detail)||detail==='a rank request is longer than the context (--context-overflow truncate would cut its list); lower chunk';
  document.querySelectorAll('.question').forEach(card=>{
    const name=$('.q-name',card).value, quoted=engineName(name);
    const named=detail.startsWith("question "+quoted+":")||(detail.includes("cycle among")&&detail.includes(quoted));
    if(named||(rankError&&request.questions?.[name]?.type==='rank')){const box=$('.q-error',card);box.textContent=detail;box.hidden=false;}
  });
}
async function sendDecision() {
  if(recording){showDecideError(t('Finish recording before sending.'));return;}
  $('#decideError').hidden=true; $('#results').innerHTML='';
  document.querySelectorAll('.q-error').forEach(box=>{box.hidden=true;box.textContent='';});
  let request;const jsonMode=$('#editJsonToggle').checked;
  try { request=jsonMode?JSON.parse($('#requestJson').value):buildRequest(); }
  catch(e) { showDecideError(jsonMode?t('Invalid JSON: {message}',{message:e.message}):e.message);if(!jsonMode)$('.q-name:invalid')?.reportValidity();return; }
  if(!request||typeof request!=='object'||Array.isArray(request)) { showDecideError(t('The request must be a JSON object.')); return; }
  if(!jsonMode){
    const invalid=[...document.querySelectorAll('.question')].filter(card=>card._error);
    if(invalid.length){showDecideError(invalid.map(card=>`${$('.q-name',card).value||t('question')}: ${card._error}`).join('\n'));return;}
  }
  const limitError=window.BasalUI.toolBudgetError(request, selectedModel); if(limitError){showDecideError(limitError);return;}
  request.model=selectedModel;
  const unsupported=[...new Set((Array.isArray(request.media)?request.media:[]).map(m=>m?.type))].filter(k=>['image','audio'].includes(k)&&!loadedMedia.includes(k));
  if(unsupported.length){showDecideError(t('{model} does not take {media}. Remove the media, or load a basal-omni model with "Load with media" and select it.',{model:shortName(selectedModel||t('This model')),media:mediaTitle(unsupported)}));return;}
  const withEvidence=Array.isArray(request.media)&&request.media.length?Object.entries(request.questions||{}).filter(([,q])=>q?.evidence).map(([name])=>name):[];
  if(withEvidence.length){showDecideError(t('Evidence spans are read from the state\'s text, so a request with media cannot have them: turn off "Evidence spans" on {questions}, or remove the media.',{questions:withEvidence.join(', ')}));return;}
  if($('#editJsonToggle').checked)$('#requestJson').value=JSON.stringify(request,null,2);
  $('#sendButton').disabled=true;
  const mediaSnapshot=(Array.isArray(request.media)?request.media:[]).map(media=>{const item=selectedMedia.find(current=>current.data===media?.data);return item?{kind:item.kind,data:item.data,file:item.file,elements:item.elements}:null;});
  const evidenceStamp=modelEvidenceStamp(request.model);
  try { const response=await withPending('decision',()=>api('/api/decide',{method:'POST',body:JSON.stringify(request)})); renderResults(response,request,mediaSnapshot,evidenceStamp); }
  catch(e) {
    if(e.status===422&&!jsonMode)showQuestionErrors(String(e.detail||''),request);
    showDecideError(e.message);
  }
  finally { $('#sendButton').disabled=Boolean(recording); }
}
$('#refreshModels').addEventListener('click',()=>loadModels(true));
$('#recommendationBackend').onchange=event=>{recommendationBackend=event.target.value;loadModels();};
$('#saveModelsDir').addEventListener('click',()=>saveModelsDir($('#modelsDir').value));
$('#defaultModelsDir').addEventListener('click',()=>saveModelsDir(null));
let catalogData=null;
const originalRenderModels=renderModels;
renderModels=function(data){catalogData=data; originalRenderModels(data);};
function rerenderFilters(){if(catalogData&&catalogData.recommendation_backend===recommendationBackend) originalRenderModels(catalogData);}
$('#olderToggle').addEventListener('change',rerenderFilters);
['modelSearch','modelDownloadFilter','modelLoadFilter','modelCompatibilityFilter','modelRunAvailabilityFilter','modelFitFilter'].forEach(id=>{$(`#${id}`).addEventListener(id==='modelSearch'?'input':'change',rerenderFilters);});
function clearModelFilters(){
  $('#modelSearch').value=''; $('#modelDownloadFilter').value=''; $('#modelLoadFilter').value='';
  $('#modelCompatibilityFilter').value=''; $('#modelRunAvailabilityFilter').value='available'; $('#modelFitFilter').value='';
  setChecked($('#olderToggle'),false);
  backendModelFilter=null; $('#backendModelFilterNotice').hidden=true;
  rerenderFilters(); $('#modelSearch').focus();
}
$('#clearModelFilters').addEventListener('click',clearModelFilters);
document.addEventListener('click',event=>{if(event.target.closest('[data-clear-model-filters]'))clearModelFilters();});
$('#addQuestion').addEventListener('click',()=>addQuestion());
$('#stateInput').addEventListener('input',()=>{if(!applyingFetch)$('#stateInput')._requestState=undefined;syncRequest();});
$('#editJsonToggle').addEventListener('change',()=>{
  if($('#editJsonToggle').checked){
    try {$('#requestJson').value=JSON.stringify(buildRequest(),null,2);showMediaError();}
    catch(error){setChecked($('#editJsonToggle'),false);showMediaError(error.message);return;}
  }
  else{
    let request;
    try{request=JSON.parse($('#requestJson').value);}
    catch(e){showMediaError(t('Invalid request JSON: {message}',{message:e.message}));setChecked($('#editJsonToggle'),true);return;}
    if(!request||typeof request!=='object'||Array.isArray(request)){showMediaError(t('request JSON must be an object'));setChecked($('#editJsonToggle'),true);return;}
    showMediaError();
    const meta=elementPresetData(),media=Array.isArray(request.media)?request.media:[];
    const names=media.map(item=>selectedMedia.find(current=>current.data===item?.data)?.file.name);
    const marks=meta.marked.flatMap(record=>{const index=media.findIndex(item=>item?.data===record.markedData);return index<0?[]:[{...record,index}];});
    if(!setRequest(request,names,replayLocked))restorePresetMediaFallback(request,names);
    restoreElementMarks(marks);
  }
  $('#editJsonArea').hidden=!$('#editJsonToggle').checked;$('#builder').hidden=$('#editJsonToggle').checked;
  renderStateEstimate();
});
$('#mediaInput').addEventListener('change',event=>selectMedia(Array.from(event.target.files||[])));
$('#mediaDetail').addEventListener('change',()=>syncRequest());
$('#factsToggle').addEventListener('change',()=>syncRequest(false,REQUEST_OPTION_KEYS));
$('#langSelect').addEventListener('change',()=>syncRequest(false,REQUEST_OPTION_KEYS));
['#thinkSelect','#thinkTextToggle','#earlyExitSelect'].forEach(s=>$(s).addEventListener('change',()=>syncRequest(false,REQUEST_OPTION_KEYS)));
$('#mediaLightboxClose').addEventListener('click',()=>$('#mediaLightbox').close());
$('#mediaLightbox').addEventListener('click',e=>{if(e.target===$('#mediaLightbox'))$('#mediaLightbox').close();});
window.addEventListener('beforeunload',()=>{cancelRecording();selectedMedia.forEach(item=>URL.revokeObjectURL(item.url));});
addQuestion();
$('#sendButton').addEventListener('click',sendDecision);
function connectionEndpoint(useActive=true) {
  const settings=serveData.settings, serving=statusCache?.serving;
  if (useActive&&serving?.url) return serving.url;
  const host=settings.host==='0.0.0.0'?(serveData.lan_ip||location.hostname):'127.0.0.1';
  return `http://${host}:${settings.port}`;
}
function renderConnect() {
  if(serveData){  // the snippets need /api/serve; the tab wiring below always runs (a key press may come first)
  const settings=serveData.settings, serving=statusCache?.serving;
  const endpoint=connectionEndpoint(), name=selectedModel||readyModels()[0]?.id||'model-id';
  const requireKey=serving?serving.require_key:settings.require_key, mcp=serving?serving.mcp:settings.mcp;
  const key=requireKey?'<your key>':null, auth=key?` -H 'Authorization: Bearer ${key}'`:'';
  const mcpHttp=serving?.running&&mcp
    ?JSON.stringify({mcpServers:{basal:{url:`${endpoint}/mcp`,...(key?{headers:{Authorization:`Bearer ${key}`}}:{})}}},null,2)
    :'';
  const snippets={
    curl:`curl -X POST ${endpoint}/v1/systemone -H 'Content-Type: application/json'${auth} -d '{"model":"${name}","state":"...","questions":{"route":{"type":"choice","instructions":"Choose a route","criteria":{"sales":"sales","support":"support"}}}}'

curl -X POST ${endpoint}/v1/decisions -H 'Content-Type: application/json'${auth} -d '{"model":"${name}","input":"...","questions":[{"type":"choice","name":"route","instructions":"Choose a route","choices":[{"value":"sales"},{"value":"support"}]}]}'`,
    python:`import httpx

response = httpx.post("${endpoint}/v1/systemone", json={
    "model": "${name}",
    "state": "...",
    "questions": {"route": {"type": "choice", "instructions": "Choose a route",
                            "criteria": {"sales": "sales", "support": "support"}}},
}${key?`, headers={"Authorization": "Bearer ${key}"}`:''})
print(response.json())`,
    typesafe:`export TYPESAFE_BASE_URL=${endpoint}
export TYPESAFE_API_KEY=${key||'local'}
export TYPESAFE_DEFAULT_MODEL=${name}
export NO_PROXY=localhost,127.0.0.1`,
    openai:`from openai import OpenAI

client = OpenAI(base_url="${endpoint}/v1", api_key="${key||'local'}")
decision = client.decisions.create(
    model="${name}",
    input="...",
    questions=[{"type": "choice", "instructions": "Choose a route",
                "choices": [{"value": "sales"}, {"value": "support"}]}],
)`,
    litellm:`model_list:
  - model_name: ${name}
    litellm_params:
      model: hosted_vllm/${name}
      api_base: ${endpoint}
      api_key: ${key||'local'}`,
  };
  $('#connectCurl').textContent=snippets.curl;
  $('#connectPython').textContent=snippets.python;
  $('#connectTypesafe').textContent=snippets.typesafe;
  $('#connectOpenai').textContent=snippets.openai;
  $('#connectLitellm').textContent=snippets.litellm;
  $('#connectMcp').textContent=mcpHttp;
  $('#mcpEndpoint').textContent=mcpHttp?`${endpoint}/mcp`:t('Saved MCP URL (pending until MCP is enabled and the server is restarted): {url}',{url:`${connectionEndpoint(false)}/mcp`});
  $('#mcpAvailability').textContent=serveData.mcp_available?t('The optional MCP extra is installed.'):t('The optional MCP extra is missing.');
  $('#mcpHint').textContent=serveData.mcp_available?t('Save MCP settings, then restart the API server to apply changes.'):t('Install MCP with uv sync --extra mcp from source, uv pip install "basal-ui[mcp]" in a venv, or uv tool install --with "basal-ui[mcp]" basal-ui; then restart basal-ui.');
  $('#mcpClient').hidden=!serveData.mcp_available;
  $('#mcpConnectHint').textContent=mcpHttp?'':t('Start the API server with MCP enabled to use this example.');
  $('#mcpConnectHint').hidden=!serveData.mcp_available||Boolean(mcpHttp);
  $('#copyMcpConnect').disabled=!mcpHttp;
  $('#copyServeConnect').disabled=false;
  $('#runningServerNote').hidden=!statusCache?.serving?.restart_required;
  }
  $('#connectTabs').querySelectorAll('[data-connect]').forEach(tab=>{
    const active=tab.dataset.connect===connectTab;
    tab.classList.toggle('active',active); tab.setAttribute('aria-selected',String(active));tab.tabIndex=active?0:-1;
    const panel=document.querySelector(`[data-connect-panel="${tab.dataset.connect}"]`);
    if(panel){panel.id=`connectPanel${tab.dataset.connect[0].toUpperCase()}${tab.dataset.connect.slice(1)}`;panel.setAttribute('role','tabpanel');panel.setAttribute('aria-labelledby',tab.id||`connectTab${tab.dataset.connect[0].toUpperCase()}${tab.dataset.connect.slice(1)}`);panel.tabIndex=0;panel.hidden=!active;tab.id||= `connectTab${tab.dataset.connect[0].toUpperCase()}${tab.dataset.connect.slice(1)}`;tab.setAttribute('aria-controls',panel.id);}
  });
  window.RequestCode.connectionChanged();
}

// the endpoint line of the API server card: where the API answers now, and whether saved settings await a restart
function renderServeStatus(status) {
  const serving=status?.serving;
  const restart=serving?.restart_required?`<span class="badge fit-tight">${t('Restart to apply')}</span>`:'';
  const text=$('#serveStatus .serve-status-text');
  text.innerHTML=serving
    ?`${serving.url?`<span class="mono">${esc(serving.url)}</span>`:`<span>${t('Not running')}</span>`} <span class="chip">${tp(serving.models?.length??0,'{n} model','{n} models')}</span>${serving.require_key?` <span class="chip">${t('key required')}</span>`:''}${serving.mcp?` <span class="chip">${t('mcp')}</span>`:''}${serving.error?` <span class="reason">${esc(serving.error)}</span>`:''} ${restart}`
    :`<span>${t('Only this app can reach the models')}</span>`;
  $('#restartServe').disabled=!(serveData?.settings?.enabled||serving?.running);
  renderConnect();
}
async function loadServe(){
  try{
    serveData=await api('/api/serve');
    const s=serveData.settings;
    setChecked($('#serveEnabled'),s.enabled); $('#servePort').value=s.port; setChecked($('#serveRequireKey'),s.require_key);
    $('#serveMaxLen').value=s.max_len; $('#serveCors').value=s.cors_origins.join('\n'); $('#serveLog').value=s.log_decisions;
    setChecked($('#serveMcp'),s.mcp); $('#serveMcp').disabled=!serveData.mcp_available; $('#mcpHint').textContent=serveData.mcp_hint||'';
    setChecked($('#autoLoad'),serveData.auto_load); serveHost=s.host;
    $('#serveLoopback').classList.toggle('active',serveHost==='127.0.0.1');$('#serveLoopback').setAttribute('aria-pressed',String(serveHost==='127.0.0.1'));
    $('#serveLan').classList.toggle('active',serveHost==='0.0.0.0');$('#serveLan').setAttribute('aria-pressed',String(serveHost==='0.0.0.0'));
    $('#serveWarning').hidden=s.host!=='0.0.0.0'||s.require_key;
    renderServeStatus(statusCache);
    $('#serveKeys').innerHTML=serveData.keys.map(k=>`<div class="disk-row"><span class="disk-info">${esc(k.name)} · ${esc(k.prefix)} · ${t('created')} ${esc(new Date(k.created*1000).toLocaleString())} · ${t('last used')} ${k.last_used?esc(new Date(k.last_used*1000).toLocaleString()):t('never')}</span><button type="button" data-revoke="${esc(k.name)}">${t('Revoke')}</button></div>`).join('')||`<p class="muted">${t('No API keys created.')}</p>`;
    $('#serveKeys').querySelectorAll('[data-revoke]').forEach(button=>button.addEventListener('click',async()=>{
      if(await confirmDialog({title:t('Revoke API key?'),description:t('{key} will no longer be able to access this server.',{key:button.dataset.revoke}),confirmLabel:t('Revoke'),destructive:true})){
        try{await api(`/api/serve/keys/${encodeURIComponent(button.dataset.revoke)}`,{method:'DELETE'});toast(t('API key revoked'));await loadServe();}
        catch(error){showServeError(error.message);toast(error.message,'error');}
      }
    }));
    $('#serveError').hidden=true;
    renderConnect();
  }catch(error){showServeError(error.message);}
}
function showServeError(message) { $('#serveError').textContent=message; $('#serveError').hidden=!message; }
$('#serveLoopback').onclick=()=>{serveHost='127.0.0.1';$('#serveWarning').hidden=true;$('#serveLoopback').classList.add('active');$('#serveLoopback').setAttribute('aria-pressed','true');$('#serveLan').classList.remove('active');$('#serveLan').setAttribute('aria-pressed','false');};
$('#serveLan').onclick=()=>{serveHost='0.0.0.0';$('#serveWarning').hidden=$('#serveRequireKey').checked;$('#serveLan').classList.add('active');$('#serveLan').setAttribute('aria-pressed','true');$('#serveLoopback').classList.remove('active');$('#serveLoopback').setAttribute('aria-pressed','false');};
$('#serveLoopback').setAttribute('aria-pressed','true');$('#serveLan').setAttribute('aria-pressed','false');
$('#serveRequireKey').addEventListener('change',()=>{$('#serveWarning').hidden=serveHost!=='0.0.0.0'||$('#serveRequireKey').checked;if(serveData)renderConnect();});
$('#connectTabs').querySelectorAll('[data-connect]').forEach(button=>button.addEventListener('click',()=>{connectTab=button.dataset.connect;renderConnect();}));
$('#connectTabs').addEventListener('keydown',event=>{const tabs=[...$('#connectTabs').querySelectorAll('[data-connect]')],current=tabs.indexOf(event.target);if(current<0)return;let next;if(event.key==='ArrowRight')next=(current+1)%tabs.length;else if(event.key==='ArrowLeft')next=(current-1+tabs.length)%tabs.length;else if(event.key==='Home')next=0;else if(event.key==='End')next=tabs.length-1;else return;event.preventDefault();connectTab=tabs[next].dataset.connect;renderConnect();tabs[next].focus();});
$('#connectTabs').querySelectorAll('[data-connect]').forEach(tab=>{
  const suffix=tab.dataset.connect[0].toUpperCase()+tab.dataset.connect.slice(1),panel=document.querySelector(`[data-connect-panel="${tab.dataset.connect}"]`),active=tab.dataset.connect===connectTab;
  tab.id=`connectTab${suffix}`;tab.tabIndex=active?0:-1;tab.setAttribute('aria-selected',String(active));
  if(panel){panel.id=`connectPanel${suffix}`;panel.setAttribute('role','tabpanel');panel.setAttribute('aria-labelledby',tab.id);panel.tabIndex=0;panel.hidden=!active;tab.setAttribute('aria-controls',panel.id);}
});
$('#saveServe').onclick=async()=>{
  try{
    await api('/api/serve',{method:'PUT',body:JSON.stringify({
      enabled:$('#serveEnabled').checked,host:serveHost,port:Number($('#servePort').value),
      require_key:$('#serveRequireKey').checked,max_len:Number($('#serveMaxLen').value),
      cors_origins:$('#serveCors').value.split('\n').map(value=>value.trim()).filter(Boolean),
      log_decisions:$('#serveLog').value,mcp:$('#serveMcp').checked
    })});
    showServeError(''); await loadServe(); await refreshStatus();
    toast(statusCache?.serving?.restart_required?t('Settings saved — restart the server to apply'):t('Settings saved'));
  }catch(error){showServeError(error.message);toast(error.message,'error');}
};
$('#createKey').onclick=async()=>{
  try{
    const key=await api('/api/serve/keys',{method:'POST',body:JSON.stringify({name:$('#newKeyName').value})});
    $('#newKeySecret').innerHTML=`<code>${esc(key.key)}</code><p>${t('Copy it now: it is not shown again.')}</p><button type="button" id="copyNewKey">${t('Copy')}</button>`;
    $('#newKeySecret').hidden=false; $('#copyNewKey').onclick=()=>copyText(key.key,t('API key copied'));
    $('#newKeyName').value=''; await loadServe(); toast(t('API key created'));
  }catch(error){showServeError(error.message);toast(error.message,'error');}
};
$('#restartServe').onclick=async()=>{try{await api('/api/serve/restart',{method:'POST'});toast(t('API server restarted'));await refreshStatus();}catch(e){showServeError(e.message);toast(e.message,'error');}};
async function copyText(text, success=t('Copied to clipboard')) {
  try { await navigator.clipboard.writeText(text); }
  catch {
    const area=document.createElement('textarea'); area.value=text; area.style.position='fixed'; area.style.opacity='0';
    document.body.append(area);
    let copied=false;
    try { area.select(); copied=document.execCommand('copy'); }
    catch {}
    finally { area.remove(); }
    if(!copied) { toast(t('Copy failed — select the text and copy manually'),'error'); return false; }
  }
  toast(success);
  return true;
}
$('#copyServeUrl').onclick=()=>copyText(connectionEndpoint(),t('Endpoint copied'));
$('#copyServeConnect').onclick=()=>copyText($(`[data-connect-panel="${connectTab}"] code`).textContent,t('Snippet copied'));
$('#copyMcpConnect').onclick=()=>copyText($('#connectMcp').textContent,t('Snippet copied'));
// Several models: status rows, memory bar, statistics, benchmarks, History and Logs views.
let statsData={models:{},benchmarks:{}}, statsSignature='', benchSignature='', benchRunning=false;
let historyAfter=null, historyBefore=null, historySource='', historyTimer=null, historyDebounce=null, historyRows=new Map(), historyBrowsingOlder=false;
let logSource='basal-ui', logAfter=0, logGeneration=null, logTimer=null, logSequence=0, shownHash=null;
const HISTORY_LIVE_MAX=500;
const historyOpen=new Map();
const readyModels=()=>(statusCache?.models||[]).filter(m=>m.state==='ready');
const pct=v=>v==null?'—':`${(Number(v)*100).toFixed(1)}%`;
const num=(v,digits=1)=>v==null?'—':Number(v).toFixed(digits);
const shortName=id=>String(id).split('/').pop();
const clock=ts=>new Date(ts*1000).toLocaleTimeString([], {hour12:false});
let pendingActions=0, pendingDecisions=0, initialLoading=false;
function setPendingStatus(text=''){const status=$('#pendingStatus');if(status.textContent!==text)status.textContent=text;}
function updatePendingStatus(){
  const status=$('#pendingStatus'),activeDialog=document.activeElement?.closest('dialog[open]');
  const dialog=pendingActions?activeDialog||document.querySelector('dialog[open]'):null;
  setPendingStatus(pendingDecisions?t('Sending a Decision…'):pendingActions?t('Working…'):initialLoading?t('Loading basal-ui…'):'');
  if(dialog){if(status.parentElement!==dialog)dialog.prepend(status);status.classList.add('in-dialog');}
  else if(status.parentElement!==$('#main-content')){$('#main-content').prepend(status);status.classList.remove('in-dialog');}
}
async function withPending(action,fn){
  pendingActions++;
  if(action==='decision')pendingDecisions++;
  updatePendingStatus();
  try{return await fn();}finally{pendingActions--;if(action==='decision')pendingDecisions--;updatePendingStatus();}
}
async function act(fn){try{await withPending('',fn);}catch(e){toast(e.message,'error');}}
document.addEventListener('focusin',event=>{if(pendingActions&&event.target.closest('dialog[open]'))updatePendingStatus();});
document.addEventListener('close',()=>{if(pendingActions)updatePendingStatus();},true);

function comparisonBadge(){return `<details class="comparison-badge"><summary class="badge">${t('Comparison')}</summary><p>${t('External model for comparison; confidence is not calibrated.')}</p></details>`;}
let decisionServerSignature='';
function renderDecisionServers(status){
  const servers=status.decision_servers||[], models=status.models||[];
  const signature=JSON.stringify([servers,models.filter(m=>m.kind==='comparison').map(m=>[m.id,m.state])]);
  if(signature===decisionServerSignature)return;
  decisionServerSignature=signature;
  $('#decisionServerList').innerHTML=servers.length?servers.map(server=>`<div class="disk-row"><div class="disk-info"><strong>${esc(server.name)}</strong> <span class="badge">${esc(t(server.state))}</span><div class="muted">${esc(server.url)}</div><div>${models.filter(m=>m.entry?.server===server.id).map(m=>`<div>${esc(m.entry?.upstream_model||m.id)} ${comparisonBadge()}</div>`).join('')||t('No models reported')}</div></div><button type="button" data-detach-server="${esc(server.id)}">${t('Detach')}</button></div>`).join(''):`<p class="muted">${t('No Decision servers attached.')}</p>`;
  $('#decisionServerList').querySelectorAll('[data-detach-server]').forEach(button=>button.onclick=async()=>{
    if(!await confirmDialog({title:t('Detach Decision server?'),description:t('Its models and saved key will be removed.'),confirmLabel:t('Detach'),destructive:true}))return;
    try{await api(`/api/decision-servers/${encodeURIComponent(button.dataset.detachServer)}`,{method:'DELETE'});await refreshStatus();$('#addDecisionServer').focus();}
    catch(error){$('#decisionServerError').textContent=error.message;$('#decisionServerError').hidden=false;}
  });
}
let decisionConsentHost='';
function decisionServerConsent(){
  let host='';try{host=new URL($('#decisionServerUrl').value).hostname.toLowerCase().replace(/^\[|\]$/g,'');}catch{}
  if(host!==decisionConsentHost)setChecked($('#decisionServerConsent'),false);
  decisionConsentHost=host;
  const local=host==='localhost'||host==='::1'||/^127(?:\.\d{1,3}){3}$/.test(host);
  $('#decisionServerConsentField').hidden=!host||local;
  $('#decisionServerConsentText').textContent=t('I consent to sending request data and attachments to {host}',{host});
}
$('#decisionServerUrl').addEventListener('input',decisionServerConsent);
$('#decisionServerForm').addEventListener('keydown',event=>{
  if(event.key==='Enter'&&event.target.matches('input[type="checkbox"]'))event.preventDefault();
});
$('#decisionServerForm').addEventListener('submit',async event=>{
  event.preventDefault();const error=$('#decisionServerError');error.hidden=true;
  const button=$('#addDecisionServer');let added=false;button.disabled=true;
  try{await api('/api/decision-servers',{method:'POST',body:JSON.stringify({name:$('#decisionServerName').value,url:$('#decisionServerUrl').value,key:$('#decisionServerKey').value||null,consent:$('#decisionServerConsent').checked})});
    event.target.reset();decisionServerConsent();await refreshStatus();added=true;}
  catch(reason){error.textContent=reason.message;error.hidden=false;error.focus();}
  finally{button.disabled=false;if(added)button.focus();}
});
function renderManagerSummary() {
  const loaded=statusCache?.models?.filter(m=>m.kind!=='comparison').length||0, downloaded=modelData.filter(m=>m.downloaded);
  const bytes=downloaded.reduce((sum,model)=>sum+(model.attached?0:(Number(model.downloaded_bytes)||0)),0);
  $('#managerLoadedCount').textContent=`${loaded} ${t('loaded')}`;
  $('#managerDiskCount').textContent=`${downloaded.length} ${t('downloaded')}`;
  $('#managerDiskBytes').textContent=`${gb(bytes)} ${t('on disk')}`;
}
let lastAttachedJobRefresh=null, attachedStatusSignature='';
function renderStatus(s) {
  const recovered=!statusAvailable, oldFeatures=JSON.stringify(statusCache?.features); statusAvailable=true; statusCache=s;
  if(oldFeatures!==JSON.stringify(s.features))document.querySelectorAll('.question').forEach(card=>{renderSharedFields(card);updateCardVisibility(card);});
  invalidateModelEvidence($('#results'));DecisionTools.invalidateModelEvidence();
  const attachJob=s.jobs?.attach;
  if(attachJob){
    const progress=s.downloads?.[$('#attachBase').value];
    $('#cancelAttach').hidden=!attachJob.running;
    $('#openAttach').disabled=attachJob.running;
    $('#attachFormat').disabled=attachJob.running;
    $('#attachBase').disabled=attachJob.running;
    $('#attachModel').disabled=attachJob.running;
    $('#attachJob').textContent=attachJob.running?`${t('Attaching {model}',{model:attachJob.model})}${progress?` · ${gb(progress.done_bytes)} / ${gb(progress.total_bytes)}`:''}`:attachJob.phase==='error'?t('Failed: {error}',{error:attachJob.error}):attachJob.phase==='done'?t('Attached model ready'):'';
    if(!attachJob.running&&attachJob.phase==='done'&&lastAttachedJobRefresh!==attachJob.started){
      lastAttachedJobRefresh=attachJob.started;
      loadModels();
    }
  }
  renderDashboard();
  const models=s.models||[], ready=readyModels(), downloads=s.downloads||{}, repos=new Set(Object.keys(downloads));
  const attachedSignature=JSON.stringify(models.filter(m=>m.id.startsWith('attached/')).map(m=>[m.id,m.state,m.generation,m.restart_required,m.entry?.certified,m.entry?.calibration_warning,m.uncalibrated]));
  if(attachedSignature!==attachedStatusSignature){attachedStatusSignature=attachedSignature;loadModels().then(()=>renderLoadedRows(statusCache?.models||[]));}
  const finished=[...previousDownloads].some(repo=>!repos.has(repo)); previousDownloads=repos;
  const signature=JSON.stringify([models.map(m=>[m.id,m.state,m.options]),downloads,s.idle_unloads||{}]);
  const calibrationStatus=JSON.stringify(models.filter(m=>m.id===$('#calibrationModel').value).map(m=>[m.id,m.state,m.options]));
  if((recovered||signature!==rowsSignature)&&!finished)rerenderFilters();  // loaded chips and download progress in the model lists
  if(finished)loadModels();  // refresh catalog before rendering downloaded-state filters
  if(calibrationStatus!==lastCalibrationStatus&&$('#calibrationModel').value)loadCalibrations();
  lastCalibrationStatus=calibrationStatus;
  rowsSignature=signature;
  const priorModel=selectedModel;
  const primaryReady=ready.filter(m=>m.kind!=='comparison');
  if(!primaryReady.some(m=>m.id===selectedModel)){cancelFetch();selectedModel=primaryReady[0]?.id||'';}
  if(recording && (recording.model!==selectedModel || priorModel!==selectedModel || !ready.some(m=>m.id===recording.model && m.generation===recording.generation && (m.media||[]).includes('audio'))))cancelRecording();
  if(selectedModel)localStorage.setItem('basal-ui.model',selectedModel);
  const busy=models.some(m=>['starting','downloading'].includes(m.state));
  const live=models.filter(answering).length;
  const failed=models.some(m=>m.state==='error');
  $('#footerState').textContent=ready.length?`${ready.length} ${t('ready')}${live?` · ${t('{n} answering',{n:live})}`:''}${busy?` · ${t('loading…')}`:''}`:failed?`${t('error')}${busy?` · ${t('loading…')}`:''}`:busy?t('loading…'):t('idle');
  $('#footerDot').className=`status-dot${ready.length?' ready':failed?' error':''}${live?' active':''}`;
  $('#footerModel').textContent=models.map(m=>`${shortName(m.id)}${m.kind==='comparison'?` · ${t('Comparison')}`:''}`).join(', ')||t('No model loaded');
  $('#footerModel').title=models.map(m=>`${m.id}${m.kind==='comparison'?` · ${t('Comparison')}`:''}`).join(', ')||t('No model loaded');
  $('#footerUrl').textContent=s.serving?.url||''; $('#footerUrl').hidden=!s.serving?.url;
  const owned=models.filter(m=>m.kind!=='comparison');
  $('#footerUnload').hidden=!owned.length; $('#footerUnload').textContent=owned.length>1?t('Unload all'):t('Unload');
  renderMemoryBar(s.memory||{},models);
  setupCascadeUI(s.router_available);
  renderLoadedRows(models);
  renderDecisionServers(s);
  renderManagerSummary();
  if($('#modelLoaderDialog').open)renderModelLoader();
  rankAvailable=Boolean(s.features?.rank); document.querySelectorAll('.q-type option[value=rank]').forEach(option=>{option.disabled=!rankAvailable;option.title=rankAvailable?'':t('This Engine does not support rank questions.');}); document.querySelectorAll('.question').forEach(card=>{card.querySelector('.rank-gate-reason').hidden=rankAvailable;if($('.q-type',card).value==='rank')updateRankAvailability(card);});
  renderInference(s);
  renderPlaygroundModels(ready);
  renderBenchmarkState(s.jobs?.benchmark,primaryReady); renderCalibrationState(s.jobs?.calibrate); renderBatchState(s.jobs?.batch,ready);
  renderInspectState(s.inspect,s.jobs?.inspect);
  if(serveData)renderServeStatus(s);
  loadStats();
  document.dispatchEvent(new CustomEvent('app:status',{detail:s}));
  scheduleStatusPoll();
}
function renderMemoryBar(memory, models) {
  const budget=Number(memory.budget_bytes)||0, reserve=Number(memory.reserve_bytes)||0, limit=Math.max(1,budget-reserve);
  const sizes=models.filter(m=>m.kind!=='cascade').map(m=>({m,bytes:Number(m.rss_bytes)||Number(m.est_memory_bytes)||0}));
  const used=sizes.reduce((sum,x)=>sum+x.bytes,0);
  const segments=sizes.map(({m,bytes})=>`<span title="${esc(m.id)} · ${gb(bytes)}${m.rss_bytes?' '+t('resident'):' '+t('estimated')}" style="width:${Math.min(100,bytes/limit*100)}%"></span>`).join('');
  $('#memoryBar').innerHTML=budget?`<div class="memory-head"><span>${t('Memory')}</span><span>${t('{used} / {limit} (budget {budget}, keep {reserve} free) · available now {available}',{used:gb(used),limit:gb(limit),budget:gb(budget),reserve:gb(reserve),available:gb(memory.available_bytes)})}</span></div><div class="progress memory-progress${memory.over?' over':''}">${segments}</div>`:'';
}
// a loaded model answering now: requests basal-ui waits on (inflight) or its basal-serve's running / queued counters
const answering=m=>m.state==='ready'&&((m.inflight||[]).length>0||m.health?.running>0||m.health?.queued>0);
const INFERENCE_SOURCES={playground:'Playground',api:'API server',mcp:'MCP',benchmark:'Benchmark',batch:'Batch'};
const INFERENCE_JOBS={batch:'Batch',benchmark:'Benchmark',calibrate:'Calibration','backend-test':'Backend test'};
const ago=seconds=>seconds<60?`${Math.max(1,Math.round(seconds))} s`:seconds<3600?`${Math.round(seconds/60)} min`:`${Math.round(seconds/3600)} h`;
function renderInference(s) {
  const rows=(s.models||[]).filter(answering).map(m=>{
    const h=m.health||{}, inflight=m.inflight||[], bySource={};
    inflight.forEach(x=>{bySource[x.source]=(bySource[x.source]||0)+1;});
    // basal-serve's counters are read once a second: zeros next to requests in flight would only be out of date
    const counts=h.running>0||h.queued>0?t('{running} running · {queued} queued',{running:h.running??0,queued:h.queued??0}):tp(inflight.length,'{n} request','{n} requests');
    const sources=Object.entries(bySource).map(([k,n])=>`${t(INFERENCE_SOURCES[k]||k)} ${n}`).join(' · ');
    const longest=inflight.length?t('longest {seconds} s',{seconds:inflight[0].seconds.toFixed(1)}):'';
    return `<div class="inference-row"><span class="status-dot ready active"></span><strong>${esc(modelLabel(m))}</strong>${m.kind==='comparison'?`<span class="chip">${t('Comparison')}</span>`:''}<span class="muted">${esc([counts,sources,longest].filter(Boolean).join(' · '))}</span></div>`;
  });
  for(const [kind,j] of Object.entries(s.jobs||{})){
    if(!j.running||!INFERENCE_JOBS[kind])continue;
    const share=j.total?Math.min(100,j.done/j.total*100):null;
    const phase=ts(j.phase,j.phase_code,j.phase_params);
    const comparison=typeof j.model==='string'&&j.model.startsWith('comparison:');
    rows.push(`<div class="inference-row"><span class="status-dot ready active"></span><strong>${esc(t(INFERENCE_JOBS[kind]))}</strong>${comparison?`<span class="chip">${t('Comparison')}</span>`:''}<span class="muted">${esc([j.model,phase||t('running'),j.total?`${j.done} / ${j.total}`:''].filter(Boolean).join(' · '))}</span>${share==null?'':`<div class="progress"><span style="width:${share}%"></span></div>`}</div>`);
  }
  const last=Math.max(0,...Object.values(statsData.models||{}).map(x=>Number(x.last_used)||0));
  const idle=last?t('Idle · last decision {ago} ago',{ago:ago(Date.now()/1000-last)}):t('Idle');
  $('#inferenceNow').innerHTML=rows.length?rows.join(''):`<div class="inference-row idle"><span class="status-dot"></span><span class="muted">${esc(idle)}</span></div>`;
}
function sameLoadedRowShape(current,next){
  if(current.nodeType!==next.nodeType)return false;
  if(current.nodeType===Node.ELEMENT_NODE&&current.tagName!==next.tagName)return false;
  const left=current.childNodes,right=next.childNodes;
  if(left.length!==right.length)return false;
  for(let index=0;index<left.length;index++)if(!sameLoadedRowShape(left[index],right[index]))return false;
  return true;
}
function patchLoadedRow(current,next){
  if(current.nodeType===Node.TEXT_NODE){if(current.nodeValue!==next.nodeValue)current.nodeValue=next.nodeValue;return;}
  if(current.nodeType!==Node.ELEMENT_NODE)return;
  for(let index=current.attributes.length-1;index>=0;index--){const attribute=current.attributes[index];if(attribute.name!=='data-reconcile-key'&&!(current.tagName==='DETAILS'&&attribute.name==='open')&&!next.hasAttribute(attribute.name))current.removeAttribute(attribute.name);}
  for(const attribute of next.attributes)if(!(current.tagName==='DETAILS'&&attribute.name==='open')&&current.getAttribute(attribute.name)!==attribute.value)current.setAttribute(attribute.name,attribute.value);
  for(let index=0;index<current.childNodes.length;index++)patchLoadedRow(current.childNodes[index],next.childNodes[index]);
}
function renderLoadedRows(models) {
  const active=document.activeElement, focused=active?.closest('#loadedModels [data-unload],#loadedModels [data-restart]');
  const focusAction=focused?.hasAttribute('data-unload')?'unload':focused?'restart':null, focusId=focused?.dataset[focusAction]??null;
  const rendered=document.createElement('div');
  rendered.innerHTML=models.length?models.map(m=>{
    const stats=statsAvailable?statsData.models?.[m.id]:null, p=m.progress;
    const progress=p?`<div class="progress-wrap"><div class="progress"><span style="width:${p.total_bytes?Math.min(100,p.done_bytes/p.total_bytes*100):0}%"></span></div><small>${gb(p.done_bytes)} / ${gb(p.total_bytes)}</small></div>`:'';
    const optionLabels={prompt_format:t('Prompt format'),layout:t('Layout'),orders:t('Option orders'),vllm_preset:t('vLLM preset'),adapter:t('Adapter')}, variant=modelData.find(x=>x.id===m.id), chips=`${m.kind==='comparison'?comparisonBadge():m.kind==='cascade'?'<span class="badge">'+t('Cascade')+'</span>':''}${m.mode?`<span class="chip">${esc(m.mode)}</span>`:''}${variant?.community?`<span class="chip">${t('community')}</span>`:''}${(m.media||[]).map(x=>`<span class="chip media">${esc(x)}</span>`).join('')}${['prompt_format','layout','orders','vllm_preset','adapter'].filter(k=>m.entry?.[k]!=null).map(k=>`<span class="chip">${esc(optionLabels[k])} ${esc(m.entry[k])}</span>`).join('')}${uncalibrated(modelEntry(m.id))?`<span class="badge fit-tight">${t('uncalibrated')}</span>`:''}${m.restart_required?`<span class="badge fit-tight">${t('Restart to apply')}</span>`:''}`;
    const health=m.health, load=m.kind==='comparison'?t('Decision server'):m.kind==='cascade'?t('router process'):health?.reachable===false?t('unreachable'):health?.reachable!==true?t('load unavailable'):health.running==null||health.queued==null?t('load counters unavailable'):health.running===0&&health.queued===0?t('idle'):`${health.running} ${t('running')} · ${health.queued} ${t('queued')}`;
    const warning=[m.entry?.calibration_warning?t('Calibration warning: {message}',{message:m.entry.calibration_warning}):null,m.calibration_origin_warning&&ts(m.calibration_origin_warning,m.calibration_origin_warning_code)].filter(Boolean).map(w=>`<div class="reason wide">${esc(w)}</div>`).join('');
    const actions=m.kind==='comparison'?'':m.kind==='cascade'?`<a class="dashboard-link" href="#logs/${esc(encodeURIComponent(m.id))}">${t('Logs')}</a><button type="button" data-unload="${esc(m.id)}">${t('Stop cascade')}</button>`:`<button type="button" data-restart="${esc(m.id)}"${['ready','error'].includes(m.state)?'':' disabled'}>${t('Restart model')}</button>${['ready','error'].includes(m.state)?optionsButton(m.id,m.media_requested,'restart'):''}<a class="dashboard-link" href="#logs/${esc(encodeURIComponent(m.id))}">${t('Logs')}</a><button type="button" data-unload="${esc(m.id)}">${t('Unload')}</button>`;
    const optionChips=Object.entries(m.options||{}).filter(([k])=>k!=='mode').map(([k,v])=>`<span class="chip" title="${t('load option')}">${esc(v===true?k:v===false?t('no {option}',{option:k}):`${k} ${Array.isArray(v)?v.join('–'):v}`)}</span>`).join('');
    return `<div class="model-row${m.kind==='comparison'?' comparison-model':''}"><div class="model-row-main"><span class="status-dot${m.state==='ready'?' ready':m.state==='error'?' error':''}${answering(m)?' active':''}"></span><span class="state-pill">${esc(t(m.state))}${answering(m)?` · ${esc(t("running"))}`:""}</span><strong>${esc(modelLabel(m))}</strong>${chips}${optionChips}${['comparison','cascade'].includes(m.kind)?'':`<button type="button" class="model-card-open" data-id="${esc(m.id)}" aria-label="${t('Model information')}">ⓘ</button>`}<span class="chip model-load">${esc(load)}</span></div><div class="muted model-row-meta">${m.kind==='comparison'?t('Reported server memory: {memory} (outside the basal budget)',{memory:m.reported_memory_bytes==null?t('Not reported'):gb(m.reported_memory_bytes)}):stats?t('{estimated} estimated → {resident} resident · {requests} · avg prob {prob}',{estimated:m.est_memory_bytes==null?t('unknown'):gb(m.est_memory_bytes),resident:m.rss_bytes==null?'—':gb(m.rss_bytes),requests:tp(stats.requests,'{n} request','{n} requests'),prob:pct(stats.avg_best_prob)}):t('{estimated} estimated → {resident} resident',{estimated:m.est_memory_bytes==null?t('unknown'):gb(m.est_memory_bytes),resident:m.rss_bytes==null?'—':gb(m.rss_bytes)})}</div>${progress}${warning}${m.error?`<div class="reason">${esc(m.error)}</div>`:''}<div class="model-row-actions">${actions}</div></div>`;
  }).join(''):`<div class="empty">${t('No model loaded · {link}',{link:`<a href="#manager/library">${t('Load a model')}</a>`})}</div>`;
  const list=$('#loadedModels'), renderedRows=models.length?new Map([...rendered.children].map((node,index)=>[models[index].id,node])):new Map();
  if(models.length)window.BasalUI.reconcile(list,model=>model.id,models,model=>renderedRows.get(model.id),(node,model)=>{
    const next=renderedRows.get(model.id);
    if(node.className===next.className&&node.innerHTML===next.innerHTML)return;
    if(sameLoadedRowShape(node,next)){patchLoadedRow(node,next);return;}
    const actions=new Map([...node.querySelectorAll('[data-restart],[data-unload]')].map(button=>[`${button.hasAttribute('data-restart')?'restart':'unload'}:${button.dataset.restart||button.dataset.unload}`,button]));
    node.className=next.className;node.innerHTML=next.innerHTML;
    for(const fresh of node.querySelectorAll('[data-restart],[data-unload]')){
      const retained=actions.get(`${fresh.hasAttribute('data-restart')?'restart':'unload'}:${fresh.dataset.restart||fresh.dataset.unload}`);
      if(!retained)continue;
      [...retained.attributes].forEach(attribute=>retained.removeAttribute(attribute.name));
      [...fresh.attributes].forEach(attribute=>retained.setAttribute(attribute.name,attribute.value));
      retained.textContent=fresh.textContent;fresh.replaceWith(retained);
    }
  });
  else list.replaceChildren(...rendered.childNodes);
  $('#loadedModels').querySelectorAll('[data-restart]').forEach(b=>b.onclick=()=>act(()=>restartOne(b.dataset.restart)));
  if(focusAction){const replacement=[...$('#loadedModels').querySelectorAll(`[data-${focusAction}]`)].find(b=>b.dataset[focusAction]===focusId&&!b.disabled);if(replacement)replacement.focus();else{$('#loadedModels').tabIndex=-1;$('#loadedModels').focus();}}
  $('#loadedModels').querySelectorAll('[data-unload]').forEach(b=>b.onclick=()=>act(()=>unloadOne(b.dataset.unload)));
  if(statusCache?.router_available && Date.now()-cascadeRefreshAt>3000){cascadeRefreshAt=Date.now();renderCascadeDefinitions();}
}
let cascadeRefreshAt=0,cascadeSignature='';
function setupCascadeUI(available) {
  if($('#cascadePanel'))return;
  $('#loadedModels').insertAdjacentHTML('beforebegin',`<section class="card" id="cascadePanel"><div class="section-head"><h3>${t('Cascades')}</h3>${available?`<button type="button" id="newCascade">${t('New cascade')}</button>`:''}</div><div id="cascadeRows">${available?'':t('Cascades are unavailable because the installed Engine has no router.')}</div></section>`);
  if(!available)return;
  document.body.insertAdjacentHTML('beforeend',`<dialog id="cascadeDialog" aria-labelledby="cascadeTitle"><form method="dialog" id="cascadeForm"><h2 id="cascadeTitle">${t('New cascade')}</h2><label>${t('Name')}<input id="cascadeName" required pattern="[a-z0-9][a-z0-9\\-]{0,39}" aria-describedby="cascadeNameHint"></label><p id="cascadeNameHint" class="muted">${t("Use a–z, 0–9 and hyphens. Start with a letter or digit. Use at most 40 characters.")}</p><label>${t('Cascade kind')}<select id="cascadeKind"><option value="escalate">${t('Escalate')}</option><option value="blend">${t('Blend')}</option></select></label><div id="cascadeLevels"></div><button type="button" id="cascadeAddLevel">${t('Add level')}</button><p id="cascadeFallbackUnavailable" class="muted" hidden>${t('Blend does not support an LLM fallback.')}</p><details id="cascadeFallback"><summary>${t('LLM fallback (optional)')}</summary><label>${t('Fallback URL')}<input id="cascadeFallbackUrl" type="url" placeholder="${t('https://host/v1')}"></label><label>${t('Fallback model')}<input id="cascadeFallbackModel"></label><label>${t('Fallback below')}<input id="cascadeFallbackBelow" type="number" min="0.01" max="1" step="0.01" value="0.5"></label><label>${t('Fallback timeout (seconds)')}<input id="cascadeFallbackTimeout" type="number" min="1" value="60"></label><label>${t('Fallback max tokens')}<input id="cascadeFallbackTokens" type="number" min="1" value="8192"></label><label>${t('Fallback API key')}<input id="cascadeFallbackKey" type="password" autocomplete="off"></label></details><div class="controls"><button type="button" id="cancelCascade">${t('Cancel')}</button><button type="submit" class="primary">${t('Create cascade')}</button></div><p id="cascadeError" class="error-box" hidden></p></form></dialog>`);
  const dialog=$('#cascadeDialog');
  const addLevel=(selected='')=>{
    const members=readyModels().filter(m=>!['cascade','comparison'].includes(m.kind));
    const row=document.createElement('div');row.className='cascade-level';
    row.innerHTML=`<label>${t('Model')}<select required>${members.map(m=>`<option value="${esc(m.id)}">${esc(m.id)}</option>`).join('')}</select></label><label class="cascade-threshold">${t('Escalate below')}<input type="number" min="0.000001" max="1" step="any" value="0.8" required></label><label class="cascade-weight">${t('Weight')}<input type="number" min="0.000001" step="any" value="1" required></label><button type="button">${t('Remove level')}</button>`;
    row.querySelector('select').value=selected||members[0]?.id||'';
    row.querySelector('button').onclick=()=>{row.remove();updateLevels();};
    $('#cascadeLevels').append(row);updateLevels();
  };
  const updateLevels=()=>{
    const rows=[...$('#cascadeLevels').children],blend=$('#cascadeKind').value==='blend';
    $('#cascadeFallback').hidden=blend;$('#cascadeFallbackUnavailable').hidden=!blend;
    $('#cascadeFallback').querySelectorAll('input').forEach(input=>input.disabled=blend);
    rows.forEach((row,i)=>{const threshold=row.querySelector('.cascade-threshold'),weight=row.querySelector('.cascade-weight');threshold.hidden=blend||i===rows.length-1;weight.hidden=!blend;threshold.querySelector('input').disabled=threshold.hidden;weight.querySelector('input').disabled=weight.hidden;row.querySelector('button').disabled=rows.length<=2;});
  };
  $('#newCascade').onclick=()=>{
    const members=readyModels().filter(m=>!['cascade','comparison'].includes(m.kind));$('#cascadeLevels').replaceChildren();
    addLevel(members[0]?.id);addLevel(members[1]?.id);$('#cascadeError').hidden=true;dialog.showModal();
  };
  $('#cascadeAddLevel').onclick=()=>addLevel();
  $('#cancelCascade').onclick=()=>{$('#cascadeForm').reset();dialog.close();};
  dialog.addEventListener('cancel',()=>$('#cascadeForm').reset());
  $('#cascadeKind').onchange=updateLevels;
  $('#cascadeForm').onsubmit=async event=>{
    event.preventDefault();
    const kind=$('#cascadeKind').value,rows=[...$('#cascadeLevels').children];
    const levels=rows.map((row,i)=>({model:row.querySelector('select').value,...(kind==='escalate'&&i<rows.length-1?{below:Number(row.querySelector('.cascade-threshold input').value)}:{})}));
    const body={name:$('#cascadeName').value,kind,levels};
    if(kind==='blend')body.weights=rows.map(row=>Number(row.querySelector('.cascade-weight input').value));
    const fallbackUrl=$('#cascadeFallbackUrl').value.trim();
    if(kind==='escalate'&&fallbackUrl)body.fallback={url:fallbackUrl,model:$('#cascadeFallbackModel').value.trim(),below:Number($('#cascadeFallbackBelow').value),timeout:Number($('#cascadeFallbackTimeout').value),max_tokens:Number($('#cascadeFallbackTokens').value),key:$('#cascadeFallbackKey').value||null};
    try{await api('/api/cascades',{method:'POST',body:JSON.stringify(body)});dialog.close();$('#cascadeForm').reset();await renderCascadeDefinitions();}
    catch(error){$('#cascadeError').textContent=error.message;$('#cascadeError').hidden=false;}
  };
  renderCascadeDefinitions();
}
async function renderCascadeDefinitions() {
  const target=$('#cascadeRows');if(!target)return;
  try{
    const data=await api('/api/cascades'),loaded=new Set((statusCache?.models||[]).filter(m=>m.kind==='cascade').map(m=>m.id));
    const signature=JSON.stringify([data.cascades,[...loaded]]);if(signature===cascadeSignature)return;
    const focused=target.contains(document.activeElement)?document.activeElement:null;
    const focusedName=focused?.dataset.cascade||focused?.dataset.cascadeDelete,focusedDelete=focused?.hasAttribute('data-cascade-delete');
    target.innerHTML=data.cascades.length?data.cascades.map(c=>`<div class="model-row"><strong>${esc(c.name)}</strong><span class="badge">${t('Cascade')} · ${c.kind==='blend'?t('Blend'):t('Escalate')}</span><span>${esc(c.levels.map(x=>x.model).join(' → '))}</span><button type="button" data-cascade-action="${loaded.has(c.name)?'stop':'start'}" data-cascade="${esc(c.name)}">${loaded.has(c.name)?t('Stop cascade'):t('Start cascade')}</button><button type="button" data-cascade-delete="${esc(c.name)}">${t('Delete')}</button></div>`).join(''):`<p class="muted">${t('No Cascades defined.')}</p>`;
    cascadeSignature=signature;
    if(focusedName)[...target.querySelectorAll(focusedDelete?'[data-cascade-delete]':'[data-cascade-action]')].find(button=>(button.dataset.cascadeDelete||button.dataset.cascade)===focusedName)?.focus();
    target.querySelectorAll('[data-cascade-action]').forEach(button=>button.onclick=()=>act(async()=>{await api(`/api/cascades/${encodeURIComponent(button.dataset.cascade)}/${button.dataset.cascadeAction}`,{method:'POST'});await refreshStatus();await renderCascadeDefinitions();}));
    target.querySelectorAll('[data-cascade-delete]').forEach(button=>button.onclick=()=>act(async()=>{if(!await confirmDialog({title:t('Delete Cascade {name}?',{name:button.dataset.cascadeDelete}),description:'',confirmLabel:t('Delete'),destructive:true}))return;await api(`/api/cascades/${encodeURIComponent(button.dataset.cascade)}`,{method:'DELETE'});await renderCascadeDefinitions();}));
  }catch(error){cascadeSignature='';target.innerHTML=`<p class="muted">${esc(error.message)}</p>`;}
}
function renderPlaygroundModels(ready) {
  const primary=ready.filter(m=>m.kind!=='comparison');
  const select=$('#playgroundModel'), signature=JSON.stringify(primary.map(m=>[m.id,m.media,m.kind]));
  if(signature!==playgroundSignature){
    playgroundSignature=signature;
    select.innerHTML=primary.map(m=>`<option value="${esc(m.id)}">${esc(m.id)}${m.kind==='cascade'?` · ${t('Cascade')}`:''}</option>`).join('')||`<option value="">${t('No model loaded')}</option>`;
  }
  select.value=selectedModel; select.disabled=!primary.length;
  $('#playgroundForm').disabled=!primary.length; $('#playgroundHint').hidden=Boolean(primary.length);
  setPlaygroundMedia(ready.find(m=>m.id===selectedModel)?.media||[]);
  setPlaygroundExperimental(ready.find(m=>m.id===selectedModel));
  DecisionTools.refreshModels(ready);
  renderStateEstimate();
}
function setPlaygroundMedia(kinds) {
  if(JSON.stringify(kinds)===JSON.stringify(loadedMedia))return;
  loadedMedia=kinds; renderSelectedMedia(); syncRequest();
  $('#mediaInput').accept=[kinds.includes('image')?'image/*':'',kinds.includes('audio')?'audio/*':''].filter(Boolean).join(',');
}
$('#playgroundModel').addEventListener('change',e=>{cancelFetch();if(recording && recording.model!==e.target.value)cancelRecording();selectedModel=e.target.value;localStorage.setItem('basal-ui.model',selectedModel);const model=readyModels().find(m=>m.id===selectedModel);setPlaygroundMedia(model?.media||[]);setPlaygroundExperimental(model);syncRequest(false,REQUEST_OPTION_KEYS);if(serveData)renderConnect();});
async function unloadOne(id){await api('/api/unload',{method:'POST',body:JSON.stringify({id})});await refreshStatus();}
async function restartOne(id){await api('/api/restart',{method:'POST',body:JSON.stringify({id})});toast(`${t('Restarting {model}',{model:shortName(id)})}`);await refreshStatus();}
$('#footerUnload').onclick=()=>act(async()=>{
  if((statusCache?.models||[]).filter(m=>m.kind!=='comparison').length>1&&!await confirmDialog({title:t('Unload all models?'),description:t('Every loaded model stops; clients of the API server get 404 until a model is loaded again.'),confirmLabel:t('Unload all'),destructive:true}))return;
  await api('/api/unload',{method:'POST',body:'{}'}); await refreshStatus();
});
let statsSequence=0;
async function loadStats() {
  const sequence=++statsSequence;
  try{
    const data=await api('/api/stats');
    if(sequence!==statsSequence)return;  // a reset or a newer poll answered meanwhile
    statsData=data; statsAvailable=true;
    renderDashboard();
    const signature=JSON.stringify(statsData.models);
    if(signature!==statsSignature){statsSignature=signature;renderStats();if(statusCache)renderLoadedRows(statusCache.models||[]);}
    const bench=JSON.stringify(statsData.benchmarks);
    if(bench!==benchSignature){benchSignature=bench;renderBenchmarkResults();}
  }catch(error){
    if(sequence!==statsSequence)return;
    statsAvailable=false; statsSignature='';
    $('#statsTable').innerHTML=`<div class="error-box" role="alert">${esc(t('Statistics unavailable: {message}',{message:error.message}))}</div>`;
    if(statusCache)renderLoadedRows(statusCache.models||[]);
    renderDashboard();
  }
}
function renderStats() {
  const entries=Object.entries(statsData.models||{});
  $('#statsTable').innerHTML=`<div class="section-head"><h3>${t('Statistics')}</h3>${entries.length?`<button type="button" id="resetAllStats" class="destructive">${t('Reset all')}</button>`:''}</div>${entries.length?`<div class="table-wrap"><table><thead><tr><th>${t('Model')}</th><th>${t('Requests')}</th><th>${t('Questions')}</th><th>${t('Avg best-answer prob.')}</th><th>${t('Avg / p95 latency')}</th><th>${t('Input tokens')}</th><th>${t('Last used')}</th><th></th></tr></thead><tbody>${entries.map(([id,x])=>`<tr><td title="${esc(id)}">${esc(shortName(id))}${id.startsWith('comparison:')?comparisonBadge():''}</td><td>${x.requests}${x.errors?` <span class="reason">${tp(x.errors,'{n} error','{n} errors')}</span>`:''}</td><td>${x.questions}</td><td>${pct(x.avg_best_prob)}</td><td>${num(x.avg_latency_ms,0)} / ${num(x.p95_ms,0)} ms</td><td>${x.input_tokens}</td><td>${x.last_used?esc(new Date(x.last_used*1000).toLocaleString()):'—'}</td><td><button type="button" data-reset="${esc(id)}">${t('Reset')}</button></td></tr><tr class="stats-types"><td colspan="8">${Object.entries(x.by_type||{}).map(([type,v])=>`<span class="chip">${esc(type)} · ${v.questions} · ${pct(v.avg_best_prob)}</span>`).join(' ')||`<span class="muted">${t('no answers yet')}</span>`}</td></tr>`).join('')}</tbody></table></div>`:`<div class="empty">${t('No decisions yet: statistics appear after the first playground, API or MCP decision.')}</div>`}`;
  $('#statsTable').querySelectorAll('[data-reset]').forEach(b=>b.onclick=async()=>{if(await confirmDialog({title:t('Reset statistics?'),description:t('The counters of {model} start from zero.',{model:b.dataset.reset}),confirmLabel:t('Reset'),destructive:true}))await act(async()=>{await api(`/api/stats/${encodeURIComponent(b.dataset.reset)}`,{method:'DELETE'});toast(t('Statistics reset'));await loadStats();});});
  const all=$('#resetAllStats'); if(all)all.onclick=async()=>{if(await confirmDialog({title:t('Reset all statistics?'),description:t('The counters of every model start from zero. Benchmark results stay.'),confirmLabel:t('Reset all'),destructive:true}))await act(async()=>{await api('/api/stats',{method:'DELETE'});toast(t('Statistics reset'));await loadStats();});};
}
const BENCH_HINTS={benchmark:t('5 warm-up, 30 sequential and 120 concurrent requests (8 at a time); items with a gold answer are scored. Own set: {link}.',{link:'<code>docs/BENCHMARK_SETS.md</code>'}),
  loadtest:t('basal-loadtest against the model: 10 warm-up, sequential requests for the latency, then the concurrent ones for the throughput. Synthetic states of about N tokens replace the set when given.'),
  determinism:t('basal-loadtest --determinism: N requests alone, then the same N mixed with N others at the concurrency; a model loaded with Deterministic must return identical probabilities.'),
  modes:t('basal-bench in basal-ui’s process: each mode is loaded, measured and freed in turn (the first is the reference of the agreement). Needs the model’s memory once more (twice for eager-fp32) while it runs.')};
$('#benchmarks').innerHTML=`<div class="section-head"><h3>${t('Benchmarks')}</h3></div><div class="manager-fields"><label class="manager-field">${t('Measurement')}<select id="benchmarkKind"><option value="benchmark">${t('Benchmark (preset)')}</option><option value="loadtest">${t('Load test')}</option><option value="determinism">${t('Determinism check')}</option><option value="modes">${t('Compare engine modes')}</option></select></label><label class="manager-field">${t('Model to benchmark')}<select id="benchmarkModel"></select></label><label class="manager-field">${t('Benchmark set')}<select id="benchmarkSet"><option value="bundled">${tp(44,'Bundled examples ({n} item)','Bundled examples ({n} items)')}</option><option value="custom">${t('Custom path…')}</option></select></label><label class="manager-field" id="benchmarkPathField">${t('Custom dataset')}<input id="benchmarkPath" type="text" placeholder="${t('/path/to/set.jsonl or a directory of .jsonl')}" hidden></label><div class="manager-actions"><button type="button" id="runBenchmark">${t('Run')}</button><button type="button" id="cancelBenchmark" hidden>${t('Cancel')}</button><span id="benchmarkProgress" class="muted"></span><a class="dashboard-link" href="#logs/job%3Abenchmark">${t('Logs')}</a></div></div>
<div class="bench-params" data-kinds="loadtest determinism"><div class="qf-row"><div class="qf"><label for="bpSynthetic">${t('Synthetic tokens')}</label><input type="number" id="bpSynthetic" min="50" step="50" placeholder="${t('use the set')}"></div><div class="qf" data-kinds="loadtest"><label for="bpNSeq">${t('Sequential')}</label><input type="number" id="bpNSeq" min="1" value="200"></div><div class="qf" data-kinds="loadtest"><label for="bpNConc">${t('Concurrent')}</label><input type="number" id="bpNConc" min="1" value="1000"></div><div class="qf"><label for="bpConcurrency">${t('Concurrency')}</label><input type="number" id="bpConcurrency" min="1" value="32"></div><div class="qf" data-kinds="loadtest"><label for="bpQpr">${t('Questions per request')}</label><input type="number" id="bpQpr" min="1" max="5" value="1"></div><div class="qf" data-kinds="loadtest"><label for="bpSeed">${t('Seed')}</label><input type="number" id="bpSeed" min="0" value="0"></div><div class="qf" data-kinds="loadtest"><label for="bpLong">${t('Long share')}</label><input type="number" id="bpLong" min="0" max="1" step="0.1" value="0"></div><div class="qf" data-kinds="determinism"><label for="bpN">${t('Requests (N)')}</label><input type="number" id="bpN" min="1" value="50"></div><div class="qf" data-kinds="loadtest" id="bpEarlyExitField" hidden><label for="bpEarlyExit">${t('Early exit')}</label><select id="bpEarlyExit"></select></div></div></div>
<div class="bench-params" data-kinds="modes"><div id="bpModes" class="controls" role="group" aria-label="${t('Compare engine modes')}"></div><div class="qf-row"><div class="qf"><label for="bpModesN">${t('Questions (n)')}</label><input type="number" id="bpModesN" min="10" value="100"></div><div class="qf"><label for="bpLatN">${t('Latency samples')}</label><input type="number" id="bpLatN" min="5" value="30"></div></div></div>
<details class="manager-help"><summary>${t('How this measurement runs')}</summary><p class="muted" id="benchmarkHint"></p></details><div id="benchmarkResults"></div>`;
$('#benchmarkResults').insertAdjacentHTML('beforebegin',`<div class="bench-params"><div class="qf-row"><div class="qf"><label for="engineCheckModel">${t('Model for Engine checks')}</label><select class="select" id="engineCheckModel"></select></div><div class="qf"><label for="identityDtype">${t('Identity gate dtype')}</label><select class="select" id="identityDtype"><option value="fp32">fp32</option><option value="bf16">bf16</option></select></div><button class="btn" type="button" id="runIdentity" data-variant="outline">${t('Identity gate')}</button><button class="btn" type="button" id="runOrderCheck" data-variant="outline">${t('Order check')}</button></div><p class="muted">${t('Identity gate uses Saved load settings, which can differ from Active load settings.')}</p><p class="muted" id="engineCheckReason" role="status"></p></div>`);
$('#benchmarkSet').value=localStorage.getItem('basal-ui.benchmarkSet')==='custom'?'custom':'bundled';
$('#benchmarkPath').value=localStorage.getItem('basal-ui.benchmarkPath')||'';
$('#benchmarkKind').value=localStorage.getItem('basal-ui.benchmarkKind')||'benchmark';
$('#benchmarkSet').onchange=()=>{localStorage.setItem('basal-ui.benchmarkSet',$('#benchmarkSet').value);updateBenchmarkForm();};
$('#benchmarkPath').oninput=()=>localStorage.setItem('basal-ui.benchmarkPath',$('#benchmarkPath').value);
$('#benchmarkKind').onchange=()=>{localStorage.setItem('basal-ui.benchmarkKind',$('#benchmarkKind').value);benchModelsSignature='';renderBenchmarkState(statusCache?.jobs?.benchmark,readyModels().filter(m=>m.kind!=='comparison'));};
$('#benchmarkModel').onchange=()=>{updateBenchmarkForm();if($('#benchmarkKind').value==='modes')loadComparisonModes();};
$('#engineCheckModel').onchange=updateEngineCheckAvailability;
async function updateEngineCheckAvailability() {
  const id=$('#engineCheckModel').value;
  if(!id){$('#runIdentity').disabled=true;$('#runOrderCheck').disabled=true;return;}
  try{
    const d=await api(`/api/benchmark/availability?id=${encodeURIComponent(id)}`);
    if(id!==$('#engineCheckModel').value)return;
    $('#runIdentity').disabled=!d.identity.available||Boolean(statusCache?.jobs?.benchmark?.running); $('#runIdentity').title=ts(d.identity.reason,d.identity.reason_code,d.identity.reason_params);
    $('#runOrderCheck').disabled=!d.order_check.available||Boolean(statusCache?.jobs?.benchmark?.running); $('#runOrderCheck').title=t(d.order_check.reason||'');
    $('#engineCheckReason').textContent=[!d.identity.available?`${t('Identity gate')}: ${ts(d.identity.reason,d.identity.reason_code,d.identity.reason_params)}`:'',!d.order_check.available?`${t('Order check')}: ${t(d.order_check.reason)}`:''].filter(Boolean).join(' · ');
  }catch(error){if(id!==$('#engineCheckModel').value)return;$('#runIdentity').disabled=true;$('#runOrderCheck').disabled=true;$('#engineCheckReason').textContent=error.message;}
}
$('#runIdentity').onclick=()=>act(async()=>{await api('/api/benchmark',{method:'POST',body:JSON.stringify({id:$('#engineCheckModel').value,kind:'identity',dtype:$('#identityDtype').value})});toast(t('Identity gate started'));await refreshStatus();});
$('#runOrderCheck').onclick=()=>act(async()=>{await api('/api/benchmark',{method:'POST',body:JSON.stringify({id:$('#engineCheckModel').value,kind:'order_check'})});toast(t('Order check started'));await refreshStatus();});
updateEngineCheckAvailability();
let benchModelsSignature='', comparisonFor='';
function updateBenchmarkForm() {
  const kind=$('#benchmarkKind').value;
  document.querySelectorAll('#benchmarks [data-kinds]').forEach(x=>x.hidden=!x.dataset.kinds.split(' ').includes(kind));
  $('#benchmarkSet').hidden=kind==='modes'; $('#benchmarkPath').hidden=kind==='modes'||$('#benchmarkSet').value!=='custom';
  const levels=modelEntry($('#benchmarkModel').value)?.early_exit||[];
  $('#bpEarlyExit').innerHTML=['',...levels].map(l=>`<option value="${esc(l)}">${l||t('off')}</option>`).join('');
  $('#bpEarlyExitField').hidden=kind!=='loadtest'||!levels.length;
  $('#benchmarkHint').innerHTML=BENCH_HINTS[kind];
}
async function loadComparisonModes() {
  const id=$('#benchmarkModel').value;
  if(!id||id===comparisonFor)return;
  comparisonFor=id;
  try{
    const d=await api(`/api/modes?id=${encodeURIComponent(id)}`);
    const preset=new Set(d.modes.filter(m=>!['ollama','llamacpp'].includes(m)).slice(0,2));  // external services: opt in
    $('#bpModes').innerHTML=d.modes.map(m=>`<label><input type="checkbox" data-mode="${esc(m)}"${preset.has(m)?' checked':''}> ${esc(m)}</label>`).join('')||`<span class="muted">${t('No mode can run this model here.')}</span>`;
  }catch(e){comparisonFor='';$('#bpModes').innerHTML=`<span class="reason">${esc(e.message)}</span>`;}
}
const intOf=sel=>$(sel).value===''?undefined:Number($(sel).value);
$('#runBenchmark').onclick=()=>act(async()=>{
  const kind=$('#benchmarkKind').value, body={id:$('#benchmarkModel').value,kind};
  if(kind!=='modes')body.set=$('#benchmarkSet').value==='custom'?$('#benchmarkPath').value.trim():'bundled';
  if(kind==='loadtest')body.params={n_seq:intOf('#bpNSeq'),n_conc:intOf('#bpNConc'),concurrency:intOf('#bpConcurrency'),questions_per_request:intOf('#bpQpr'),seed:intOf('#bpSeed'),long_frac:intOf('#bpLong'),synthetic:intOf('#bpSynthetic')??null,early_exit:$('#bpEarlyExit').value||null};
  if(kind==='determinism')body.params={determinism:intOf('#bpN'),concurrency:intOf('#bpConcurrency'),synthetic:intOf('#bpSynthetic')??null};
  if(kind==='modes')Object.assign(body,{modes:[...document.querySelectorAll('#bpModes [data-mode]:checked')].map(x=>x.dataset.mode),n:intOf('#bpModesN'),lat_n:intOf('#bpLatN')});
  if(body.params)body.params=Object.fromEntries(Object.entries(body.params).filter(([,v])=>v!==undefined));
  await api('/api/benchmark',{method:'POST',body:JSON.stringify(body)});
  toast(t('{benchmark} started',{benchmark:$('#benchmarkKind').selectedOptions[0].textContent})); await refreshStatus();
});
$('#cancelBenchmark').onclick=()=>act(async()=>{await api('/api/benchmark',{method:'DELETE'});await refreshStatus();});
function renderBenchmarkState(bench, ready) {
  const kind=$('#benchmarkKind').value, select=$('#benchmarkModel'), current=select.value;
  const ids=kind==='modes'?modelData.filter(m=>m.downloaded&&m.kind!=='cascade').map(m=>m.id):ready.filter(m=>m.kind!=='cascade').map(m=>m.id);
  const checkSelect=$('#engineCheckModel'), checkCurrent=checkSelect.value, checkIds=modelData.filter(m=>m.downloaded&&m.kind!=='cascade').map(m=>m.id);
  if(JSON.stringify([...checkSelect.options].map(o=>o.value))!==JSON.stringify(checkIds)){
    checkSelect.innerHTML=checkIds.map(id=>`<option value="${esc(id)}">${esc(id)}</option>`).join('');
    if(checkIds.includes(checkCurrent))checkSelect.value=checkCurrent;
    updateEngineCheckAvailability();
  }
  const signature=JSON.stringify([kind,ids]);
  if(signature!==benchModelsSignature){
    benchModelsSignature=signature;
    const catalog=new Map(modelData.map(m=>[m.id,m]));
    const options=ids.map(id=>kind==='modes'?catalog.get(id):ready.find(m=>m.id===id)).filter(Boolean);
    select.innerHTML=options.map(model=>`<option value="${esc(model.id)}">${esc(modelLabel(model))}${model.kind==='comparison'?` · ${t('Comparison')}`:''}</option>`).join('');
    if(ids.includes(current))select.value=current;
    updateBenchmarkForm(); if(kind==='modes'){comparisonFor='';loadComparisonModes();}
  }
  const running=Boolean(bench?.running);
  if(running){$('#runIdentity').disabled=true;$('#runOrderCheck').disabled=true;}
  $('#runBenchmark').disabled=running||!ids.length; $('#cancelBenchmark').hidden=!running;
  $('#benchmarkProgress').textContent=!bench?(ids.length?'':kind==='modes'?t('Download a model to compare its modes.'):t('Load a model to benchmark it.')):running?`${shortName(bench.model)} · ${bench.label} · ${ts(bench.phase,bench.phase_code,bench.phase_params)} ${bench.done}/${bench.total}`:bench.phase==='error'?`${t('Failed: {error}',{error:bench.error})}`:bench.phase==='cancelled'?t('Cancelled'):'';
  if(benchRunning&&!running){loadStats();updateEngineCheckAvailability();}
  benchRunning=running;
}
function benchmarkRow(x) {
  const kind=x.kind||'benchmark', head=`<td title="${esc(x.model)}">${esc(shortName(x.model))}${x.server?` · ${esc(x.server)} · ${t('Comparison')}`:''}</td><td><span class="chip">${esc(kind)}</span></td><td title="${esc(t(x.set||''))}">${esc(x.set==='bundled'?t('bundled'):shortName(x.set||''))}${x.items!=null?` (${x.items})`:''}</td><td>${esc(new Date(x.when*1000).toLocaleString())}</td>`;
  if(kind==='determinism'){const d=x.determinism||{};return `<tr>${head}<td colspan="7"><span class="badge ${d.identical===d.requests?'fit-fits':'fit-tight'}">${t('identical')} ${esc(d.identical)}/${esc(d.requests)}</span> ${t('max |Δp|')} ${esc(d.max_abs_diff)} · ${t('decision flips')} ${esc(d.decision_flips)} · ${t('concurrency')} ${esc(d.concurrency)}${d.load_errors==null?'':` · ${t('load errors')} ${esc(d.load_errors)}`}</td></tr>`;}
  if(kind==='identity'){
    const rows=x.rows||[];
    const formatDp=value=>Number.isFinite(value)?value.toExponential(2):'—';
    const detail=rows.map(r=>`<tr><td>${esc(r.path)}</td><td>${r.gate==='pass'?t('Passed'):t('Failed')}</td><td>${formatDp(r.max_dp)}</td></tr>`).join('');
    const max=formatDp(Math.max(...rows.map(r=>r.max_dp).filter(Number.isFinite)));
    return `<tr>${head}<td colspan="7"><details><summary><span class="badge ${x.pass?'fit-fits':'fit-tight'}">${x.pass?t('Passed'):t('Failed')}</span> · ${esc(x.dtype)} · ${esc(x.engine)} · ${t('max |Δp|')} ${max}</summary><table class="mini-table"><thead><tr><th>${t('Path')}</th><th>${t('Gate')}</th><th>${t('max |Δp|')}</th></tr></thead><tbody>${detail}</tbody></table></details></td></tr>`;
  }
  if(kind==='order_check')return `<tr>${head}<td colspan="7"><details><summary>${t('Order check')}</summary><pre>${esc(JSON.stringify(x.report,null,2))}</pre></details></td></tr>`;
  if(kind==='modes'){
    const f=(v,d=1)=>v==null||Number.isNaN(Number(v))?'—':Number(v).toFixed(d);
    const rows=(x.modes||[]).map(m=>m.error?`<tr><td>${esc(m.mode)}</td><td colspan="8"><span class="reason wide">${esc(m.error)}</span></td></tr>`:`<tr><td>${esc(m.mode)}</td><td>${f(m.lat1_ms)}</td><td>${f(m.lat2_ms)}</td><td>${f(m.lat2_p95_ms)}</td><td>${f(m.dec_s)}</td><td>${m.agree==null?`ref`:f(m.agree,3)}</td><td>${m.acc==null?'—':pct(m.acc)}</td><td>${f(m.load_s)}</td><td>${f(m.mem_gb,2)}</td></tr>`).join('');
    return `<tr>${head}<td colspan="7"><details><summary>${(x.modes||[]).map(m=>esc(m.mode)).join(' vs ')}</summary><table class="mini-table"><thead><tr><th>${t('Mode')}</th><th>${t('lat1 ms')}</th><th>${t('lat2 ms')}</th><th>${t('p95 ms')}</th><th>${t('dec/s')}</th><th>${t('agree')}</th><th>${t('acc')}</th><th>${t('load s')}</th><th>${t('mem GB')}</th></tr></thead><tbody>${rows}</tbody></table></details></td></tr>`;
  }
  return `<tr>${head}<td>${num(x.p50_ms,0)} ms</td><td>${num(x.p95_ms,0)} ms</td><td>${num(x.decisions_per_s)}</td><td>${num(x.questions_per_s)}</td><td>${num(x.input_tokens_per_s,0)}</td><td title="${esc(Object.entries(x.accuracy?.by_file||{}).map(([f,v])=>`${f}: ${pct(v)}`).join(', '))}">${pct(x.accuracy?.overall)}</td><td>${esc(x.errors??'—')}</td></tr>`;
}
function renderBenchmarkResults() {
  const rows=Object.values(statsData.benchmarks||{}).flat().sort((a,b)=>b.when-a.when);
  $('#benchmarkResults').innerHTML=rows.length?`<div class="table-wrap"><table><thead><tr><th>${t('Model')}</th><th>${t('Kind')}</th><th>${t('Set')}</th><th>${t('When')}</th><th>p50</th><th>p95</th><th>${t('dec/s')}</th><th>q/s</th><th>tok/s</th><th>${t('Accuracy')}</th><th>${t('Errors')}</th></tr></thead><tbody>${rows.map(benchmarkRow).join('')}</tbody></table></div>`:`<div class="empty">${t('No benchmark results yet.')}</div>`;
}
// Calibration: basal-calibrate on the user's labelled requests (a temporary uncalibrated child of the model; with task
// questions the engine in basal-ui's process), or a file fitted elsewhere imported
$('#calibrationBlock').innerHTML=`<div class="section-head"><h3>${t('Calibration')}</h3></div><div class="manager-fields"><label class="manager-field">${t('Model to calibrate')}<select id="calibrationModel"></select></label><label class="manager-field">${t('Labelled requests')}<input id="calibrationInput" type="text" placeholder="${t('/path/to/labelled.jsonl')}"></label><div class="manager-field"><span>${t('Certified error thresholds')}</span><div class="controls"><label><input id="calibrationT1" type="checkbox" checked> 1%</label><label><input id="calibrationT5" type="checkbox" checked> 5%</label></div></div><div class="manager-actions"><button type="button" id="runCalibration">${t('Calibrate')}</button><button type="button" id="cancelCalibration" hidden>${t('Cancel')}</button><span id="calibrationProgress" class="muted"></span><a class="dashboard-link" href="#logs/job%3Acalibrate">${t('Logs')}</a></div></div><div class="manager-fields"><label class="manager-field">${t('Calibration file to import')}<input id="calibrationImportPath" type="text" placeholder="${t('/path/to/CALIBRATION.custom.json fitted elsewhere')}"></label><div class="manager-actions"><button type="button" id="importCalibration">${t('Import')}</button></div></div><div id="calibrationFiles"></div><dialog id="reportDialog" class="confirm-dialog report-dialog" aria-labelledby="reportTitle"><h3 id="reportTitle">${t('Calibration report')}</h3><div id="reportDetails"></div><pre id="reportText" class="logs"></pre><div class="dialog-actions"><button type="button" id="reportClose">${t('Close')}</button></div></dialog>`;
$('#calibrationBlock').insertAdjacentHTML('beforeend',`<details id="calibrationAdvanced"><summary>${t('Advanced')}</summary><div class="controls"><label><input type="checkbox" id="calStrict"> ${t('Strict')}</label><label>${t('Reference')} <input type="text" id="calReference" placeholder="${t('basal-1.5 or path')}"></label><label>${t('Min/type')} <input type="number" id="calMinType" min="1" value="1"></label><label>${t('Min blend')} <input type="number" id="calMinBlend" min="0" value="0"></label><label>${t('Min family')} <input type="number" id="calMinFamily" min="1" value="1"></label><label>${t('Min/set')} <input type="number" id="calMinSet" min="1" value="1"></label><label>${t('Concurrency')} <input type="number" id="calConcurrency" min="1" max="256" value="1"></label><label>${t('Compare')} <select id="calCompare"><option value="shipped">${t('shipped')}</option><option value="none">${t('none')}</option><option value="path">${t('calibration file…')}</option></select></label><label>${t('Calibration comparison file')} <input id="calComparePath" type="text" placeholder="${t('calibration file path')}" hidden></label><label><input type="checkbox" id="calSaveRows"> ${t('Save rows')}</label><label><input type="checkbox" id="calReportOnly"> ${t('Report only')}</label></div></details>`);
$('#calibrationAdvanced').insertAdjacentHTML('beforeend',`<div class="manager-fields"><label class="manager-field">${t('Conformal coverage levels')}<input id="calConformal" type="text" placeholder="0.8, 0.9"><span id="calConformalReason" class="reason"></span></label><fieldset><legend>${t('Keep compared thresholds')}</legend><div class="controls">${['choice','noul','score'].map(type=>`<label><input type="checkbox" data-keep-type="${type}" disabled> ${esc(type)}</label>`).join('')}</div><span id="calKeepReason" class="reason"></span></fieldset></div>`);
let calibrationOptions={}, keepSequence=0;
async function refreshKeepOptions(){
  const id=$('#calibrationModel').value, choice=$('#calCompare').value, compare=choice==='path'?$('#calComparePath').value.trim():choice, seq=++keepSequence;
  const boxes=[...document.querySelectorAll('[data-keep-type]')];
  boxes.forEach(x=>{x.disabled=true;x.checked=false;});
  $('#calKeepReason').textContent=!calibrationOptions.keep_shipped?t('Installed Engine does not support keeping thresholds'):t('No compatible compared thresholds available');
  if(!id||!calibrationOptions.keep_shipped||!compare||compare==='none')return;
  try{
    const data=await api(`/api/calibrations/keep-options?id=${encodeURIComponent(id)}&compare=${encodeURIComponent(compare)}`);
    if(seq!==keepSequence)return;
    boxes.forEach(x=>{x.disabled=!data.types[x.dataset.keepType];});
    $('#calKeepReason').textContent=boxes.some(x=>!x.disabled)?'':t('No compatible compared thresholds available');
  }catch(e){if(seq===keepSequence)$('#calKeepReason').textContent=e.message;}
}
$('#calCompare').onchange=()=>{const hidden=$('#calCompare').value!=='path';$('#calComparePath').hidden=hidden;$('#calComparePath').closest('label').hidden=hidden;refreshKeepOptions();};
$('#calComparePath').oninput=refreshKeepOptions;
$('#calCompare').onchange();
$('#calibrationInput').value=localStorage.getItem('basal-ui.calibrationInput')||'';
$('#calibrationInput').oninput=()=>localStorage.setItem('basal-ui.calibrationInput',$('#calibrationInput').value);
document.body.append($('#reportDialog'));  // a modal inside a hidden view would block the page without showing
$('#reportClose').onclick=()=>$('#reportDialog').close();
let calibrationRunning=false, calibrationBlocked=true, calibrationSignature='', calibrationReportSeen=null, calibrationSequence=0, lastCalibrationStatus='';
function renderCalibrationModels() {
  const select=$('#calibrationModel'), current=select.value||localStorage.getItem('basal-ui.calibrationModel')||'', rows=modelData.filter(m=>m.downloaded||m.has_calibration_rows);
  const signature=JSON.stringify(rows.map(m=>m.id));
  if(signature!==calibrationSignature){
    calibrationSignature=signature;
    select.innerHTML=rows.map(m=>`<option value="${esc(m.id)}">${esc(m.id)}</option>`).join('')||`<option value="">${t('Download a model first')}</option>`;
    if(rows.some(m=>m.id===current))select.value=current;
    loadCalibrations();
  }
  $('#runCalibration').disabled=calibrationRunning||calibrationBlocked||!rows.length;
}
$('#calibrationModel').onchange=()=>{localStorage.setItem('basal-ui.calibrationModel',$('#calibrationModel').value);calibrationOptions={};refreshKeepOptions();loadCalibrations();};
$('#runCalibration').onclick=()=>act(async()=>{
  const targets=[['#calibrationT1','0.01'],['#calibrationT5','0.05']].filter(([s])=>$(s).checked).map(([,t])=>t);
  await api('/api/calibrate',{method:'POST',body:JSON.stringify({id:$('#calibrationModel').value,input:$('#calibrationInput').value.trim(),targets})});
  toast(t('Calibration started')); await refreshStatus();
});
$('#cancelCalibration').onclick=()=>act(async()=>{await api('/api/calibrate',{method:'DELETE'});await refreshStatus();});
$('#runCalibration').onclick=()=>act(async()=>{
  const targets=[['#calibrationT1','0.01'],['#calibrationT5','0.05']].filter(([s])=>$(s).checked).map(([,t])=>t);
  const compare=$('#calCompare').value,advanced={strict:$('#calStrict').checked,reference:$('#calReference').value.trim()||null,min_per_type:Number($('#calMinType').value),min_blend:Number($('#calMinBlend').value),min_family:Number($('#calMinFamily').value),min_per_set:Number($('#calMinSet').value),concurrency:Number($('#calConcurrency').value),compare:compare==='path'?$('#calComparePath').value.trim():compare,save_rows:$('#calSaveRows').checked,report_only:$('#calReportOnly').checked};
  const levels=$('#calConformal').value.trim();
  if(levels&&!$('#calConformal').disabled){const parts=levels.split(',').map(x=>x.trim());if(parts.some(x=>!x||!Number.isFinite(Number(x))||Number(x)<=0||Number(x)>=1))throw new Error(t('Enter coverage levels between 0 and 1, separated by commas'));advanced.conformal=parts.map(Number);}
  advanced.keep_shipped=[...document.querySelectorAll('[data-keep-type]:checked:not(:disabled)')].map(x=>x.dataset.keepType);
  await api('/api/calibrate',{method:'POST',body:JSON.stringify({id:$('#calibrationModel').value,input:$('#calibrationInput').value.trim(),targets,advanced})});
  toast(t('Calibration started')); await refreshStatus();
});
$('#importCalibration').onclick=()=>act(async()=>{
  const id=$('#calibrationModel').value, sequence=++calibrationSequence;
  const d=await api('/api/calibrations/import',{method:'POST',body:JSON.stringify({id,path:$('#calibrationImportPath').value.trim()})});
  if(!calibrationCurrent(id,sequence))return;
  renderCalibrationFiles(id,d); $('#calibrationImportPath').value='';
  const f=d.files.find(x=>x.file===d.file); toast(f?.warning?`${t('Imported')} — ${f.warning}`:t('Calibration imported'));
});
// the certified thresholds {target: {type: threshold}} with the task ones {task: {target: threshold}}
function allThresholds(f) {
  const out=JSON.parse(JSON.stringify(f?.thresholds||{}));
  for(const [task,byTarget] of Object.entries(f?.task_thresholds||{}))for(const [k,v] of Object.entries(byTarget||{}))(out[k]??={})[task]=v;
  return out;
}
function renderCalibrationState(job) {
  const running=Boolean(job?.running);
  $('#cancelCalibration').hidden=!running; $('#runCalibration').disabled=running||calibrationBlocked||!$('#calibrationModel').value;
  $('#calibrationProgress').textContent=!job?'':running?`${shortName(job.model)} · ${ts(job.phase,job.phase_code,job.phase_params)}…`:job.phase==='error'?`${t('Failed: {error}',{error:job.error})}`:job.phase==='cancelled'?t('Cancelled'):['done','done_with_warnings'].includes(job.phase)?`${job.phase==='done_with_warnings'?t('Completed with warnings'):t('Completed (see report for certification)')}: ${shortName(job.result?.file||'')}${job.result?.warnings?.length?' · '+job.result.warnings.join(' · '):''}`:'';
  if(calibrationRunning&&!running)loadCalibrations();
  if(!running&&job?.result?.report_only&&calibrationReportSeen!==job.started){calibrationReportSeen=job.started;$('#reportText').textContent=job.result.report||'';renderCalibrationReport(null);$('#reportDialog').showModal();}
  calibrationRunning=running;
}
async function loadCalibrations() {
  const id=$('#calibrationModel').value, sequence=++calibrationSequence, files=$('#calibrationFiles');
  calibrationBlocked=true; $('#runCalibration').disabled=true;
  files.setAttribute('aria-busy','true');
  $('#importCalibration').disabled=true;
  if(!id){files.removeAttribute('aria-busy');return;}
  try{
    const data=await api(`/api/calibrations?id=${encodeURIComponent(id)}`);
    if(!calibrationCurrent(id,sequence))return;
    calibrationOptions=data.options||{};$('#calConformal').disabled=!calibrationOptions.conformal;
    $('#calConformalReason').textContent=calibrationOptions.conformal?'':t('Installed Engine does not support conformal levels');
    refreshKeepOptions();renderCalibrationFiles(id,data);
  }catch(e){
    if(!calibrationCurrent(id,sequence))return;
    files.dataset.content=''; files.innerHTML=`<div class="error-box">${esc(e.message)}</div>`;
  }finally{
    if(calibrationCurrent(id,sequence)){files.removeAttribute('aria-busy');$('#importCalibration').disabled=false;}
  }
}
function calibrationCurrent(id,sequence){return sequence===calibrationSequence&&id===$('#calibrationModel').value;}
function thresholdCell(thresholds) {
  const types=[...new Set(Object.values(thresholds||{}).flatMap(Object.keys))];
  return types.map(t=>`<span class="chip">${esc(t)} ${['0.01','0.05'].map(k=>`${(Number(k)*100).toFixed(0)}%: ${thresholds?.[k]?.[t]==null?'—':Number(thresholds[k][t]).toFixed(3)}`).join(' · ')}</span>`).join(' ')||`<span class="muted">${t('none certified')}</span>`;
}
function renderCalibrationFiles(id, d) {
  const loaded=(statusCache?.models||[]).find(m=>m.id===id);
  const layout=d.shipped?.context?.layout;
  calibrationBlocked=!layout||(!d.calibrate_layout&&(layout!=='canonical'||d.default_layout&&d.default_layout!==layout));
  $('#runCalibration').disabled=calibrationRunning||calibrationBlocked;
  const row=(f,value,label)=>{
    const fitted=f?.fitted_on&&typeof f.fitted_on==='object'?f.fitted_on:null, gates=f?.gates||{};
    const automated=Object.entries(gates.automated_at||{}).map(([k,v])=>`${(Number(k)*100).toFixed(0)}%: ${pct(v)} at ${pct(gates.automated_error?.[k])} error`).join(' · ');
    const checked=(d.selected||'')===value;
    return `<tr><td><label><input type="radio" name="calibrationUse" value="${esc(value)}"${checked?' checked':''}> ${esc(label)}</label>${f?.imported?` <span class="chip">${t('imported')}</span>`:''}${checked&&loaded?.restart_required?` <span class="badge fit-tight">${t('Restart to apply')}</span>`:''}${f?.warning?`<div class="reason">${esc(f.warning)}</div>`:''}${f?.error?`<div class="reason">${esc(f.error)}</div>`:''}${(f?.warnings||[]).map(w=>`<div class="reason">${esc(w)}</div>`).join('')}</td><td>${esc(f?.layout||'—')}</td><td>${fitted?`${esc(fitted.data??'')} · ${esc(fitted.decisions??'—')} ${t('decisions')}`:esc(typeof f?.fitted_on==='string'?f.fitted_on:'—')}</td><td>${fitted?Object.entries(fitted.per_type||{}).map(([t,n])=>`<span class="chip">${esc(t)} ${esc(n)}</span>`).join(' '):''}</td><td>${thresholdCell(allThresholds(f))}</td><td>${esc(automated||'—')}</td><td>${value&&f?.has_report?`<button type="button" data-report="${esc(value)}">${t('Report')}</button>`:''}</td></tr>`;
  };
  const ctx=d.shipped?.context, available=d.shipped?.file&&ctx, context=available?`${t('Shipped calibration')}: ${esc(shortName(d.shipped.file))} · ${esc(ctx.active?t('Active load settings'):t('Saved load settings'))} · ${esc(ctx.mode)}${ctx.quant?` · ${esc(ctx.quant)}`:''}${ctx.preset?` · ${esc(ctx.preset)}`:''} · ${esc(ctx.layout)}${ctx.adapter?` · adapter ${esc(shortName(ctx.adapter))}`:''}`:t('Shipped default unavailable');
  const selection=d.selected?`${t('Selected custom calibration for next start')}: ${esc(shortName(d.selected))}`:`${t('Selected calibration')}: ${t('Shipped calibration')}`;
  const shipped=available?row(d.shipped,'',`${t('Shipped calibration')} · ${shortName(d.shipped.file)}`):'';
  const reason=layout&&calibrationBlocked?t('The installed Engine cannot calibrate this layout'):'';
  const mismatch=d.layout_mismatch_code?ts('Selected calibration layout differs from the load settings; certified thresholds will not apply.',d.layout_mismatch_code):'';
  const focused=document.activeElement, focusKey=focused?.closest('#calibrationFiles')?{name:focused.name,value:focused.value,refit:focused.dataset.refit,report:focused.dataset.report}:null;
  const help=`<details id="calibrationHelp" class="manager-help"><summary>${t('How calibration works')}</summary><p class="muted">${t("Fits temperatures and certified thresholds on your labelled requests (format: {input}; the simple {run} items with {gold} work too). Decision questions run against a temporary uncalibrated copy of the model, which needs its memory once more while it runs; task questions (classify / verify / extract with gold) are certified on the answers as served, so the engine runs in basal-ui's process instead (cancelling then takes effect when basal-calibrate finishes). Import adds a file fitted elsewhere (basal-calibrate on another machine); one fitted on another model is listed with basal-serve's warning.",{input:'<code>docs/CALIBRATION.md#input</code>',run:'<code>basal-run</code>',gold:'<code>gold</code>'})}</p><p>${t('Input: one labelled Decision per JSONL line with a “state”, non-empty “questions”, and a “gold” answer for each question. Simple basal-run records with “gold” are also accepted.')}</p><p>${t('Example: a choice has probabilities 0.80 and 0.20. For a two-option choice, a Selected calibration with an effective temperature T = 2 maps each probability to pᵢ^(1/T) / Σpⱼ^(1/T). The top confidence becomes √0.80 / (√0.80 + √0.20) = 0.667 (66.7%), down from 80%; the top choice stays the same, but confidence can change whether it clears a certified threshold.')}</p><p>${t('This is an example, not a promised fit result; the fitted value depends on labelled Decisions. The Selected calibration is used the next time the model starts. If it is already loaded, restart it to apply.')}</p><p>${t('To return to the calibration supplied for this execution configuration, select Shipped calibration in the Use column.')}</p></details>`;
  if(!$('#calibrationHelp'))$('#calibrationFiles').insertAdjacentHTML('beforebegin',help);
  const html=`<p class="muted">${context}<br>${selection}<br>${t('Fit layout')}: ${esc(layout||'—')}</p>${!available&&d.shipped?.error?`<p class="reason">${esc(d.shipped.error)}</p>`:''}${reason?`<p class="reason">${esc(reason)}</p>`:''}${mismatch?`<p class="reason">${esc(mismatch)}</p>`:''}<div class="table-wrap"><table><thead><tr><th>${t('Use')}</th><th>${t('Layout')}</th><th>${t('Fitted on')}</th><th>${t('Per type')}</th><th>${t('Certified thresholds')}</th><th>${t('Automated on CERT')}</th><th></th></tr></thead><tbody>${shipped}${d.files.map(f=>row(f,f.file,new Date(f.when*1000).toLocaleString())).join('')}</tbody></table></div>`;
  const content=JSON.stringify([id,html,d.calibrate_layout,d.default_layout,d.files,loaded?.restart_required]);
  if($('#calibrationFiles').dataset.content===content)return;
  $('#calibrationFiles').dataset.content=content; $('#calibrationFiles').innerHTML=html;
  for(const f of d.files||[])if(f.rows){
    const radio=[...$('#calibrationFiles').querySelectorAll('input[name=calibrationUse]')].find(x=>x.value===f.file);
    if(!radio)continue;
    const button=document.createElement('button');button.type='button';button.textContent=t('Refit');button.dataset.refit=f.rows;button.disabled=!f.layout||(!d.calibrate_layout&&f.layout!=='canonical');
    const cell=radio.closest('tr').lastElementChild; cell.append(' ',button);
    if(button.disabled){const reason=document.createElement('span');reason.className='reason';reason.textContent=f.layout?t('The installed Engine cannot calibrate this layout'):t('Cannot determine saved rows layout');cell.append(' ',reason);}
  }
  if(focusKey){const controls=[...$('#calibrationFiles').querySelectorAll('input,button')]; controls.find(el=>focusKey.refit?el.dataset.refit===focusKey.refit:focusKey.report?el.dataset.report===focusKey.report:el.name===focusKey.name&&el.value===focusKey.value)?.focus();}
  $('#calibrationFiles').querySelectorAll('[data-refit]').forEach(b=>b.onclick=()=>act(async()=>{
    if(id!==$('#calibrationModel').value)return;
    await api('/api/calibrate',{method:'POST',body:JSON.stringify({id,input:b.dataset.refit,from_rows:true})});
    if(id!==$('#calibrationModel').value)return;
    toast(t('Calibration refit started'));await refreshStatus();
  }));
  $('#calibrationFiles').querySelectorAll('input[name=calibrationUse]').forEach(r=>r.onchange=()=>act(async()=>{
    if(id!==$('#calibrationModel').value)return;
    const sequence=++calibrationSequence, data=await api('/api/calibrations/select',{method:'POST',body:JSON.stringify({id,file:r.value||null})});
    if(!calibrationCurrent(id,sequence))return;
    renderCalibrationFiles(id,data);
    toast(loaded?t('Calibration selected — restart the model to apply'):t('Calibration selected')); await refreshStatus(); await loadModels();
  }));
  $('#calibrationFiles').querySelectorAll('[data-report]').forEach(b=>b.onclick=()=>act(async()=>{
    if(id!==$('#calibrationModel').value)return;
    const sequence=++calibrationSequence, r=await api(`/api/calibrations/report?id=${encodeURIComponent(id)}&file=${encodeURIComponent(b.dataset.report)}`);
    if(!calibrationCurrent(id,sequence))return;
    $('#reportText').textContent=r.report; renderCalibrationReport(r.details); $('#reportDialog').showModal();
  }));
}
function renderCalibrationReport(details){
  const root=$('#reportDetails');root.innerHTML='';if(!details)return;
  const fitted=details.fitted_on||{}, items=[];
  for(const [key,label] of [['revision','Revision'],['model_files','Model files digest'],['model_content','Model content digest']])if(fitted[key]!=null)items.push(`<dt>${t(label)}</dt><dd>${esc(fitted[key])}</dd>`);
  if(Array.isArray(fitted.kept_shipped)&&fitted.kept_shipped.length)items.push(`<dt>${t('Kept from')}</dt><dd>${esc(fitted.kept_shipped.join(', '))}: ${esc(fitted.kept_shipped_from?.file||'—')}</dd>`);
  const rows=[];
  for(const [target,group] of Object.entries(details.thresholds||{}))for(const [type,e] of Object.entries(group?.per_type||{})){
    if(e&&['icc','design_effect','refuted','kept'].some(k=>e[k]!=null))rows.push(`<tr><td>${esc(target)}</td><td>${esc(type)}</td><td>${esc(e.icc??'—')}</td><td>${esc(e.design_effect??'—')}</td><td>${e.refuted!=null?`${esc(e.refuted)}: ${esc(e.reason||'')}`:''}${e.kept?` ${t('Kept from')} ${esc(fitted.kept_shipped_from?.file||'—')}`:''}</td></tr>`);
  }
  const conformal=[];
  for(const [level,group] of Object.entries(details.conformal?.levels||{}))for(const [type,e] of Object.entries(group?.per_type||{}))if(e)conformal.push(`<tr><td>${esc(level)}</td><td>${esc(type)}</td><td>${esc(e.cert_coverage??'—')}</td><td>${esc(e.cert_mean_size??'—')}</td><td>${esc(e.reason||'')}</td></tr>`);
  root.innerHTML=`${items.length?`<dl>${items.join('')}</dl>`:''}${rows.length?`<div class="table-wrap"><table><thead><tr><th>${t('Max error')}</th><th>${t('Type')}</th><th>ICC</th><th>${t('Design effect')}</th><th>${t('Refuted or kept')}</th></tr></thead><tbody>${rows.join('')}</tbody></table></div>`:''}${conformal.length?`<h4>${t('Conformal results')}</h4><div class="table-wrap"><table><thead><tr><th>${t('Coverage level')}</th><th>${t('Type')}</th><th>${t('CERT coverage')}</th><th>${t('Mean set size')}</th><th>${t('Reason')}</th></tr></thead><tbody>${conformal.join('')}</tbody></table></div>`:''}`;
}
// Load options: the engine mode and basal-serve's runtime settings of one load (basal_ui/options.py)
const GRAPH_MODES=['fast','fast-nocompile','fast-exit','fp8','nvfp4','int8'];
const OPTION_SECTIONS=[
  ['Engine',['revision','adapter','ollama_url','ollama_model','llamacpp_url','http_parallel','quant','attn','dtype','vllm_preset','gpu_memory','vllm_fast_prefill','device','eager_attn','eager_forward','ple_offload','exit_heads','mlx_packed','prepared','compile_scope','graph_memory_gb']],
  ['MLX',['mlx_forward','mlx_compute']],
  ['Determinism & orders',['deterministic','orders','order_average','auto_tau','auto_band']],
  ['Readout',['reread','reread_combine','reread_max_tokens','reread_image']],
  ['Batching',['max_batch','wait_ms','batch_window_ms','soam']],
  ['Caching',['state_cache_gb','state_cache_lock','state_cache_bits','prefix_cache']],
  ['Scheduling',['scheduler','long_lane','long_lane_gdn','long_tokens','long_share','long_slice_ms','rank_max_candidates']],
  ['Server limits',['max_requests','request_timeout','max_body_mb','max_branches','max_prompt_mb','stall_s']],
  ['Context',['layout','context_overflow','truncate_head','max_len']],
  ['Kernels (CUDA graph engine)',['gemma_attn','merge','lean','tree','batches','readout_layer','template_prefix','fp8_accum']],
  ['Quantization',['fp8_scaling','fp8_bf16_layers','quant_load','nvfp4_amax','nvfp4_scope']],
  ['vLLM',['vllm_overlap']],
  ['Gemma 4',['global_attn']],
  ['Calibration',['strict_calibration']],
  ['Experimental',['think','think_tokens','think_python','think_url','think_calibration','think_model','think_adapter','think_memory','think_max_len','think_log','early_exit']],
];
const OPTION_FIELDS={
  max_requests:{label:'Maximum requests',kind:'num',attrs:'min="1" step="1"'},
  request_timeout:{label:'Request timeout (seconds)',kind:'num',attrs:'min="0.001" step="any"'},
  max_body_mb:{label:'Maximum body (MB)',kind:'num',attrs:'min="0.001" step="any"'},
  max_branches:{label:'Maximum branches',kind:'num',attrs:'min="1" step="1"'},
  max_prompt_mb:{label:'Maximum prompt (MB)',kind:'num',attrs:'min="0.001" step="any"'},
  stall_s:{label:'Stall detection (seconds)',kind:'num',attrs:'min="0.001" step="any"'},
  mlx_packed:{label:'MLX packed (opt-in)',kind:'bool',modes:['mlx','mlx-q8']},
  quant:{label:'Quantisation',kind:'select',values:[[null,'as the mode'],['fp8','fp8'],['nvfp4','nvfp4'],['q8','q8 (mlx)']],modes:[...GRAPH_MODES,'mlx','mlx-q8']},
  attn:{label:'Attention kernel',kind:'select',values:['auto','fa2','fa3','fa4','cudnn'],modes:GRAPH_MODES},
  gemma_attn:{label:'Gemma 4 attention (graph engine)',kind:'select',values:['auto','math','flex','fa3','fa3+math'],modes:GRAPH_MODES},
  dtype:{label:'dtype',kind:'select',values:['bfloat16','float16','float32'],modes:[...GRAPH_MODES,'eager','mps','vllm']},
  vllm_fast_prefill:{label:'vLLM KV-sharing fast prefill (Gemma 4)',kind:'select',values:['auto','off'],modes:['vllm']},
  eager_attn:{label:'Gemma 4 eager attention',kind:'text',placeholder:'math, auto or sliding=K,full=K',modes:['eager']},
  eager_forward:{label:'Gemma 4 eager forward',kind:'select',values:[[null,'basal (default)'],['basal','basal'],['hf','hf (transformers)']],modes:['eager']},
  ple_offload:{label:'Per-layer embeddings in host memory (Gemma 4 E2B / E4B)',kind:'bool',modes:['eager']},
  exit_heads:{label:'Exit heads directory',kind:'text',placeholder:'<model>/exit_heads',modes:['fast-exit']},
  merge:{label:'Merged projections',kind:'select',values:['auto','on','off'],modes:GRAPH_MODES},
  lean:{label:'Lean layer function',kind:'select',values:['off','auto','on','pass2'],modes:GRAPH_MODES},
  tree:{label:'Pass-2 trie mask',kind:'select',values:['dense','auto','flex'],modes:GRAPH_MODES},
  batches:{label:'Batch rows',kind:'select',values:['auto','compact','default','fine'],modes:GRAPH_MODES},
  readout_layer:{label:'Readout-only last layer',kind:'select',values:['off','auto','on'],modes:GRAPH_MODES},
  template_prefix:{label:'Template prefix computed once',kind:'select',values:['auto','on','off'],modes:GRAPH_MODES},
  fp8_accum:{label:'FP8 accumulation',kind:'select',values:['fast','full'],modes:GRAPH_MODES},
  strict_calibration:{label:'Refuse a calibration fitted on another model (--strict-calibration)',kind:'bool'},
  vllm_preset:{label:'vLLM preset',kind:'select',values:['default','deterministic'],modes:['vllm']},
  gpu_memory:{label:'GPU memory share',kind:'num',attrs:'min="0" max="1" step="any"',modes:['vllm','sglang']},
  device:{label:'Device',kind:'select',values:[[null,'auto'],'cuda','mps','cpu'],modes:['eager','mps']},
  ollama_url:{label:'Ollama URL',kind:'text',modes:['ollama']},
  ollama_model:{label:'Ollama model',kind:'text',placeholder:'derived from the model',modes:['ollama']},
  llamacpp_url:{label:'llama-server URL',kind:'text',modes:['llamacpp']},
  http_parallel:{label:'Parallel HTTP requests',kind:'num',attrs:'min="1" step="1"',modes:['ollama','llamacpp']},
  deterministic:{label:'Deterministic (decisions independent of batching)',kind:'bool'},
  orders:{label:'Option orders',kind:'select',values:[[null,'model default'],'1','2','auto','2le4','2le8']},
  auto_tau:{label:'auto: margin τ',kind:'num',attrs:'min="0" max="1" step="0.05"'},
  auto_band:{label:'auto: band (low, high)',kind:'band'},
  max_batch:{label:'Max batch',kind:'num',attrs:'min="1" step="1"'},
  wait_ms:{label:'Wait (ms)',kind:'num',attrs:'min="0" step="0.5"'},
  batch_window_ms:{label:'Batch window (ms)',kind:'num',attrs:'min="0" step="0.5"'},
  soam:{label:'SOAM (shared option attention mask)',kind:'select'},
  state_cache_gb:{label:'State cache (GB)',kind:'num',attrs:'min="0" step="0.5"'},
  prefix_cache:{label:'Prefix cache',kind:'bool'},
  scheduler:{label:'Scheduler',kind:'select',values:['auto','on','off']},
  long_lane:{label:'Long-request lane',kind:'select'},
  long_tokens:{label:'Long request from (tokens)',kind:'num',attrs:'min="1" step="1"'},
  long_share:{label:'Long lane share',kind:'num',attrs:'min="0" max="1" step="0.05"'},
  long_slice_ms:{label:'Long lane slice (ms)',kind:'num',attrs:'min="0" step="1"'},
  layout:{label:'Prompt layout (prompt-format-2 models)',kind:'select',values:[[null,'model default (basal.json)'],['canonical','canonical'],['state_twice','state_twice (state read twice)'],['qfirst','qfirst (question first, one pass per question)']]},
  context_overflow:{label:'Prompt over the context',kind:'select',values:[['truncate','truncate the state'],['refuse','refuse (422)']]},
  truncate_head:{label:'Kept from the beginning',kind:'percent'},
  max_len:{label:'Max length (vLLM / SGLang)',kind:'num',attrs:'min="512" max="131072" step="512"',placeholder:'API server setting'},
  revision:{label:'Model revision',kind:'text',placeholder:'latest (main)'},
  adapter:{label:'LoRA adapter directory (merged at load)',kind:'text',placeholder:'/path/to/adapter'},
  think:{label:'Thinking (reason before low-margin decisions)',kind:'bool'},
  think_tokens:{label:'Reasoning tokens',kind:'num',attrs:'min="1" step="32"',think:true},
  think_python:{label:'Python with vLLM',kind:'text',placeholder:'basal-ui’s Python',think:true},
  think_url:{label:'Running think server URL',kind:'text',placeholder:'start one',think:true},
  think_calibration:{label:'Readout-2 calibration',kind:'text',placeholder:'<model>/CALIBRATION.think.json or off',think:true},
  think_model:{label:'Think weights',kind:'text',placeholder:'<model>/think/',think:true},
  think_adapter:{label:'LoRA adapter',kind:'text',placeholder:'<model>/think/adapter',think:true},
  think_memory:{label:'vLLM GPU memory fraction',kind:'num',attrs:'min="0" max="1" step="any"',think:true},
  think_max_len:{label:'vLLM context',kind:'num',attrs:'min="512" step="512"',think:true},
  think_log:{label:'vLLM log file',kind:'text',placeholder:'basal-think-vllm.log',think:true},
  early_exit:{label:'Early exit (default policy)',kind:'select',values:['off','0.999','0.995','0.99','0.98']},
  prepared:{label:'Prepared kernels',kind:'text',placeholder:'auto, off or a directory',compiledGraph:true},
  compile_scope:{label:'Compile scope',kind:'select',values:['model','layer'],graphOnly:true,compiledOnly:true},
  graph_memory_gb:{label:'Graph memory (GiB)',kind:'num',attrs:'min="0" step="any"',placeholder:'free memory at start-up',graphOnly:true},
  mlx_forward:{label:'MLX forward',kind:'select',values:['mlx-lm','basal'],modes:['mlx','mlx-q8']},
  mlx_compute:{label:'MLX compute',kind:'select',values:['auto','bf16'],modes:['mlx','mlx-q8']},
  order_average:{label:'Average K option orders',kind:'num',attrs:'min="2" step="1"',placeholder:'off'},
  reread:{label:'Reread uncertain answers below',kind:'num',attrs:'min="0" max="1" step="any"',placeholder:'off'},
  reread_combine:{label:'Reread combination',kind:'select',values:['mean','second']},
  reread_max_tokens:{label:'Reread requests up to (tokens)',kind:'num',attrs:'min="1" step="1"'},
  reread_image:{label:'Reread images at (soft tokens)',kind:'select',values:[[null,'off'],[70,'70'],[140,'140'],[280,'280'],[560,'560'],[1120,'1120']],numeric:true},
  state_cache_lock:{label:'State cache under the launch lock',kind:'bool',graphOnly:true},
  state_cache_bits:{label:'State cache precision',kind:'select',values:[[16,'16-bit'],[8,'8-bit (about 1.7x more states)']],numeric:true,graphOnly:true},
  long_lane_gdn:{label:'Long-request lane on Qwen3.5 (opt-in)',kind:'bool'},
  rank_max_candidates:{label:'Rank candidates per request',kind:'num',attrs:'min="1" step="1"'},
  fp8_scaling:{label:'FP8 scaling',kind:'select',values:['auto','row','block'],quants:'fp8'},
  fp8_bf16_layers:{label:'bf16 edge layers',kind:'num',attrs:'min="0" step="1"',quants:'fp8 nvfp4 int8'},
  quant_load:{label:'Quantise from',kind:'select',values:[['gpu','GPU memory'],['cpu','host memory']],quants:'fp8 nvfp4 int8'},
  nvfp4_amax:{label:'NVFP4 amax file',kind:'text',placeholder:'the model’s NVFP4_AMAX.json',quants:'nvfp4'},
  nvfp4_scope:{label:'NVFP4 scope',kind:'select',values:['all','mlp'],quants:'nvfp4'},
  vllm_overlap:{label:'Overlapping engine calls (opt-in)',kind:'bool',modes:['vllm']},
  global_attn:{label:'Global attention kernel',kind:'select',values:['flex','triton'],graphOnly:true},
};
// action: "load" (Model manager), "save" (Models: set up the options of the next load), "restart" (a loaded model)
const optionsButton=(id,media=false,action='load')=>`<button type="button" class="options-model outline-action" data-id="${esc(id)}" data-media="${media}" data-action="${action}" title="${t({load:'Load with options',save:'Set up the load options',restart:'Restart with other load options'}[action])}">⚙${t({load:' Options',save:' Setup',restart:''}[action])}</button>`;
document.body.insertAdjacentHTML('beforeend',`<dialog id="loadOptions" class="confirm-dialog options-dialog" aria-labelledby="loadOptionsTitle"><h3 id="loadOptionsTitle">${t('Load options')}</h3><p id="optionsModel" class="muted"></p><p id="optionsSetupNote" class="muted option-note" hidden>${t('Media loads choose their mode (eager or vLLM) when loading from Model manager.')}</p><div id="optionsForm"></div><div id="optionsError" class="error-box" role="alert" hidden></div><div class="dialog-actions"><label><input type="checkbox" id="optionsRemember"> ${t('Remember for this model')}</label><button type="button" id="optionsReset">${t('Reset to defaults')}</button><button type="button" id="optionsCancel">${t('Cancel')}</button><button type="button" id="optionsApply" class="primary">${t('Load')}</button></div></dialog>`);
$('#optionsModel').insertAdjacentHTML('afterend',`<div id="loadPresetControls" class="controls"><select id="loadPresetSelect" aria-label="${t('Load preset')}"></select><button type="button" id="applyLoadPreset">${t('Apply')}</button><button type="button" id="saveLoadPreset">${t('Save as…')}</button><button type="button" id="deleteLoadPreset">${t('Delete')}</button></div>`);
$('#saveLoadPreset').onclick=()=>promptPresetName('load');
$('#applyLoadPreset').onclick=()=>{const v=presetData.load?.[$('#loadPresetSelect').value];if(v)renderOptionsForm({...optionsState.data.defaults,...v});};
$('#deleteLoadPreset').onclick=()=>act(async()=>{const n=$('#loadPresetSelect').value;if(n)await deletePreset('load',n);});
$('#loadPresetSelect').onchange=()=>$('#deleteLoadPreset').disabled=!$('#loadPresetSelect').value;
let optionsState=null, optionsSequence=0;
const optionValue=v=>v===null||v===undefined?'':String(v);
function optionInput(key, value) {
  const f=OPTION_FIELDS[key], id=`opt-${key}`;
  if(f.kind==='bool')return `<label><input type="checkbox" id="${id}"${value?' checked':''}> ${esc(t(f.label))}</label>`;
  const listed=(optionsState.data.load_choices?.[key]||f.values||[]).map(v=>Array.isArray(v)?v:[v,v]);
  const input=f.kind==='select'?`<select id="${id}">${listed.map(([v,l])=>`<option value="${esc(optionValue(v))}"${optionValue(v)===optionValue(value)?' selected':''}>${esc(t(l))}</option>`).join('')}${listed.some(([v])=>optionValue(v)===optionValue(value))?'':`<option value="${esc(optionValue(value))}" selected>${esc(value)}</option>`}</select>`
    :f.kind==='band'?`<span class="controls"><input type="number" id="${id}-lo" min="0" max="1" step="0.05" value="${esc(value?.[0])}" aria-label="${esc(t(f.label))} ${t('low')}"><input type="number" id="${id}-hi" min="0" max="1" step="0.05" value="${esc(value?.[1])}" aria-label="${esc(t(f.label))} ${t('high')}"></span>`
    :f.kind==='percent'?`<span class="controls"><input type="range" id="${id}" min="0" max="100" step="1" value="${Math.round(Number(value)*100)}"><output id="${id}-out">${Math.round(Number(value)*100)}%</output></span>`
    :`<input type="${f.kind==='num'?'number':'text'}" id="${id}" value="${esc(optionValue(value))}" placeholder="${esc(t(f.placeholder||''))}" ${key==='adapter'?'list="ownedAdapters"':''} ${f.attrs||''}>${key==='adapter'?`<datalist id="ownedAdapters">${(optionsState.data.adapters||[]).map(path=>`<option value="${esc(path)}"></option>`).join('')}</datalist><p class="muted">${t('Choose a result or enter a custom adapter path. Saved settings apply on the next load.')}</p>`:''}`;
  const unavailable=optionsState.data.load_choices?.[key]?.length<=1;
  return `<label for="${f.kind==='band'?`${id}-lo`:id}">${esc(t(f.label))}</label>${input}${unavailable?`<small class="reason">${t('This option is unavailable in the installed Engine.')}</small>`:''}`;
}
const optionSectionOpen=new Map();  // section title → open, as the user left it (this session)
function renderOptionsForm(values) {
  const d=optionsState.data, list=optionsState.media?d.media_modes:d.modes, defaultMode=list.find(m=>m.default)?.mode;
  const mode=list.some(m=>m.mode===values.mode)?values.mode:defaultMode;
  const modes=`<div class="option-modes">${list.map(m=>{const reason=ts(m.reason,m.reason_code,m.reason_params);return `<label class="option-mode${m.available?'':' unavailable'}" title="${esc(reason||'')}"><input type="radio" name="optMode" value="${esc(m.mode)}"${m.mode===mode?' checked':''}${m.available?'':' disabled'}> <span>${esc(m.mode)}${m.default?` <span class="chip">${t('default')}</span>`:''}</span>${reason?`<small>${esc(reason)}</small>`:''}</label>`;}).join('')}</div>${optionsState.media?`<p class="muted">${t('With media (--media on) the model is served with --mode eager, or with --mode vllm on an NVIDIA GPU with basal[vllm].')}</p>`:''}`;
  const experimental='<p class="muted option-note" id="optExperimentalNote"></p>';
  // collapsible sections: Engine and any section with a non-default value open, unless the user toggled it this session
  const changed=keys=>keys.some(k=>JSON.stringify(values[k])!==JSON.stringify(d.defaults[k]));
  const isOpen=(title,keys)=>optionSectionOpen.get(title)??(title==='Engine'||changed(keys));
  $('#optionsForm').innerHTML=OPTION_SECTIONS.map(([title,keys])=>`<details class="option-section" data-section="${esc(title)}"${isOpen(title,keys)?' open':''}><summary>${esc(t(title))}</summary>${title==='Engine'?modes:''}<div class="option-grid">${keys.map(k=>`<div class="opt-field" data-opt="${k}"${OPTION_FIELDS[k].modes?` data-modes="${OPTION_FIELDS[k].modes.join(' ')}"`:''}${OPTION_FIELDS[k].quants?` data-quants="${OPTION_FIELDS[k].quants}"`:''}${OPTION_FIELDS[k].graphOnly?' data-graph-only':''}${OPTION_FIELDS[k].compiledGraph?' data-compiled-graph':''}${OPTION_FIELDS[k].compiledOnly?' data-compiled-only':''}>${optionInput(k,values[k])}${d.unavailable?.[k]?`<small class="option-unavailable">${esc(t(d.unavailable[k]))}</small>`:''}</div>`).join('')}</div>${title==='Experimental'?experimental:title==='Quantization'?`<p class="muted">${t('Inactive graph and quantization settings remain saved and are not passed to the engine.')}</p>`:title==='Caching'?`<p class="muted">${t('State cache reuses the longest cached prefix of growing or edited states, then computes the changed suffix. Its GB budget consumes GPU memory alongside weights and graphs; reduce it if memory is tight. No cache-hit counters are reported.')}</p>`:title==='Kernels (CUDA graph engine)'?`<p class="muted">${t('auto uses compact rows where supported. default uses padded graphs; fine captures more shapes and takes longer to start. compact needs supported attention kernels and more GPU memory (about 6 GB extra on measured RTX 3090 runs). Unsupported combinations show the engine’s refusal in the model row and Logs.')}</p>`:title==='Engine'?'<p class="muted" id="optPackedNote"></p>':''}</details>`).join('');
  $('#optionsForm').querySelectorAll('details.option-section > summary').forEach(s=>s.onclick=()=>optionSectionOpen.set(s.parentElement.dataset.section,!s.parentElement.open));  // a user's click (or Enter / Space), not the initial open
  $('#optionsForm').querySelectorAll('input[type=range]').forEach(r=>r.oninput=()=>{$(`#${r.id}-out`).textContent=`${r.value}%`;});
  $('#optionsForm').onchange=()=>updateOptionVisibility();
  updateOptionVisibility();
  Object.entries(d.limits_available||{}).forEach(([key,available])=>{const el=$(`#opt-${key}`);el.disabled=!available;if(!available){el.title=t('This option is not available in the installed Engine.');el.insertAdjacentHTML('afterend',`<small>${t('This option is not available in the installed Engine.')}</small>`);}});
}
const optionModes=()=>optionsState.media?optionsState.data.media_modes:optionsState.data.modes;
function selectedOptionMode() { return $('#optionsForm input[name=optMode]:checked')?.value||optionModes().find(m=>m.default)?.mode; }
function updateOptionVisibility() {
  const mode=selectedOptionMode(), think=optionsState.data.think||{};
  const packed=$('#opt-mlx_packed'), packedReason=optionsState.data.mlx_packed_reason;
  const packedReasonText=ts(packedReason,optionsState.data.mlx_packed_reason_code,optionsState.data.mlx_packed_reason_params);
  packed.disabled=Boolean(packedReason)||optionsState.media||!['mlx','mlx-q8'].includes(mode);
  $('#optPackedNote').textContent=mode==='mps'?t('Packed PyTorch execution: choose Device cpu for the CPU path, or mps for Apple Silicon. The CPU default remains eager.'):packedReasonText||t('MLX packed is off by default. Measured on an Apple M5 Pro (basal 2.3.1, #36): basal-2.0-4.5B 134 → 88 ms per two-order decision, mini 47 → 31 ms, the same decisions as the KV-cache path in bf16 (mlx-q8 on the 4.5B: 0.955 instead of 0.977 agreement). Compatible Llama groups with prefix plus all suffixes up to 512 tokens use packed rows; longer groups keep the KV-cache path.');
  $('#opt-device option[value=cuda]').disabled=mode==='mps';
  $('#optionsForm').querySelectorAll('[data-modes]').forEach(x=>x.hidden=!optionsState.data.unavailable?.[x.dataset.opt]&&!x.dataset.modes.split(' ').includes(mode));
  const modeInfo=optionModes().find(m=>m.mode===mode), graph=modeInfo?.kind==='graph', compiled=Boolean(modeInfo?.compiled), quant=$('#opt-quant').value||mode;
  $('#optionsForm').querySelectorAll('[data-graph-only],[data-compiled-graph],[data-quants]').forEach(x=>{
    const applicable=x.hasAttribute('data-compiled-graph')?(compiled&&(graph||modeInfo?.kind==='exit')):graph&&(!x.hasAttribute('data-compiled-only')||compiled)&&(!x.dataset.quants||x.dataset.quants.split(' ').includes(quant));
    x.hidden=!optionsState.data.unavailable?.[x.dataset.opt]&&!applicable;
  });
  // thinking: basal-2.0 4.5B with vLLM (here, in another environment, or a running server); early exit: fast-exit
  const thinkBox=$('#opt-think'), exitBox=$('#opt-early_exit');
  thinkBox.disabled=!think.model; if(!think.model)setChecked(thinkBox,false);
  Object.entries(OPTION_FIELDS).filter(([,f])=>f.think).forEach(([k])=>{$(`[data-opt="${k}"]`).hidden=!thinkBox.checked;});
  exitBox.disabled=mode!=='fast-exit'; if(exitBox.disabled)exitBox.value='off';
  const notes=[];
  if(!think.model)notes.push(ts(think.reason,think.reason_code,think.reason_params));
  else if(!think.vllm)notes.push(t('vLLM is not installed in basal-ui’s environment: give the Python of one that has it, or the URL of a running think server.'));
  if(mode!=='fast-exit')notes.push(t('Early exit needs --mode fast-exit (the exit heads of basal-1.0, bf16 on a CUDA GPU).'));
  for(const key of ['soam','long_lane']) {
    const el=$(`#opt-${key}`), unavailable=(optionsState.data.load_choices?.[key]||[]).length<=1;
    el.disabled=unavailable; el.title=unavailable?t('This option is unavailable in the installed Engine.'):'';
  }
  // engine-gated options (the adapter, the engine 2.5 switches): the installed basal-serve lacks the flag
  for(const [key,reason] of Object.entries(optionsState.data.unavailable||{})){
    const el=$(`#opt-${key}`);
    if(!el)continue;
    el.disabled=true;
    el.title=t(reason);
  }
  $('#optExperimentalNote').textContent=notes.join(' ');
}
function collectOptions() {
  const d=optionsState.data, out={}, defaultMode=optionModes().find(m=>m.default)?.mode, mode=selectedOptionMode();
  out.mode=mode===defaultMode?null:mode;
  for(const [key,f] of Object.entries(OPTION_FIELDS)) {
    if(f.kind==='band'){const lo=$(`#opt-${key}-lo`)?.value, hi=$(`#opt-${key}-hi`)?.value;out[key]=!lo||!hi?d.defaults[key]:[Number(lo),Number(hi)];continue;}
    const el=$(`#opt-${key}`);
    if(!el)continue;
    if(optionsState.data.unavailable?.[key]){out[key]=f.kind==='bool'?el.checked:f.kind==='num'?(el.value===''?d.defaults[key]:Number(el.value)):f.kind==='select'?(el.value===''?null:(f.numeric?Number(el.value):el.value)):(el.value.trim()||d.defaults[key]);continue;}
    if((el.closest('[hidden]')&&!f.quants&&!f.graphOnly&&!f.compiledGraph)||el.disabled)continue;
    if(f.kind==='bool')out[key]=el.checked;
    else if(f.kind==='percent')out[key]=Number(el.value)===Math.round(d.defaults[key]*100)?d.defaults[key]:Number(el.value)/100;
    else if(f.kind==='num')out[key]=el.value===''?d.defaults[key]:Number(el.value);
    else if(f.kind==='select')out[key]=el.value===''?null:(f.numeric?Number(el.value):el.value);
    else out[key]=el.value.trim()||d.defaults[key];
  }
  return Object.fromEntries(Object.entries(out).filter(([k,v])=>JSON.stringify(v)!==JSON.stringify(d.defaults[k])));
}
async function openLoadOptions(id, media=false, action='load', initialMode=null) {
  const sequence=++optionsSequence, dialog=$('#loadOptions'), replacing=dialog.open;
  const current=()=>sequence===optionsSequence && (!replacing||dialog.open);
  let data;
  try{data=await api(`/api/models/options?id=${encodeURIComponent(id)}`);}
  catch(e){if(current())throw e;return;}
  if(!current())return;
  await loadPresets(current);
  if(!current())return;
  const loaded=(statusCache?.models||[]).find(m=>m.id===id), restart=action==='restart', save=action==='save';
  const trigger=document.activeElement?.closest('.options-model');
  optionsState={id,media,restart,save,data,initialMode,trigger};
  $('#optionsModel').textContent=`${id}${media?` · ${t('with media')}`:''}${restart?` · ${t('restarts the running model')}`:save?` · ${t('kept for the next load')}`:''}`;
  $('#optionsApply').textContent=restart?t('Restart model'):save?t('Save'):t('Load');
  $('#optionsSetupNote').hidden=!save;
  $('#optionsRemember').closest('label').hidden=save;  // Save always remembers
  setChecked($('#optionsRemember'),initialMode?false:data.saved);
  renderOptionsForm(restart&&loaded?{...data.defaults,...loaded.options}:{...data.options,...(initialMode?{mode:initialMode}:{})});
  $('#optionsError').hidden=true;
  renderLoadPresets();
  $('#loadPresetSelect').value='';
  $('#deleteLoadPreset').disabled=true;
  dialog.showModal();
  $('#optionsForm').scrollTop=0;  // the dialog is reused: another model's options start at the top
}
document.addEventListener('click',e=>{const b=e.target.closest('.options-model');if(b){$('#modelLoaderDialog').close();openLoadOptions(b.dataset.id,b.dataset.media==='true',b.dataset.action).catch(error=>toast(error.message,'error'));}});
$('#optionsCancel').onclick=()=>$('#loadOptions').close();
$('#optionsReset').onclick=()=>renderOptionsForm(optionsState.data.defaults);
$('#optionsApply').onclick=async()=>{
  const {id,media,restart,save,data,initialMode,trigger}=optionsState, options=collectOptions(), remember=save||$('#optionsRemember').checked;
  $('#optionsApply').disabled=true;
  try{
    const invalid=[...$('#optionsForm').querySelectorAll('input,select')].find(el=>!el.disabled&&!el.closest('[hidden]')&&(!el.checkValidity()||(['opt-reread','opt-graph_memory_gb'].includes(el.id)&&el.value!==''&&Number(el.value)<=0)));
    if(invalid){invalid.setAttribute('aria-invalid','true');invalid.focus();throw new Error(t('Check the value of {option}.',{option:OPTION_FIELDS[invalid.id.slice(4)]?.label?t(OPTION_FIELDS[invalid.id.slice(4)].label):invalid.id}));}
    for(const [key,reason] of Object.entries(data.unavailable||{}))if(Object.hasOwn(options,key))throw new Error(t('Load option {option}: {reason}',{option:key,reason:t(reason)}));
    if(remember||data.saved&&!initialMode)await withPending('',async()=>{await api('/api/models/options',{method:'PUT',body:JSON.stringify({id,media,options:remember?options:{}})});if(id===$('#calibrationModel').value)loadCalibrations();});
    if(save){$('#loadOptions').close();toast(t('Load options saved for {model}',{model:shortName(id)}));await loadModels();const replacement=[...document.querySelectorAll('.options-model')].find(b=>b.dataset.id===id&&b.dataset.action==='save'&&b.dataset.media===String(media)&&b.getClientRects().length);(replacement|| (trigger?.isConnected?trigger:null))?.focus();return;}
    await withPending('',async()=>{
      if(restart)await api('/api/restart',{method:'POST',body:JSON.stringify({id,options})});
      else{statusSequence++;await api('/api/load',{method:'POST',body:JSON.stringify({id,...(media?{media:true}:{}),options})});}
      $('#loadOptions').close(); toast(restart?t('Restarting {model}',{model:shortName(id)}):t('Model load started')); await refreshStatus();
    });
  }catch(e){$('#optionsError').textContent=e.message;$('#optionsError').hidden=false;await refreshStatus();}
  finally{$('#optionsApply').disabled=false;}
};
function syncHistoryModels(models) {
  const select=$('#historyModel'), current=select.value, ids=[...new Set([...models,...(current?[current]:[])])];
  if(JSON.stringify([...select.options].map(o=>o.value).slice(1))===JSON.stringify(ids))return;
  select.innerHTML=`<option value="">${t('All models')}</option>`+ids.map(id=>`<option value="${esc(id)}">${esc(id)}</option>`).join('');
  select.value=current;
}
let historySequence=0;
async function loadHistory(mode='reset') {
  clearTimeout(historyTimer);
  if($('#history').hidden)return;
  const sequence=++historySequence;
  const params=new URLSearchParams({limit:'100'}), query=$('#historySearch').value.trim();
  if($('#historyModel').value)params.set('model',$('#historyModel').value);
  if(historySource)params.set('source',historySource);
  if(query)params.set('q',query);
  if(mode==='more'&&historyBefore)params.set('before',historyBefore);
  if(mode==='poll')params.set('order','asc');
  if(mode==='poll'&&historyAfter)params.set('after',historyAfter);
  try{
    let d, items=[], pollCursor=null;
    do{
      d=await api(`/api/history?${params}`);
      const page=d.items||[]; items.push(...page);
      if(mode==='poll'&&page.length)pollCursor=page.at(-1).id;
      if(mode!=='poll'||page.length<100)break;
      params.set('after',page.at(-1).id);
    }while(sequence===historySequence);
    if(sequence!==historySequence)return;  // the filter changed meanwhile: that query's own fetch renders
    syncHistoryModels(d.models||[]);
    if(mode==='reset'){historyRows=new Map();historyOpen.clear();historyBrowsingOlder=false;}
    if(mode==='more')historyBrowsingOlder=true;
    items.forEach(x=>historyRows.set(x.id,x));
    if(mode!=='poll')$('#historyMore').hidden=items.length<100;
    let sorted=[...historyRows.values()].sort((a,b)=>b.ts-a.ts);
    if(mode==='reset'){historyAfter=items[0]?.id||null;historyBefore=items.at(-1)?.id||null;}
    else if(mode==='more'&&items.length)historyBefore=items.at(-1).id;
    else if(mode==='poll'){historyAfter=pollCursor||historyAfter;if(!historyBefore)historyBefore=items[0]?.id||null;}
    let trimmed=false;
    if(mode==='poll'&&!historyBrowsingOlder&&sorted.length>HISTORY_LIVE_MAX){
      sorted=sorted.slice(0,HISTORY_LIVE_MAX);
      historyRows=new Map(sorted.map(x=>[x.id,x]));
      [...historyOpen.keys()].forEach(id=>{if(!historyRows.has(id))historyOpen.delete(id);});
      historyBefore=sorted.at(-1).id; $('#historyMore').hidden=false;
      trimmed=true;
    }
    if(mode!=='poll'||items.length||trimmed||!$('#historyTable table'))renderHistory(sorted);
  }catch(e){if(sequence!==historySequence)return;$('#historyTable').innerHTML=`<div class="error-box">${esc(e.message)}</div>`;}
  if(!$('#history').hidden&&sequence===historySequence)historyTimer=setTimeout(()=>loadHistory('poll'),5000);
}
function renderHistory(items) {
  const flags=x=>`${x.deferred?` <span class="badge fit-too_large">${t('deferred')}</span>`:''}${x.truncated?` <span class="badge fit-tight">${t('truncated')}</span>`:''}`;
  const focused=$('#historyTable').contains(document.activeElement)?document.activeElement.closest('[data-history]')?.dataset.history:null;
  $('#historyTable').innerHTML=items.length?`<table><thead><tr><th>${t('Time')}</th><th>${t('Model')}</th><th>${t('Source')}</th><th>${t('State')}</th><th>${t('Answers')}</th><th>${t('Latency')}</th><th>${t('Status')}</th></tr></thead><tbody>${items.map(x=>`<tr class="history-row" data-history="${esc(x.id)}"><td><button type="button" class="history-open" aria-expanded="${historyOpen.has(x.id)}" title="${esc(new Date(x.ts*1000).toISOString())}">${esc(clock(x.ts))}</button></td><td title="${esc(x.model)}">${esc(shortName(x.model))}${x.server?` · ${esc(x.server)} ${comparisonBadge()}`:''}</td><td><span class="chip">${esc(t(x.source))}</span></td><td class="muted history-state">${esc(x.state_preview)}</td><td>${Object.entries(x.answers||{}).map(([n,a])=>`<span class="chip">${esc(n)}: ${esc(a.best??'—')} (${pct(a.confidence)})</span>`).join(' ')}${flags(x)}</td><td>${num(x.latency_ms,0)} ms</td><td><span class="badge ${x.status>=200&&x.status<300?'fit-fits':'fit-too_large'}">${esc(x.status)}</span></td></tr>`).join('')}</tbody></table>`:`<div class="empty">${t('No decisions yet — try the Playground.')}</div>`;
  $('#historyTable').querySelectorAll('[data-history]').forEach(row=>{
    row.onclick=()=>act(()=>toggleHistory(row));  // pointer users click anywhere on the row
    const open=$('.history-open',row);
    open.onclick=e=>{e.stopPropagation();act(()=>toggleHistory(row));};  // keyboard: Tab to the time, Enter
    if(historyOpen.has(row.dataset.history))row.after(historyDetailRow(historyOpen.get(row.dataset.history)));
    if(row.dataset.history===focused)open.focus();  // a live refresh must not drop keyboard focus
  });
}
async function toggleHistory(row) {
  const id=row.dataset.history, next=row.nextElementSibling, open=$('.history-open',row);
  if(next?.classList.contains('history-detail')){next.remove();historyOpen.delete(id);open.setAttribute('aria-expanded','false');return;}
  if(historyOpen.has(id)){row.after(historyDetailRow(historyOpen.get(id)));open.setAttribute('aria-expanded','true');return;}
  if(row.dataset.loading)return;
  row.dataset.loading='true';
  try{
    const record=await api(`/api/history/${encodeURIComponent(id)}`);
    if(!row.isConnected)return;
    historyOpen.set(id,record); row.after(historyDetailRow(record)); open.setAttribute('aria-expanded','true');
  }finally{delete row.dataset.loading;}
}
function historyDetailRow(x) {
  const tr=document.createElement('tr'); tr.className='history-detail';
  tr.innerHTML=`<td colspan="7"><div class="history-panes"><div><strong>${t('Recorded request')}</strong><pre class="history-request"></pre></div><div><strong>${t('Response')}</strong><pre class="history-response"></pre></div></div><div class="controls"><button type="button" class="copy-request">${t('Copy request')}</button><button type="button" class="replay-request">${t('Replay in Playground')}</button></div><div class="history-replay-error error-box" role="alert" hidden></div></td>`;
  $('.history-request',tr).textContent=JSON.stringify(x.request,null,2);
  $('.history-response',tr).textContent=JSON.stringify(x.response,null,2);
  $('.copy-request',tr).onclick=()=>copyText(JSON.stringify(x.request,null,2),t('Request copied'));
  const replay=$('.replay-request',tr), error=$('.history-replay-error',tr);
  if(x.replay_error){replay.disabled=true;error.textContent=historyReplayError(x);error.hidden=false;}
  replay.onclick=()=>replayRequest(x);
  return tr;
}
let replayIntent=0;
const historyReplayError=x=>x.replay_error_code==='history_audio_unavailable'?t('History audio is unavailable or has expired.'):x.replay_error;
async function replayRequest(x) {
  const intent=++replayIntent, context=location.hash, needsAudio=Boolean(x.replay_requires_audio);
  if(needsAudio){try{x=await api(`/api/history/${encodeURIComponent(x.id)}?replay=true`);}catch(e){if(intent===replayIntent)toast(e.message,'error');return;}if(intent!==replayIntent||context!==location.hash)return;}
  if(x.replay_error||!x.replay_request){toast(historyReplayError(x)||t('This request cannot be replayed.'),'error');return;}
  if(needsAudio && (!Array.isArray(x.replay_request.media) || !x.replay_request.media.some(m=>m?.type==='audio' && typeof m.data==='string' && m.data.length>0) || x.replay_request.media.some(m=>!m || !['audio','image'].includes(m.type) || typeof m.data!=='string' || !/^(?:[A-Za-z0-9+/]+={0,2}|data:[^,]+;base64,[A-Za-z0-9+/]+={0,2})$/.test(m.data)))){toast(t('History audio is unavailable or has expired.'),'error');return;}
  if(needsAudio){try{if(!Object.hasOwn(x.replay_request,'state') || x.replay_request.state==null || !x.replay_request.questions || typeof x.replay_request.questions!=='object')throw new Error();for(const m of x.replay_request.media){if(!atob(m.data.replace(/^data:[^,]+;base64,/,'')))throw new Error();}}catch{toast(t('History audio is unavailable or has expired.'),'error');return;}}
  if(!readyModels().some(m=>m.id===x.model)){toast(t('Model {model} is not loaded',{model:x.model}),'error');return;}
  const model=readyModels().find(m=>m.id===x.model);
  if(model.kind==='comparison'){
    const primary=readyModels().filter(m=>m.kind!=='comparison');
    if(!primary.length){toast(t('Load a basal model before replaying a Comparison.'),'error');return;}
    if(!primary.some(m=>m.id===selectedModel))selectedModel=primary[0].id;
  }else selectedModel=x.model;
  localStorage.setItem('basal-ui.model',selectedModel);
  $('#playgroundModel').value=selectedModel; setPlaygroundMedia(readyModels().find(m=>m.id===selectedModel)?.media||[]);
  $('#results').innerHTML='';$('#rawDetails').hidden=true;$('#decideError').hidden=true;
  setRequest(model.kind==='comparison'?{...x.replay_request,model:selectedModel}:x.replay_request,[],true);
  showView('playground',true);
  if(model.kind==='comparison')DecisionTools.selectComparison(model.id);
}
function resetHistory(){historyAfter=null;historyBefore=null;historyBrowsingOlder=false;return loadHistory('reset');}
$('#historySearch').oninput=()=>{clearTimeout(historyDebounce);historyDebounce=setTimeout(resetHistory,300);};
$('#historyModel').onchange=resetHistory;
$('#historySource').querySelectorAll('[data-source]').forEach(b=>{const active=b.dataset.source===historySource;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});
$('#historySource').onclick=e=>{const b=e.target.closest('[data-source]');if(!b)return;historySource=b.dataset.source;$('#historySource').querySelectorAll('[data-source]').forEach(x=>{const active=x===b;x.classList.toggle('active',active);x.setAttribute('aria-pressed',String(active));});resetHistory();};
$('#historyMore').onclick=()=>loadHistory('more');
$('#clearHistory').onclick=async()=>{
  if(!await confirmDialog({title:t('Clear history?'),description:t('Every recorded Decision is deleted, including scheduled Batch.'),confirmLabel:t('Clear history'),destructive:true}))return;
  await act(async()=>{const d=await api('/api/history',{method:'DELETE'}); toast(tp(d.cleared,'{n} decision deleted','{n} decisions deleted')); await resetHistory();});
};
async function loadLogs() {
  clearTimeout(logTimer);logTimer=null;
  if($('#logs').hidden)return;
  const sequence=++logSequence,out=$('#logOutput'), source=logSource;
  try{
    const d=await api(`/api/logs?source=${encodeURIComponent(source)}&after=${logAfter}${logGeneration?`&generation=${encodeURIComponent(logGeneration)}`:''}`);
    if(sequence!==logSequence||source!==logSource||$('#logs').hidden)return;
    if(logGeneration&&d.generation!==logGeneration){out.textContent='';logAfter=0;}
    logGeneration=d.generation;
    $('#logSources').setAttribute('role','group');$('#logSources').setAttribute('aria-label',t('Log source'));
    $('#logSources').innerHTML=d.sources.map(x=>`<button type="button" data-logsource="${esc(x.id)}" class="${x.id===logSource?'active':''}" aria-pressed="${String(x.id===logSource)}" title="${esc(x.id)}">${esc(x.id==='basal-ui'?'basal-ui':shortName(x.id))}${x.state==='gone'?` <span class="chip">${t('gone')}</span>`:x.id.startsWith('job:')&&x.state==='running'?` <span class="chip">${t('running')}</span>`:''}</button>`).join('');
    const atBottom=out.scrollTop+out.clientHeight>=out.scrollHeight-8;
    if(d.lines.length){
      out.append(document.createTextNode(d.lines.map(x=>source==='basal-ui'?`${clock(x.ts)} ${x.text}`:x.text).join('\n')+'\n'));
      logAfter=d.lines.at(-1).seq;
      const lines=out.textContent.split('\n');
      if(lines.length>1001)out.textContent=lines.slice(-1001).join('\n');
    }
    $('#logEmpty').hidden=Boolean(out.textContent);
    if($('#logFollow').checked&&atBottom)out.scrollTop=out.scrollHeight;
  }catch(e){
    if(sequence!==logSequence||source!==logSource)return;
    if(source!=='basal-ui'){toast(e.message,'error');showView('logs/basal-ui',true);return;}
  }
  if(!$('#logs').hidden&&source===logSource&&sequence===logSequence){clearTimeout(logTimer);logTimer=setTimeout(loadLogs,2000);}
}
$('#logSources').onclick=e=>{const b=e.target.closest('[data-logsource]');if(b)showView(`logs/${encodeURIComponent(b.dataset.logsource)}`,true);};
$('#copyLogs').onclick=()=>copyText($('#logOutput').textContent,t('Log copied'));
$('#clearLogs').onclick=()=>{$('#logOutput').textContent='';$('#logEmpty').hidden=false;};
$('#downloadLogs').onclick=()=>{
  const a=document.createElement('a'), url=URL.createObjectURL(new Blob([$('#logOutput').textContent],{type:'text/plain'}));
  a.href=url; a.download=`${shortName(logSource)}-${new Date().toISOString().slice(0,10)}.log`; a.click(); URL.revokeObjectURL(url);
};
// Batch: basal-run over a JSONL file against a loaded model (basal_ui/batch.py)
function answerBest(a) {
  if(!a||typeof a!=='object')return null;
  for(const key of ['choice','action','tool','label','score'])if(a[key]!=null)return String(typeof a[key]==='number'?Number(a[key]).toFixed(2):a[key]);
  for(const key of ['selected','labels','tools'])if(Array.isArray(a[key]))return a[key].join(', ')||t('none');
  if(typeof a.noul==='number')return a.noul>=0.5?'true':'false';
  return a.type||null;
}
let batchRowsLoaded=0, batchRowsGeneration=0, batchRunning=false, batchResult=null, batchProgressMarkup=null;
let batchPresetAvailable=false;
async function loadBatchPresets() {
  const select=$('#batchPreset'), lang=$('#batchLang'), reason=$('#batchPresetReason');
  try {
    const data=await api('/api/batch/presets');
    batchPresetAvailable=data.available;
    if(data.available)select.innerHTML=`<option value="">${t('None')}</option>`+data.presets.map(name=>`<option value="${esc(name)}">${esc(name)}</option>`).join('');
    select.disabled=lang.disabled=!data.available;
    reason.hidden=data.available;
    if(!data.available)reason.textContent=t('Presets need Engine 2.5. Installed Engine: {version}',{version:data.version||t('unknown')});
  } catch(error) {
    batchPresetAvailable=false; select.disabled=lang.disabled=true; reason.hidden=false; reason.textContent=error.message;
  }
}
loadBatchPresets();
$('#batchInput').value=localStorage.getItem('basal-ui.batchInput')||'';
$('#batchInput').oninput=()=>localStorage.setItem('basal-ui.batchInput',$('#batchInput').value);
api('/api/batch/capabilities').then(c=>{const input=$('#batchStopAfter'); input.disabled=!c.stop_after; $('#batchStopHelp').textContent=c.stop_after?t('Stop after consecutive unanswered lines; 0 records per-line errors.'):t('Requires an Engine with Batch stop support');}).catch(()=>{});
$('#batchStopAfter').closest('label').after($('#batchStopHelp'));
function chooseBatch() {
  return new Promise(resolve=>{
    const dialog=$('#batchChoiceDialog');
    const finish=value=>{dialog.removeEventListener('click',clicked);dialog.removeEventListener('close',closed);if(dialog.open)dialog.close();resolve(value);};
    const clicked=e=>{if(e.target.value)finish(e.target.value);}, closed=()=>finish('cancel');
    dialog.addEventListener('click',clicked);dialog.addEventListener('close',closed);dialog.showModal();
  });
}
function renderBatchState(job, ready) {
  const select=$('#batchModel'), current=select.value, allowed=ready.filter(m=>m.kind!=='cascade'||(m.cascade_kind==='escalate'&&!m.cascade_has_fallback)), ids=allowed.map(m=>m.id);
  if(JSON.stringify([...select.options].map(o=>o.value))!==JSON.stringify(ids))select.innerHTML=allowed.map(m=>`<option value="${esc(m.id)}">${esc(m.id)}${m.kind==='cascade'?` · ${t('Cascade')}`:''}</option>`).join('')||`<option value="">${t('Load a model first')}</option>`;
  if(ids.includes(current))select.value=current; else if(ids.includes(selectedModel))select.value=selectedModel;
  const levels=modelEntry(select.value)?.early_exit||[], ee=$('#batchEarlyExit');
  if(JSON.stringify([...ee.options].map(o=>o.value))!==JSON.stringify(['',...levels]))ee.innerHTML=['',...levels].map(l=>`<option value="${esc(l)}">${l?`${t('early exit')} ${esc(l)}`:t('no early exit')}</option>`).join('');
  ee.hidden=!levels.length;
  const running=Boolean(job?.running);
  $('#runBatch').disabled=running||!ids.length; $('#cancelBatch').hidden=!running;
  const progressMarkup=!job?'':running?`<div class="progress-wrap"><div class="progress"><span style="width:${job.total?job.done/job.total*100:0}%"></span></div><small>${job.done} / ${job.total}</small></div>`:job.phase==='stopped_resumable'?`<div class="error-box">${t('Stopped, resumable.')} ${job.done} / ${job.total}<br>${esc(job.error)}${job.result?`<br><button type="button" class="btn destructive" id="restartStoppedBatch">${t('Restart Batch')}</button>`:''}</div>`:job.phase==='error'?`<div class="error-box">${esc(job.error)}</div>`:job.phase==='cancelled'?`<p class="muted">${t('Cancelled.')}</p>`:'';
  if(progressMarkup!==batchProgressMarkup){$('#batchProgress').innerHTML=progressMarkup;batchProgressMarkup=progressMarkup;}
  if(job?.phase==='stopped_resumable'&&job.result)$('#restartStoppedBatch').onclick=()=>act(async()=>{
    const body={...job.result,choice:'restart'};
    if(!await confirmDialog({title:t('Restart Batch'),description:t('Discard partial answers for {output} and restart this Batch?',{output:body.output}),confirmLabel:t('Restart Batch'),destructive:true}))return;
    await api('/api/batch',{method:'POST',body:JSON.stringify(body)});
    await batchStarted();
  });
  if(!running&&job?.phase==='done'&&(batchRunning||!batchResult))showBatchResult(job.result);
  batchRunning=running;
}
const batchAccuracy=new Map();
function showBatchResult(r) {
  batchResult=r;
  const model=(statusCache?.models||[]).find(m=>m.id===r.model), label=model?modelLabel(model):r.model, comparison=r.model.startsWith('comparison:');
  if(r.accuracy!=null)batchAccuracy.set(`${r.input}\n${r.model}`,{input:r.input,label,comparison,accuracy:r.accuracy});
  $('#batchAccuracy').innerHTML=[...batchAccuracy.values()].map(x=>`<div>${esc(x.label)} ${x.comparison?comparisonBadge():''} · ${esc(x.input)} · ${t('accuracy')} ${pct(x.accuracy)}</div>`).join('');
  $('#batchSummary').innerHTML=`<div class="chips"><span class="chip">${esc(label)}</span>${comparison?comparisonBadge():''}<span class="chip">${tp(r.items,'{n} item','{n} items')}</span><span class="chip">${tp(r.errors,'{n} error','{n} errors')}</span><span class="chip">${esc(r.seconds)} s</span><span class="chip">${esc(r.items_per_s)} ${t('items/s')}</span><span class="chip">${t('server p50')} ${esc(r.server_latency_p50_ms??'—')} ms</span>${r.accuracy!=null?`<span class="chip">${t('accuracy')} ${pct(r.accuracy)}</span>`:''}</div><p class="muted mono">${esc(r.output)}</p>`;
  $('#downloadBatch').hidden=$('#copyBatchPath').hidden=false;
  batchRowsLoaded=0; batchRowsGeneration++; $('#batchRows').innerHTML=''; loadBatchRows();
}
async function batchStarted() {
  batchRunning=true;
  batchRowsLoaded=0; batchRowsGeneration++;
  $('#batchSummary').innerHTML=''; $('#batchRows').innerHTML=''; $('#batchMore').hidden=$('#downloadBatch').hidden=$('#copyBatchPath').hidden=true;
  toast(t('Batch started')); await refreshStatus();
}
async function loadBatchRows() {
  const generation=batchRowsGeneration, offset=batchRowsLoaded;
  let d;
  try { d=await api(`/api/batch/rows?offset=${offset}&limit=100`); }
  catch(e) { if(generation!==batchRowsGeneration||offset!==batchRowsLoaded)return; toast(e.message,'error'); return; }
  if(generation!==batchRowsGeneration||offset!==batchRowsLoaded)return;
  const rows=d.rows.map(x=>`<tr><td>${esc(x.id)}</td><td>${x.option!=null?`<span class="chip">${esc(x.prediction)}: ${esc(x.option)} (${pct(x.confidence)})</span>`:Object.entries(x.answers||{}).map(([n,a])=>`<span class="chip">${esc(n)}: ${esc(answerBest(a)??'—')}${a?.confidence!=null?` (${pct(a.confidence)})`:''}</span>`).join(' ')}${x.correct===true?` <span class="badge fit-fits">${t('correct')}</span>`:x.correct===false?` <span class="badge fit-too_large">${t('wrong')}</span>`:''}</td><td>${num(x.latency_ms,1)} ms</td><td>${x.error?`<span class="reason">${esc(httpFailure(x.status,textOf(x.error)))}${x.request_id?` [${t('request')} ${esc(x.request_id)}]`:""}</span>`:''}</td></tr>`).join('');
  if(!batchRowsLoaded)$('#batchRows').innerHTML=`<table><thead><tr><th>${t('Id')}</th><th>${t('Answer')}</th><th>${t('Latency')}</th><th>${t('Error')}</th></tr></thead><tbody></tbody></table>`;
  $('#batchRows tbody').insertAdjacentHTML('beforeend',rows);
  batchRowsLoaded+=d.rows.length; $('#batchMore').hidden=batchRowsLoaded>=d.total;
}
$('#batchMore').onclick=()=>act(loadBatchRows);
$('#runBatch').onclick=()=>act(async()=>{
  const body={id:$('#batchModel').value,input:$('#batchInput').value.trim(),concurrency:Number($('#batchConcurrency').value)||16};
  if($('#batchOutput').value.trim())body.output=$('#batchOutput').value.trim();
  if(!$('#batchEarlyExit').hidden&&$('#batchEarlyExit').value)body.early_exit=$('#batchEarlyExit').value;
  body.preset=batchPresetAvailable&&$('#batchPreset').value?$('#batchPreset').value:null;
  if(body.preset)body.lang=$('#batchLang').value;
  if(!$('#batchStopAfter').disabled){if(!$('#batchStopAfter').reportValidity())return; body.stop_after=Number($('#batchStopAfter').value);}
  try { await api('/api/batch',{method:'POST',body:JSON.stringify(body)}); }
  catch(e) {
    if(e.code!=='batch_choice')throw e;
    body.choice=await chooseBatch(); if(body.choice==='cancel')return;
    await api('/api/batch',{method:'POST',body:JSON.stringify(body)});
  }
  await batchStarted();
});
$('#cancelBatch').onclick=()=>act(async()=>{await api('/api/batch',{method:'DELETE'});await refreshStatus();});
$('#downloadBatch').onclick=()=>{const a=document.createElement('a');a.href='/api/batch/download';a.click();};
$('#copyBatchPath').onclick=()=>copyText(batchResult?.output||'',t('Output path copied'));
// Inspect: basal-viz embedded at /viz/ for a downloaded bf16 model (basal_ui/inspect.py decides: inspect_reason)
const inspectableModel=m=>!m.inspect_reason;
let inspectSignature='', inspectReady=false, inspectCalibrationSequence=0;
function renderInspectModels() {
  const select=$('#inspectModel'), current=select.value||localStorage.getItem('basal-ui.inspectModel')||'', rows=modelData.filter(m=>m.downloaded);
  const signature=JSON.stringify(rows.map(m=>m.id));
  if(signature===inspectSignature)return;
  inspectSignature=signature;
  select.innerHTML=rows.map(m=>`<option value="${esc(m.id)}"${inspectableModel(m)?'':` disabled title="${esc(t(m.inspect_reason))}"`}>${esc(m.id)}${inspectableModel(m)?'':` — ${t('basal-viz cannot read this variant here')}`}</option>`).join('')||`<option value="">${t('Download a bf16 model first')}</option>`;
  const ok=rows.filter(inspectableModel).map(m=>m.id);
  select.value=ok.includes(current)?current:ok[0]||'';
  loadInspectCalibrations();
}
async function loadInspectCalibrations() {
  const id=$('#inspectModel').value, sel=$('#inspectCalibration'), sequence=++inspectCalibrationSequence;
  sel.innerHTML=`<option value="">${t('shipped calibration')}</option>`;
  sel.disabled=!id;
  if(!id)return;
  try{
    const d=await api(`/api/calibrations?id=${encodeURIComponent(id)}`);
    if(sequence!==inspectCalibrationSequence||id!==$('#inspectModel').value)return;
    sel.insertAdjacentHTML('beforeend',d.files.map(f=>{const count=f.fitted_on?.decisions;return `<option value="${esc(f.file)}"${f.file===d.selected?' selected':''}>${esc(new Date(f.when*1000).toLocaleString())} · ${count==null?'?':tp(count,'{n} decision','{n} decisions')}</option>`;}).join(''));
  }catch{}finally{
    if(sequence===inspectCalibrationSequence&&id===$('#inspectModel').value)sel.disabled=false;
  }
}
$('#inspectModel').onchange=()=>{localStorage.setItem('basal-ui.inspectModel',$('#inspectModel').value);loadInspectCalibrations();};
$('#startInspect').onclick=()=>act(async()=>{const orders=$('#inspectOrders').value;await api('/api/inspect',{method:'POST',body:JSON.stringify({id:$('#inspectModel').value,calibration:$('#inspectCalibration').value||null,orders:orders?Number(orders):null})});toast(t('Inspector loading'));await refreshStatus();});
$('#stopInspect').onclick=()=>act(async()=>{await api('/api/inspect',{method:'DELETE'});await refreshStatus();});
function renderInspectState(state, job) {
  const loading=Boolean(job?.running), ready=state?.state==='ready', frame=$('#vizFrame');
  $('#inspectState').textContent=loading?t('loading {model}…',{model:shortName(job.model)}):ready?t('{status}: {model} · {mode} on {device} · {orders}',{status:t('ready'),model:state.model,mode:state.mode,device:state.device,orders:tp(state.orders,'{n} option order','{n} option orders')}):state?.state==='error'?t('Failed: {message}',{message:state.error}):job?.phase==='error'?t('Failed: {message}',{message:job.error}):t('idle');
  $('#stopInspect').hidden=!(ready||loading); $('#startInspect').disabled=loading||!$('#inspectModel').value;
  if(ready&&!inspectReady){frame.dataset.loaded='';frame.onload=()=>{frame.dataset.loaded='1';};frame.src='/viz/';}
  if(!ready&&inspectReady){frame.src='about:blank';$('#inspectNotice').hidden=true;}
  frame.hidden=!ready; inspectReady=ready;
}
// What the inspector would explain of a Playground decision: the request it can explain and how that differs from
// the served one, or why it cannot (another model, media, nothing but task questions).
function inspectHandoff(request) {
  const reason=inspectBlockedReason(request.model);if(reason)return {blocked:reason};
  const st=statusCache?.inspect||{}, served=(statusCache?.models||[]).find(m=>m.id===request.model);
  const variant=id=>modelData.find(m=>m.id===id), sv=variant(request.model), iv=variant(st.model);
  if(request.media)return {blocked:t('basal-viz reads text only; remove the media to inspect this request')};
  if(st.model!==request.model&&!(sv&&iv&&sv.family===iv.family&&sv.tier===iv.tier))
    return {blocked:t('the inspector runs {inspector}, this decision came from {model}: start the inspector with the bf16 weights of {weights}',{inspector:st.model,model:request.model,weights:sv?`${sv.family} ${sv.tier}`:request.model})};
  const body=window.BasalUI.stripMcpMetadata(request), notes=[];
  for(const key of ['model','think','think_text','early_exit','source_url'])delete body[key];
  const tasks=Object.entries(body.questions||{}).filter(([,q])=>TASK_TYPES.includes(q?.type)).map(([n])=>n);
  tasks.forEach(n=>delete body.questions[n]);
  if(!Object.keys(body.questions||{}).length)return {blocked:t('basal-viz explains decision questions; this request has only task questions')};
  if(tasks.length)notes.push(t('{questions}: task questions are left out (basal-viz explains the decision questions)',{questions:tasks.join(', ')}));
  if(st.model!==request.model)notes.push(t('weights: served {label} ({model}), explained {explained} ({inspector})',{label:sv.label,model:request.model,explained:iv?.label||'bf16',inspector:st.model}));
  if(served?.mode&&served.mode!==st.mode)notes.push(t('engine: served {mode}, explained {inspector} on {device}',{mode:served.mode,inspector:st.mode,device:st.device}));
  const orders=served?.entry?.orders;
  if(orders!=null&&String(orders)!==String(st.orders))notes.push(t('option orders: served {orders}, explained {inspector}{match}',{orders,inspector:st.orders,match:['1','2'].includes(String(orders))?` (${t('start the inspector with {n} option {order} to match',{n:orders,order:String(orders)==='1'?t('order'):t('orders')})})`:''}));
  if(served?.entry&&JSON.stringify(served.entry.temperature_per_prim||{})!==JSON.stringify(st.temperatures||{}))
    notes.push(t('calibration: the served temperatures differ from the inspector’s (choose the calibration the model is served with)'));
  if(served?.options?.think&&request.think!=='off')notes.push(t('thinking: explained without the reasoning (the first readout)'));
  if(request.early_exit&&request.early_exit!=='off')notes.push(t('early exit {policy}: explained at the final layer',{policy:request.early_exit}));
  return {body,notes};
}
function inspectDecision(request) {
  const reason=inspectBlockedReason(request.model);if(reason){toast(reason,'error');return;}
  if(statusCache?.inspect?.state!=='ready'){toast(t('Start the inspector for {model} first',{model:request.model||t('a model')}),'error');showView('inspect',true);return;}
  const handoff=inspectHandoff(request), notice=$('#inspectNotice');
  if(handoff.blocked){toast(handoff.blocked,'error');return;}
  notice.className=handoff.notes.length?'inspect-notice differs':'inspect-notice same';
  notice.innerHTML=handoff.notes.length?`<strong>${t('This explanation differs from the served decision of {model}:',{model:esc(request.model)})}</strong><ul>${handoff.notes.map(n=>`<li>${esc(n)}</li>`).join('')}</ul>`:t('Same model, engine, option orders and calibration as the served decision of {model}.',{model:esc(request.model)});
  notice.hidden=false;
  showView('inspect',true);
  const frame=$('#vizFrame'), send=()=>frame.contentWindow.postMessage({request:handoff.body},location.origin);
  if(frame.dataset.loaded==='1')send(); else frame.addEventListener('load',send,{once:true});
}
const PAGES={dashboard:['01 / DASHBOARD','Dashboard','Live activity, model status, and recent traffic.'],models:['02 / MODELS','Models','Browse suggested and all basal variants.'],playground:['03 / PLAYGROUND','Playground','Ask typed questions of a loaded model.'],history:['04 / HISTORY','History','Every decision this app answered: playground, API and MCP.'],manager:['05 / MODEL MANAGER','Model manager','Load and organize models. Usage and tuning stay out of the way.'],overview:['06 / HARDWARE','Hardware','Hardware, host limits, and updates.'],batch:['07 / BATCH','Batch','Run a JSONL file of requests through a loaded model and export the answers.'],inspect:['08 / INSPECT','Inspect','basal-viz: the prompt, the tokens, every layer and the calibrated decision.'],backends:['09 / BACKENDS','Backends','Local inference engines, compatibility, setup and explicit verification.'],api:['10 / API SERVER','API server','One port for every loaded model, keys, and MCP.'],logs:['11 / LOGS','Logs','Output of each basal-serve and basal-ui’s own events.'],settings:['12 / SETTINGS','Settings','Manage memory, storage, defaults, and appearance.']};
let currentView=null;
$('.skip-link').onclick=event=>{event.preventDefault();$('#main-content').focus();};
function showView(hash, updateHash=false) {
  replayIntent++;
  const raw=String(hash||'').replace(/^#/,''), slash=raw.indexOf('/');
  const view=slash<0?raw:raw.slice(0,slash), arg=slash<0?'':raw.slice(slash+1), name=PAGES[view]?view:'dashboard';
  if(name!=='playground'){if($('#fetchDialog').open)closeFetch();else cancelFetch();}
  const wasDashboard=!$('#dashboard').hidden;
  if(name!=='playground' && !$('#playground').hidden)cancelRecording();
  const [eyebrow,title,description]=PAGES[name], number=eyebrow.split(' / ')[0];
  const changed=currentView!==null&&currentView!==name; currentView=name;
  document.title=`${t(title)} | basal`;
  $('#pageEyebrow').textContent=LANG==='en'?eyebrow:`${number} / ${t(title).toLocaleUpperCase(LANG)}`; $('#pageTitle').textContent=t(title); $('#pageDescription').textContent=t(description);
  document.querySelectorAll('.view').forEach(v=>v.hidden=v.dataset.page!==name);
  if(changed)$('#pageTitle').focus();
  document.querySelectorAll('.side-nav [data-view]').forEach(b=>{const active=b.dataset.view===name;b.classList.toggle('active',active);if(active)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});
  const secondary=Boolean(document.querySelector(`.nav-tools [data-view="${name}"]`));
  $('.nav-tools').classList.toggle('active',secondary);
  $('.nav-tools').open=false;
  $('.appearance-controls details').open=false;
  StudioShell.onView(name,arg);
  if(name==='manager'&&arg)selectManagerTab(arg);
  if(name==='batch')document.dispatchEvent(new Event('batch:view'));
  if(name!=='dashboard'){trafficGeneration++;trafficPending=false;if(changed)scheduleStatusPoll();}
  else if(!wasDashboard)refreshStatus();
  const target=`#${name}${arg?`/${arg}`:''}`;
  if(updateHash&&location.hash!==target)history.pushState(null,'',target);
  else if(!raw&&!location.hash)history.replaceState(null,'',target);
  shownHash=location.hash;
  clearTimeout(historyTimer); clearTimeout(logTimer);logTimer=null;logSequence++;
  if(name==='backends')window.dispatchEvent(new Event('backends:view'));
  if(name==='history')loadHistory('reset');
  if(name==='logs'){
    let source=logSource; try{if(arg)source=decodeURIComponent(arg);}catch{}
    if(source!==logSource){logSource=source;logAfter=0;logGeneration=null;$('#logOutput').textContent='';}
    loadLogs();
  }
}
const route=()=>{if(location.hash!==shownHash){const previous=currentView;showView(location.hash);if(previous!==currentView){const target=currentView;setTimeout(()=>{if(currentView===target)$('#pageTitle').focus();},0);}}};
document.querySelectorAll('.side-nav [data-view]').forEach(b=>b.onclick=()=>showView(b.dataset.view,true));
window.addEventListener('hashchange',route); window.addEventListener('popstate',route);
function selectManagerTab(tab) {
  const valid=['library','usage','benchmarks','calibration'], selected=valid.includes(tab)?tab:'library';
  for(const key of valid){
    const active=key===selected, button=$(`#manager-tab-${key}`), panel=$(`#manager-${key}`);
    button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;panel.hidden=!active;
  }
  localStorage.setItem('basal-ui.managerTab',selected);
}
const managerTabs=[...document.querySelectorAll('.manager-tabs [data-manager-tab]')];
managerTabs.forEach((button,index)=>{
  button.onclick=()=>showView(`manager/${button.dataset.managerTab}`,true);
  button.onkeydown=event=>{
    if(event.altKey||event.ctrlKey||event.metaKey)return;
    const keys=['ArrowRight','ArrowDown','ArrowLeft','ArrowUp','Home','End'];
    if(!keys.includes(event.key))return;
    event.preventDefault();
    const target=event.key==='Home'?0:event.key==='End'?managerTabs.length-1:(index+(event.key==='ArrowRight'||event.key==='ArrowDown'?1:-1)+managerTabs.length)%managerTabs.length;
    managerTabs[target].focus();showView(`manager/${managerTabs[target].dataset.managerTab}`,true);
  };
});
selectManagerTab(new URLSearchParams(location.search).get('managerTab')||localStorage.getItem('basal-ui.managerTab')||'library');
function selectModelsTab(tab){for(const x of ['suggested','all']){$(`#${x==='all'?'allModels':x}`).hidden=x!==tab;const b=$(`#${x==='all'?'allModelsTab':'suggestedTab'}`);b.classList.toggle('active',x===tab);b.setAttribute('aria-selected',String(x===tab));b.tabIndex=x===tab?0:-1;}localStorage.setItem('basal-ui.tab',tab);}
const modelTabs=[$('#suggestedTab'),$('#allModelsTab')];
modelTabs.forEach((button,index)=>{
  button.onclick=()=>selectModelsTab(index?'all':'suggested');
  button.onkeydown=event=>{
    if(event.altKey||event.ctrlKey||event.metaKey||!['ArrowRight','ArrowDown','ArrowLeft','ArrowUp','Home','End'].includes(event.key))return;
    event.preventDefault();
    const target=event.key==='Home'?0:event.key==='End'?1:(index+1)%modelTabs.length;
    selectModelsTab(target?'all':'suggested');modelTabs[target].focus();
  };
});
selectModelsTab(localStorage.getItem('basal-ui.tab')==='all'?'all':'suggested');
async function loadMemorySettings(){
  try{
    const d=await api('/api/memory'), budget=$('input#memoryBudget');
    $('#idleUnload').value=d.settings.idle_unload_minutes??'';
    budget.placeholder=t('Hardware budget: {size} GiB',{size:(d.hardware_budget_bytes/2**30).toFixed(1)});
    for(const [input,bytes] of [[budget,d.settings.budget_bytes],[$('#memoryReserve'),d.settings.reserve_bytes]]){
      input.value=bytes==null?'':String(Number((bytes/2**30).toFixed(3)));
      input.dataset.bytes=bytes==null?'':String(bytes); input.dataset.shown=input.value;  // an unedited field saves its exact bytes
    }
  }catch(e){$('#memoryError').textContent=e.message;$('#memoryError').hidden=false;}
}
$('#saveMemory').onclick=async()=>{
  const bytesOf=input=>{const value=input.value.trim();if(value===input.dataset.shown&&input.dataset.bytes!==undefined)return input.dataset.bytes===''?null:Number(input.dataset.bytes);return value===''?null:Math.round(Number(value)*2**30);};
  try{
    const input=$('#idleUnload'), value=input.value.trim(), number=Number(value);
    if(!input.validity.valid || (value && (!/^\d+$/.test(value) || !Number.isSafeInteger(number) || number<1))) throw new Error(t('Enter whole minutes from 1 to 9,007,199,254,740,991, or leave empty to turn off.'));
    await api('/api/memory',{method:'PUT',body:JSON.stringify({budget_bytes:bytesOf($('input#memoryBudget')),reserve_bytes:bytesOf($('#memoryReserve'))??0,idle_unload_minutes:value?number:null})});
    $('#memoryError').hidden=true; toast(t('Memory settings saved')); await Promise.all([loadMemorySettings(),refreshStatus()]);
  }catch(e){$('#memoryError').textContent=e.message;$('#memoryError').hidden=false;toast(e.message,'error');}
};
showView(location.hash);
loadMemorySettings();
loadPresets();refreshUpdates();
initialLoading=true;updatePendingStatus();
 (async()=>{try{renderHardware(await api('/api/hardware'));}catch(e){$('#deviceName').textContent=t('Hardware unavailable: {message}',{message:e.message});}try{await Promise.all([loadSettings(),loadModels(),loadExamples(),refreshStatus(),loadServe()]);restorePlaygroundLanguageDraft();}finally{initialLoading=false;updatePendingStatus();}})();
Object.assign(window.BasalUI, {api: (...args) => window.api(...args), esc, setChecked, confirmDialog, toast, $, gb, pct, num, shortName, modelEntry, modelLabel, t, ts, tp, act, copyText, refreshStatus, rerenderFilters, selectModelsTab, showView, buildRequest, connectionEndpoint, syncRequest, parseQuestionCard, updateGateReferences, refreshOpenGates, renderSelectedMedia, showMediaError, decisionBase, certificateGap, decisionView, RESULT_VIEWS, modelEvidenceStamp, invalidateModelEvidence, readyModels, mediaTitle, comparisonBadge, readCostRows, renderCostMatrix, addQuestion, setSelectedMedia});
// State accessors are published at the top of this file: scripts loaded earlier read them during this file's own
// top-level rendering (addQuestion → updateMediaEvidence reads BasalUI.selectedMedia).
