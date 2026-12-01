(() => {
  'use strict';
  const {api, esc, t, ts, tp, $, gb, setChecked, copyText, act, confirmDialog, refreshStatus, rerenderFilters, selectModelsTab, showView} = window.BasalUI;
let backendInventory=null, testingBackend=null;
let addonInventory=null, addonLogGeneration=null, addonLogAfter=0, addonLogLines=[];
let addonInventoryMarkup=null, addonLogRequest=null, addonLogTerminalIdentity=null, addonLogTerminalPending=null;
const disclosureKey=details=>details.getAttribute('data-backend-id')??details.getAttribute('data-addon-id');
function sameBackendShape(current, next){
  if(current.nodeType!==next.nodeType)return false;
  if(current.nodeType===Node.ELEMENT_NODE){
    if(current.tagName!==next.tagName)return false;
    if(current.tagName==='DETAILS'&&disclosureKey(current)!==disclosureKey(next))return false;
  }
  const left=current.childNodes,right=next.childNodes;
  return left.length===right.length&&[...left].every((node,index)=>sameBackendShape(node,right[index]));
}
function patchBackendNode(current, next){
  if(current.nodeType===Node.TEXT_NODE){if(current.nodeValue!==next.nodeValue)current.nodeValue=next.nodeValue;return;}
  for(const attr of [...current.attributes]){
    if(current.tagName==='DETAILS'&&attr.name==='open')continue;
    if(!next.hasAttribute(attr.name))current.removeAttribute(attr.name);
  }
  for(const attr of [...next.attributes]){
    if(current.tagName==='DETAILS'&&attr.name==='open')continue;
    if(current.getAttribute(attr.name)!==attr.value)current.setAttribute(attr.name,attr.value);
  }
  [...current.childNodes].forEach((node,index)=>patchBackendNode(node,next.childNodes[index]));
}
function replaceBackendMarkup(container, html){
  if(container.innerHTML===html)return;
  const template=document.createElement('template');template.innerHTML=html;
  const next=document.createElement('div');next.append(template.content);
  if(sameBackendShape(container,next)){[...container.childNodes].forEach((node,index)=>patchBackendNode(node,next.childNodes[index]));return;}
  const active=container.contains(document.activeElement)?document.activeElement:null;
  const action=['data-addon-cancel','data-addon-install','data-backend-cancel','data-backend-restore'].find(name=>active?.hasAttribute(name));
  const value=action?active.getAttribute(action):null;
  const openDetails=new Set([...container.querySelectorAll('details')].filter(details=>details.open).map(disclosureKey).filter(Boolean));
  container.innerHTML=html;
  [...container.querySelectorAll('details')].forEach(details=>{const key=disclosureKey(details);if(key)details.open=openDetails.has(key);});
  if(active){
    const target=action&&value!==null?container.querySelector(`[${action}="${CSS.escape(value)}"]`):null;
    if(target)target.focus();
    else if(!container.querySelector('button:not(:disabled),a,summary')){container.tabIndex=-1;container.focus();}
    else container.querySelector('button:not(:disabled),a,summary').focus();
  }
}
function ensureAddonSection(){
  if($('#engineAddons'))return;
  $('#backendInventory').insertAdjacentHTML('beforebegin',`<section class="card" id="engineAddons"><div class="section-head"><h3>${t('Engine add-ons')}</h3><button type="button" id="refreshAddons" data-variant="outline">${t('Refresh add-ons')}</button></div><p class="muted">${t('Install supported extras into this app’s current Engine environment. All models and jobs must be stopped; restart basal-ui after installation.')}</p><div id="addonEnvironment" class="muted"></div><div id="addonInventory" aria-live="polite"></div><div id="addonJob" aria-live="polite"></div></section>`);
  $('#refreshAddons').onclick=()=>loadAddons();
  $('#addonInventory').onclick=e=>act(()=>addonAction(e));
  $('#addonJob').onclick=e=>act(()=>addonAction(e));
}
async function loadAddons(){
  ensureAddonSection();
  try{
    addonInventory=await api('/api/addons');
    renderAddons();
    await renderAddonJob(window.BasalUI.statusCache);
  }catch(e){addonInventoryMarkup=null;$('#addonInventory').innerHTML=`<p class="error-box">${esc(e.message)}</p>`;}
}
function renderAddons(){
  if(!addonInventory)return;
  const env=addonInventory.environment||{}, job=window.BasalUI.statusCache?.jobs?.['engine-addon'];
  $('#addonEnvironment').textContent=`Python ${env.version||''}${env.python?` · ${env.python}`:''}`;
  const html=addonInventory.error?`<p class="error-box">${esc(ts(addonInventory.error,addonInventory.error_code,addonInventory.error_params))}</p>`:(addonInventory.extras||[]).map(x=>{
    const restartRequired=Boolean(x.installed&&!job?.running&&job?.result?.restart_required&&job.result.extra===x.id);
    const name=t(x.name),status=x.installed?(restartRequired?t('Installed; restart to use'):t('Installed')):x.compatible?t('Available to install'):t('Unavailable');
    return `<article class="backend-card"><div class="section-head"><h4>${esc(name)}</h4><span class="badge ${x.installed?'fit-fits':x.compatible?'fit-tight':'fit-unknown'}">${esc(status)}</span></div><p>${esc(ts(x.reason,x.reason_code,x.reason_params)||'')}</p><p class="muted">${t('Engine {version} · source {source}',{version:esc(x.version),source:esc(x.source)})}</p>${x.command?`<details data-addon-id="${esc(x.id)}"><summary>${t('Install command')}</summary><pre>${esc(x.command)}</pre></details>`:''}${x.compatible&&!x.installed?`<button type="button" data-addon-install="${esc(x.id)}" ${job?.running?'disabled':''}>${t('Install {name}',{name:esc(name)})}</button>`:''}</article>`;
  }).join('');
  if(addonInventoryMarkup!==html){addonInventoryMarkup=html;replaceBackendMarkup($('#addonInventory'),html);}
}
async function addonAction(e){
  const install=e.target.closest('[data-addon-install]');
  if(install){
    const extra=install.dataset.addonInstall;
    const item=addonInventory.extras.find(x=>x.id===extra), name=t(item.name);
    if(!await confirmDialog({title:t('Install {name}?',{name}),description:t('This changes packages in the current Engine environment. Stop all models and jobs first. Basal-ui will not restart automatically; restart it after installation.'),confirmLabel:t('Install and restart later')}))return;
    try{
      await api('/api/addons',{method:'POST',body:JSON.stringify({extra,confirmed:true})});
      addonLogGeneration=null;addonLogAfter=0;addonLogLines=[];addonLogTerminalIdentity=null;addonLogTerminalPending=null;
      await refreshStatus();await renderAddonJob(window.BasalUI.statusCache);
    }catch(error){$('#addonJob').innerHTML=`<p class="error-box">${esc(error.message)}</p>`;}
    return;
  }
  if(e.target.closest('[data-addon-cancel]')){
    try{await api('/api/addons',{method:'DELETE'});await refreshStatus();await renderAddonJob(window.BasalUI.statusCache);}
    catch(error){$('#addonJob').innerHTML=`<p class="error-box">${esc(error.message)}</p>`;}
  }
}
let addonInventoryCheckedSignature=null;
function fetchAddonLogs(){
  if(addonLogRequest)return addonLogRequest;
  const request=(async()=>{
    try{
      const logs=await api(`/api/logs?source=${encodeURIComponent('job:engine-addon')}&after=${addonLogAfter}${addonLogGeneration?`&generation=${encodeURIComponent(addonLogGeneration)}`:''}`);
      if(addonLogGeneration!==logs.generation){addonLogGeneration=logs.generation;addonLogAfter=0;addonLogLines=[];}
      const lines=logs.lines||[];
      addonLogLines.push(...lines);
      if(lines.length)addonLogAfter=lines[lines.length-1].seq;
      if(addonLogLines.length>1000)addonLogLines=addonLogLines.slice(-1000);
      return true;
    }catch{return false;}
    finally{if(addonLogRequest===request)addonLogRequest=null;}
  })();
  addonLogRequest=request;
  return request;
}
async function renderAddonJob(state=window.BasalUI.statusCache){
  if($('#backends').hidden)return;
  ensureAddonSection();
  const job=state?.jobs?.['engine-addon'];
  if(!job){$('#addonJob').innerHTML='';return;}
  const signature=`${job.started}:${job.result?.extra||''}:${job.phase}`;
  if(!job.running&&job.result?.restart_required&&addonInventoryCheckedSignature!==signature){
    addonInventoryCheckedSignature=signature;
    try{addonInventory=await api('/api/addons');}catch{}
  }
  if(job.running)await fetchAddonLogs();
  else{
    const identity=String(job.started??`${job.phase}:${job.result?.extra||''}`);
    if(addonLogTerminalIdentity!==identity&&addonLogTerminalPending!==identity){
      addonLogTerminalPending=identity;
      try{
        if(addonLogRequest)await addonLogRequest;
        if(await fetchAddonLogs())addonLogTerminalIdentity=identity;
      }finally{if(addonLogTerminalPending===identity)addonLogTerminalPending=null;}
    }
  }
  renderAddons();
  const result=job.result?.restart_required?`<p class="fit-fits">${t('Installation complete. Restart basal-ui before using this add-on.')}</p>`:'';
  replaceBackendMarkup($('#addonJob'),`<article class="backend-card"><div class="section-head"><strong>${esc(t('Engine add-on installation'))} · ${esc(ts(job.phase,job.phase_code,job.phase_params))}</strong>${job.running?`<button type="button" data-addon-cancel>${t('Cancel installation')}</button>`:''}</div>${job.error?`<p class="error-box">${esc(job.error)}</p>`:''}${result}<pre class="log-output">${esc(addonLogLines.map(x=>x.text).join('\n'))}</pre></article>`);
}
document.addEventListener('app:status',e=>renderAddonJob(e.detail));
const backendStatus={installed:t('Installed'),not_installed:t('Not installed'),needs_attention:t('Needs attention'),unavailable:t('Unavailable on this machine')};
async function loadBackends(refresh=false){
  $('#refreshBackends').disabled=true;$('#backendError').hidden=true;
  if(!backendInventory)$('#backendInventory').textContent=t('Checking backend dependencies and devices…');
  try{
    backendInventory=await api(`/api/backends${refresh?'?refresh=true':''}`);
    const env=backendInventory.environment;
    $('#backendEnvironment').textContent=`${backendInventory.hardware.device_name} · Python ${env.version} · ${env.python}`;
    renderBackends();renderBackendTests(backendInventory.tests);
    await loadAddons();
  }catch(e){$('#backendError').textContent=e.message;$('#backendError').hidden=false;}
  finally{$('#refreshBackends').disabled=false;}
}
function renderBackends(){
  if(!backendInventory)return;
  const entries=backendInventory.backends.filter(b=>b.compatible||$('#showUnavailableBackends').checked);
  replaceBackendMarkup($('#backendInventory'),entries.map(b=>{const reason=ts(b.reason,b.reason_code,b.reason_params),note=ts(b.setup.note,b.setup.note_code,b.setup.note_params),status=ts(backendStatus[b.status],b.status_code,b.status_params);return `<article class="backend-card"><div class="section-head"><h3>${esc(b.name)}</h3><span class="badge ${b.status==='installed'?'fit-fits':b.status==='needs_attention'?'fit-tight':'fit-unknown'}">${esc(status)}</span></div><p>${esc(reason)}</p><p class="muted">${Object.entries(b.versions).map(([p,v])=>`${esc(p)}: ${esc(v||t('not installed'))}`).join(' · ')}</p><div class="muted">${t('Engine modes (availability depends on model and machine)')}</div><div class="chips">${b.modes.map(m=>`<span class="chip">${esc(m)}</span>`).join('')}</div><details data-backend-id="${esc(b.id)}"><summary>${t('Setup guidance')}</summary><p>${esc(note)}</p>${b.setup.command?`<pre>${esc(b.setup.command)}</pre><button type="button" data-backend-copy="${esc(b.id)}">${t('Copy setup command')}</button>`:''}<p><a href="${esc(b.documentation)}" target="_blank" rel="noopener">${t('Backend documentation')}</a></p></details><div class="controls"><button type="button" data-backend-models="${esc(b.id)}" ${b.models.length?'':'disabled'}>${tp(b.models.length,'View matching model ({n})','View matching models ({n})')}</button><button type="button" data-backend-test="${esc(b.id)}" ${b.status==='installed'&&b.models.some(m=>m.downloaded)?'':'disabled'}>${t('Test inference…')}</button></div>${b.compatible&&!b.models.some(m=>m.downloaded)?`<p class="muted">${t('Download a compatible model from Models before testing.')}</p>`:''}</article>`}).join(''));
}
$('#refreshBackends').onclick=()=>loadBackends(true);
$('#showUnavailableBackends').onchange=renderBackends;
$('#backendInventory').onclick=e=>{
  const copy=e.target.closest('[data-backend-copy]'),models=e.target.closest('[data-backend-models]'),test=e.target.closest('[data-backend-test]');
  if(copy){const b=backendInventory.backends.find(x=>x.id===copy.dataset.backendCopy);copyText(b.setup.command,t('Setup command copied'));}
  if(models){
    const b=backendInventory.backends.find(x=>x.id===models.dataset.backendModels);
    backendModelFilter={name:b.name,ids:new Set(b.models.map(m=>m.id))};
    $('#backendModelFilterNotice').hidden=false;$('#backendModelFilterNotice span').textContent=t('Models compatible with {name} after its dependencies are installed.',{name:b.name});
    setChecked($('#olderToggle'),true);$('#modelSearch').value='';$('#modelDownloadFilter').value='';$('#modelLoadFilter').value='';$('#modelCompatibilityFilter').value='';$('#modelFitFilter').value='';$('#modelRunAvailabilityFilter').value='any';
    rerenderFilters();showView('models',true);selectModelsTab('all');
  }
  if(test)act(()=>openBackendTest(test.dataset.backendTest));
};
$('#clearBackendModelFilter').onclick=()=>{backendModelFilter=null;$('#backendModelFilterNotice').hidden=true;rerenderFilters();};
async function openBackendTest(id){
  testingBackend=backendInventory.backends.find(b=>b.id===id);
  const models=testingBackend.models.filter(m=>m.downloaded);
  $('#backendTestTitle').textContent=t('Test {name}',{name:testingBackend.name});
  $('#backendTestModel').innerHTML=models.map(m=>`<option value="${esc(m.id)}">${esc(m.id)}</option>`).join('');
  $('#backendTestError').hidden=true;$('#startBackendTest').disabled=!models.length;
  updateBackendTestModes();
  const state=await api('/api/status');
  const owned=state.models.filter(m=>m.kind!=='comparison');
  $('#backendUnloadChoices').innerHTML=owned.length?owned.map(m=>{
    const idle=m.state==='ready'&&m.health?.reachable===true&&m.health.running===0&&m.health.queued===0;
    return `<label class="backend-unload"><input type="checkbox" value="${esc(m.id)}" data-generation="${esc(m.generation||'')}" ${idle?'':'disabled'}><span>${esc(m.id)} <small class="muted">${idle?t('idle; rechecked before unloading'):t('busy or activity unknown')}</small></span></label>`;
  }).join(''):`<p class="muted">${t('No running models.')}</p>`;
  $('#backendTestDialog').showModal();
}
function updateBackendTestModes(){
  const model=testingBackend.models.find(m=>m.id===$('#backendTestModel').value);
  $('#backendTestMode').innerHTML=(model?.modes||[]).map(m=>`<option>${esc(m)}</option>`).join('');
  updateBackendEstimate();
}
function updateBackendEstimate(){
  const model=testingBackend.models.find(m=>m.id===$('#backendTestModel').value),needed=model?.mode_estimates?.[$('#backendTestMode').value];
  $('#backendTestEstimate').textContent=t('Revision: {revision} · Estimated memory: {memory}. Startup may take up to 30 minutes for compilation; inference has a 2-minute deadline.',{revision:model?.revision||t('current downloaded snapshot (pinned at start)'),memory:needed?gb(needed):t('unknown — test unavailable')});
  $('#startBackendTest').disabled=!needed;
}
$('#backendTestModel').onchange=updateBackendTestModes;$('#backendTestMode').onchange=updateBackendEstimate;
$('#startBackendTest').onclick=async()=>{
  const unload=[...$('#backendUnloadChoices input:checked')].map(e=>({id:e.value,generation:e.dataset.generation}));
  if(unload.length&&!await confirmDialog({title:t('Unload selected models for this test?'),description:t('{models} will remain stopped after the test. Use Restore to reload their previous configuration. Busy models will be refused.',{models:unload.map(m=>m.id).join(', ')}),confirmLabel:t('Unload and test')}))return;
  $('#startBackendTest').disabled=true;
  try{
    await api('/api/backends/tests',{method:'POST',body:JSON.stringify({backend:testingBackend.id,model:$('#backendTestModel').value,mode:$('#backendTestMode').value,unload})});
    $('#backendTestDialog').close();await pollBackendTests();
  }catch(e){$('#backendTestError').textContent=e.message;$('#backendTestError').hidden=false;}
  finally{$('#startBackendTest').disabled=false;}
};
function renderBackendTests(tests){
  const html=tests.length?[...tests].reverse().map(test=>{
    const job=window.BasalUI.statusCache?.jobs?.[test.restoring?'backend-restore':'backend-test'];
    return `<article class="backend-card"><h4>${esc(test.backend)} · ${esc(test.mode)} · ${esc(test.model)}</h4><p>${test.status==='passed'?t('Inference test passed'):esc(ts(test.status,test.status_code,test.status_params))}${test.status==='starting'&&job?.running?` · ${esc(ts(job.phase,job.phase_code,job.phase_params))}`:''}${test.restoring?` · ${t('restoring models')}`:''}</p>${test.result?`<p class="muted">${esc(test.result.elapsed_seconds)} ${t('seconds')} · ${t('revision')} ${esc(test.revision||t('local snapshot'))} · ${t('valid response; not an accuracy or performance certification')}</p>`:''}${test.error?`<p class="error-box">${esc(test.error)}</p>`:''}${test.stopped_models.length?`<p>${t('Stopped models:')}</p><ul>${test.stopped_models.map(m=>`<li>${esc(m.id)} · ${esc(m.mode)}${m.error?` — ${esc(m.error)}`:''}</li>`).join('')}</ul>`:''}<div class="controls"><a href="#logs/job%3A${test.restoring?'backend-restore':'backend-test'}">${t('Latest job logs')}</a>${test.status==='starting'||test.restoring?`<button type="button" data-backend-cancel="${esc(test.id)}">${t('Cancel')}</button>`:''}${test.stopped_models.length&&test.status!=='starting'?`<button type="button" data-backend-restore="${esc(test.id)}" ${test.restoring?'disabled':''}>${t('Restore stopped models')}</button>`:''}</div></article>`;
  }).join(''):`<p class="muted">${t('No tests in this app session. Dependency checks do not verify inference.')}</p>`;
  replaceBackendMarkup($('#backendTests'),html);
}
$('#backendTests').onclick=e=>{
  const cancel=e.target.closest('[data-backend-cancel]'),restore=e.target.closest('[data-backend-restore]');
  if(cancel)act(async()=>{await api(`/api/backends/tests/${encodeURIComponent(cancel.dataset.backendCancel)}`,{method:'DELETE'});await pollBackendTests();});
  if(restore)act(async()=>{await api(`/api/backends/tests/${encodeURIComponent(restore.dataset.backendRestore)}/restore`,{method:'POST'});await pollBackendTests();});
};
let backendTestRequest=null, backendTestPending=false;
async function pollBackendTests(){
  if(backendTestRequest){backendTestPending=true;await backendTestRequest;return;}
  backendTestRequest=(async()=>{
    do{
      backendTestPending=false;
      try{const data=await api('/api/backends/tests');renderBackendTests(data.tests);if(backendInventory)backendInventory.tests=data.tests;}catch(e){$('#backendError').textContent=e.message;$('#backendError').hidden=false;}
    }while(backendTestPending);
  })();
  try{await backendTestRequest;}finally{backendTestRequest=null;}
}
const backendTerminalIdentity={'backend-test':null,'backend-restore':null};
document.addEventListener('app:status',event=>{
  const jobs=event.detail?.jobs||{};
  let refresh=false;
  for(const name of Object.keys(backendTerminalIdentity)){
    const job=jobs[name];
    if(job?.running){refresh=true;continue;}
    if(job){
      const identity=String(job.started??`${job.phase}:${job.result?.id??''}`);
      if(backendTerminalIdentity[name]!==identity){backendTerminalIdentity[name]=identity;refresh=true;}
    }
  }
  if(!$('#backends').hidden&&refresh)pollBackendTests();
});
window.addEventListener('backends:view',()=>backendInventory?Promise.all([pollBackendTests(),loadAddons()]):loadBackends());
if(!$('#backends').hidden)loadBackends();
  Object.assign(window, {
    sameBackendShape, patchBackendNode, replaceBackendMarkup, ensureAddonSection, loadAddons,
    renderAddons, addonAction, fetchAddonLogs, renderAddonJob, loadBackends, renderBackends,
    openBackendTest, updateBackendTestModes, updateBackendEstimate, renderBackendTests, pollBackendTests,
  });
  Object.defineProperties(window, {
    backendInventory: {configurable: true, get: () => backendInventory, set: value => { backendInventory = value; }},
    addonInventory: {configurable: true, get: () => addonInventory, set: value => { addonInventory = value; }},
    addonInventoryMarkup: {configurable: true, get: () => addonInventoryMarkup, set: value => { addonInventoryMarkup = value; }},
  });
})();
