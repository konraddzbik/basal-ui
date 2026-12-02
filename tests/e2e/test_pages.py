"""The pages of basal-ui in Chromium (Playwright, basal[e2e]): every view renders without a script error, the
Playground builds, sends and renders every question type, the load options dialog, Batch, History, Logs and Inspect."""

import base64
import json
import os
import re
from pathlib import Path

import pytest

from basal_ui.engine import feature
from basal_ui.options import MODE_ORDER
from tests.e2e.support import CHOICE, EXAMPLES, LOAD_TIMEOUT, UI, advanced_requests, free_port

sync_api = pytest.importorskip("playwright.sync_api", reason="install basal[e2e] and run: playwright install chromium")

VIEWS = {
    "dashboard": "Dashboard",
    "overview": "Hardware",
    "models": "Models",
    "manager": "Model manager",
    "playground": "Playground",
    "history": "History",
    "backends": "Backends",
    "batch": "Batch",
    "inspect": "Inspect",
    "api": "API server",
    "logs": "Logs",
    "settings": "Settings",
}
MANAGER_TABS = ("library", "usage", "benchmarks", "calibration")
WAIT = 120_000  # ms: a decision of a large model
LOAD_WAIT = LOAD_TIMEOUT * 1000  # ms: a model start (BASAL_E2E_LOAD_TIMEOUT; --mode fast compiles for minutes)


def test_stalled_lanes_and_overload_explanation(page, text_model):
    # The dashboard takes its status from statusCache on every traffic refresh, so the synthetic status goes through
    # the real render path; polls in flight are discarded (statusSequence) and the poll is paused while it is checked.
    page.evaluate(
        """id => {
          statusSequence++; window.__stalledRefresh = refreshStatus; refreshStatus = async () => {}; clearTimeout(pollTimer);
          const s = structuredClone(statusCache);
          s.models = [{id, state:'ready', health:{reachable:true, status:'stalled', engine_call_s:42, running:3, queued:2, long:{running:1, queued:1}}}];
          statusCache = s; renderStatus(s);
        }""",
        text_model["id"],
    )
    try:
        model = page.locator("#trafficModels .traffic-model")
        sync_api.expect(model).to_contain_text("stalled")
        assert not model.locator(".status-dot").evaluate("node => node.classList.contains('ready')")
        sync_api.expect(page.locator("#trafficActivityCounts")).to_contain_text("Ready models: 0")
        sync_api.expect(model).to_contain_text("Engine call age: 42 s")
        sync_api.expect(model).to_contain_text("Main: 2 running · 1 queued; long: 1 running · 1 queued")
    finally:
        page.evaluate("() => { refreshStatus = window.__stalledRefresh; scheduleStatusPoll(); }")
    view(page, "playground")
    page.select_option("#playgroundModel", text_model["id"])
    page.evaluate("request => setRequest(request)", CHOICE)
    page.route("**/api/decide", lambda route: route.fulfill(status=503, json={"error": "busy", "code": "OVERLOADED"}))
    page.click("#sendButton")
    sync_api.expect(page.locator("#decideError")).to_contain_text("Model is busy. Wait and retry.")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture
def page(browser, ui, text_model):
    """A fresh tab on basal-ui with the text model loaded; fails the test on any uncaught script error."""
    ui.load(text_model["id"])
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    tab = context.new_page()
    errors = []
    tab.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    tab.on(
        "console",
        lambda m: (
            errors.append(f"console: {m.text}")
            if m.type == "error" and "Failed to load resource" not in m.text
            else None
        ),
    )  # 4xx answers the page expects are not errors
    tab.set_default_timeout(WAIT)
    tab.goto(ui.url + "/")
    tab.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache && modelData.length > 0")
    yield tab
    context.close()
    assert not errors, errors


def view(page, name):
    if name == "settings":
        page.locator("#openSettings").click()
        sync_api.expect(page.locator("#settings")).to_be_visible()
        return
    destination = page.locator(f'.side-nav [data-view="{name}"]')
    if not destination.is_visible():
        disclosure = page.locator(".nav-tools")
        if not disclosure.locator("summary").evaluate("(el) => el.parentElement.open"):
            disclosure.locator("summary").click()
    destination.click()
    sync_api.expect(page.locator(f'section.view[data-page="{name}"]').first).to_be_visible()
    assert not page.locator(".nav-tools").evaluate("(el) => el.open")


def test_calibration_report_ignores_missing_optional_entries(page):
    page.evaluate("""() => renderCalibrationReport({
      fitted_on: {kept_shipped: null},
      thresholds: {'0.01': null, '0.05': {per_type: {choice: null, noul: {icc: 0.2}}}},
      conformal: {levels: {'0.7': null, '0.8': {per_type: {choice: null, noul: {}}}}}
    })""")
    text = page.locator("#reportDetails").text_content()
    assert "0.2" in text and "0.8" in text and "noul" in text


def open_request_settings(page):
    disclosure = page.locator("details.request-settings")
    if not disclosure.evaluate("(el) => el.open"):
        disclosure.locator("summary").click()


def open_appearance_controls(page):
    disclosure = page.locator(".appearance-controls details")
    if not disclosure.evaluate("(el) => el.open"):
        disclosure.locator("summary").click()


def manager_tab(page, name):
    view(page, "manager")
    tab = page.locator(f'[data-manager-tab="{name}"]')
    tab.click()
    sync_api.expect(tab).to_have_attribute("aria-selected", "true")
    sync_api.expect(page.locator(f"#manager-{name}")).to_be_visible()
    for other in MANAGER_TABS:
        if other != name:
            sync_api.expect(page.locator(f"#manager-{other}")).to_be_hidden()


@pytest.fixture
def isolated_ui(tmp_path):
    app = UI(tmp_path).start()
    yield app
    left = app.stop()
    assert not left, f"basal-serve children left running after Dashboard E2E: {left}"


def test_calibration_file_messages_are_separate_and_escaped(browser, tmp_path):
    # Snapshot of the calibration response; rendering does not require a model or fitting.
    messages = [
        "Warning: " + "The calibration data needs further review before use. " * 3,
        "Error: " + "The saved report could not be checked for this model. " * 3,
        "First warning: " + "Some labels were omitted from the fit. " * 4,
        "Second warning: <img src=x onerror=alert(1)> " + "Review each result carefully. " * 4,
    ]
    data = {
        "selected": "/synthetic.json",
        "shipped": {"file": "/shipped.json", "context": {"mode": "eager", "layout": "canonical"}},
        "files": [
            {
                "file": "/synthetic.json",
                "when": 1700000000,
                "imported": True,
                "warning": messages[0],
                "error": messages[1],
                "warnings": messages[2:],
                "has_report": True,
                "rows": "/synthetic.jsonl",
                "layout": "canonical",
            }
        ],
    }
    app = UI(tmp_path)
    app.settings.write_text(json.dumps({"check_updates": False, "auto_load": False}))
    app.start()
    context = browser.new_context(viewport={"width": 1000, "height": 900}, service_workers="block")
    context.route_web_socket("**/*", lambda ws: ws.close())
    context.route(
        "**/*", lambda route: route.continue_() if route.request.url.startswith(app.url + "/") else route.abort()
    )
    try:
        page = context.new_page()
        page.goto(app.url + "/")
        page.wait_for_load_state("networkidle")
        page.wait_for_function("() => statusCache !== null")
        page.evaluate(
            """data => {
          document.querySelector('#calibrationModel').innerHTML = '<option value="synthetic">synthetic</option>';
          document.querySelector('[data-page=manager]').hidden = false;
          document.querySelector('#manager-calibration').hidden = false;
          renderCalibrationFiles('synthetic', data);
        }""",
            data,
        )
        row = page.locator("#calibrationFiles tbody tr").last
        reasons = row.locator(".reason")
        assert reasons.all_text_contents() == messages
        assert row.locator("img").count() == 0
        assert row.locator("input[type=radio]").is_checked()
        assert row.locator("[data-report]").count() == row.locator("[data-refit]").count() == 1
        boxes = [row.locator("label").bounding_box()] + [reasons.nth(i).bounding_box() for i in range(4)]
        assert all(a["y"] + a["height"] <= b["y"] for a, b in zip(boxes, boxes[1:], strict=False))
    finally:
        context.close()
        assert not app.stop()


def test_foreground_pending_feedback(browser, isolated_ui, tmp_path):
    context = browser.new_context(reduced_motion="reduce", service_workers="block")
    page = context.new_page()
    try:
        page.add_init_script("""(() => {
          const fetch=window.fetch.bind(window);
          window.__foregroundRequests=[]; window.__completedRequests=[]; window.__batchJob=null;
          window.fetch=async(input,options={})=>{
            const path=new URL(String(input),location.href).pathname, method=options.method||'GET';
            if(path==='/api/hardware'&&!sessionStorage.getItem('heldHardware')){
              sessionStorage.setItem('heldHardware','1');
              return new Promise(resolve=>window.releaseHardware=()=>resolve(fetch(input,options)));
            }
            if(path==='/api/download'){
              const id=JSON.parse(options.body).id;
              window.__foregroundRequests.push({path,method,id});
              await new Promise(resolve=>setTimeout(resolve,id.endsWith('/slow')?1100:300));
              window.__completedRequests.push(id);
              return id.endsWith('/fail')
                ?new Response(JSON.stringify({detail:'Synthetic failure'}),{status:503,headers:{'content-type':'application/json'}})
                :new Response('{}',{headers:{'content-type':'application/json'}});
            }
            if(path==='/api/models/card'){
              window.__foregroundRequests.push({path,method});
              await new Promise(resolve=>setTimeout(resolve,1900));
              window.__completedRequests.push(path);
              return new Response(JSON.stringify({id:'public/card',repo:'public/card',url:'https://example.org',family:'basal-2.0',tier:'mini',label:'bf16',port:'bf16',size_bytes:1,media:[],quantisation:{scheme:'bf16',engine:'basal'},assessment:{mode:'eager',runnable:true,fit:'fits',fit_now:'fits',est_memory_bytes:1},downloaded:false,revisions:[]}),{headers:{'content-type':'application/json'}});
            }
            if(path==='/api/decide'){
              window.__foregroundRequests.push({path,method});
              await new Promise(resolve=>setTimeout(resolve,500));
              return new Response(JSON.stringify({detail:'Synthetic failure'}),{status:503,headers:{'content-type':'application/json'}});
            }
            if(path==='/api/status'){
              const response=await fetch(input,options),data=await response.json();
              if(window.__batchJob)data.jobs={...data.jobs,batch:window.__batchJob};
              return new Response(JSON.stringify(data),{headers:{'content-type':'application/json'}});
            }
            if(path==='/api/batch'&&method==='DELETE'){
              window.__foregroundRequests.push({path,method});
              await new Promise(resolve=>setTimeout(resolve,400));
              window.__batchJob={running:false,phase:'cancelled',done:1,total:5};
              return new Response('{}',{headers:{'content-type':'application/json'}});
            }
            return fetch(input,options);
          };
        })()""")
        page.goto(isolated_ui.url)
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Loading basal-ui…")
        page.evaluate("window.releaseHardware()")
        page.wait_for_function(
            "() => statusCache !== null && modelData.length && !document.querySelector('#pendingStatus').textContent"
        )
        assert page.locator("#pendingStatus").evaluate(
            "el => getComputedStyle(el).display !== 'none' && el.getAttribute('aria-live') === 'polite'"
        )
        page.evaluate("""() => {
          const source=modelData[0],models=['slow','fail','dialog'].map(name=>({...source,id:`public/${name}`,repo:`public/${name}`,family:'basal-2.0',tier:'mini',label:'bf16',port:'bf16',downloaded:false,attached:false,runnable:true,media_mode:false,media:[],fit:'fits',fit_now:'fits',weights_bytes:1,est_memory_bytes:1}));
          renderModels({models,suggestions:[],recommendation_backends:JSON.parse($('#recommendationBackend').dataset.choices),recommendation_note:''});
        }""")
        view(page, "models")
        page.evaluate("selectModelsTab('all')")
        fail_button = page.locator('#modelsTable .download-model[data-id="public/fail"]')
        fail_button.focus()
        fail_button.press("Enter")
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Working…")
        assert page.locator("#pendingStatus").evaluate("el => getComputedStyle(el,'::before').animationName === 'none'")
        assert page.evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches")
        sync_api.expect(page.locator("#toastStack")).to_contain_text("Synthetic failure")
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()

        page.emulate_media(reduced_motion="no-preference")
        slow_button = page.locator('#modelsTable .download-model[data-id="public/slow"]')
        slow_button.scroll_into_view_if_needed()
        slow_button.click()
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Working…")
        assert page.locator("#pendingStatus").evaluate(
            "el => {const s=getComputedStyle(el,'::before');return getComputedStyle(el).position === 'fixed' && s.animationName === 'pending-spin' && s.animationIterationCount === '2'}"
        )
        box = page.locator("#pendingStatus").bounding_box()
        assert box and box["x"] >= 0 and box["y"] >= 0 and box["y"] + box["height"] <= page.evaluate("innerHeight")
        page.screenshot(path=str(tmp_path / "loading-pending-en.png"))
        page.locator('#modelsTable .model-card-open[data-id="public/dialog"]').click()
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Working…")
        page.wait_for_function("() => window.__completedRequests.includes('public/slow')")
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Working…")
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()
        page.wait_for_function("() => document.querySelector('#modelCardDialog').open")

        page.locator("#modelCardBody").evaluate(
            "el=>el.append(document.querySelector('#modelsTable .download-model[data-id=\"public/dialog\"]'))"
        )
        dialog_button = page.locator('#modelCardBody .download-model[data-id="public/dialog"]')
        dialog_button.click()
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Working…")
        assert page.locator("#pendingStatus").evaluate(
            "el => el.closest('dialog')?.id === 'modelCardDialog' && getComputedStyle(el).position === 'static'"
        )
        page.screenshot(path=str(tmp_path / "loading-pending-dialog.png"))
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()
        page.locator("#modelCardDialog").evaluate("el => el.close()")

        view(page, "playground")
        page.evaluate(
            """request=>{
          selectedModel='public/slow';const select=$('#playgroundModel');
          select.innerHTML='<option value="public/slow">public/slow</option>';select.value=selectedModel;setRequest(request);
        }""",
            CHOICE,
        )
        page.evaluate("sendDecision();undefined")
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Sending a Decision…")
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()

        page.evaluate("localStorage.setItem('basal-ui.lang','pl')")
        page.reload()
        page.wait_for_function(
            "() => statusCache !== null && modelData.length && !document.querySelector('#pendingStatus').textContent"
        )
        page.evaluate("""() => {
          const source=modelData[0],models=['slow','fail','dialog'].map(name=>({...source,id:`public/${name}`,repo:`public/${name}`,family:'basal-2.0',tier:'mini',label:'bf16',port:'bf16',downloaded:false,attached:false,runnable:true,media_mode:false,media:[],fit:'fits',fit_now:'fits',weights_bytes:1,est_memory_bytes:1}));
          renderModels({models,suggestions:[],recommendation_backends:JSON.parse($('#recommendationBackend').dataset.choices),recommendation_note:''});
        }""")
        view(page, "models")
        page.evaluate("selectModelsTab('all')")
        fail_button = page.locator('#modelsTable .download-model[data-id="public/fail"]')
        fail_button.click()
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Trwa przetwarzanie…")
        page.screenshot(path=str(tmp_path / "loading-pending-pl.png"))
        sync_api.expect(page.locator("#toastStack")).to_contain_text("Synthetic failure")
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()

        view(page, "playground")
        page.evaluate(
            """request=>{
          selectedModel='public/slow';const select=$('#playgroundModel');
          select.innerHTML='<option value="public/slow">public/slow</option>';select.value=selectedModel;setRequest(request);
        }""",
            CHOICE,
        )
        page.evaluate("sendDecision();undefined")
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Wysyłanie Decyzji…")
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()

        view(page, "batch")
        page.evaluate("window.__batchJob={running:true,phase:'running',done:1,total:5};refreshStatus()")
        sync_api.expect(page.locator("#cancelBatch")).to_be_visible()
        cancel = page.locator("#cancelBatch")
        cancel.click()
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Trwa przetwarzanie…")
        sync_api.expect(page.locator("#batchProgress")).to_contain_text("Anulowano.")
        assert page.evaluate("window.__foregroundRequests.some(r=>r.path==='/api/batch'&&r.method==='DELETE')")
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()
    finally:
        context.close()


def test_pending_status_is_stable_and_does_not_block_narrow_controls(browser, isolated_ui):
    context = browser.new_context(viewport={"width": 390, "height": 844}, service_workers="block")
    page = context.new_page()
    page.set_default_timeout(10_000)
    try:
        page.goto(isolated_ui.url + "/")
        page.wait_for_function("() => statusCache !== null && !document.querySelector('#pendingStatus').textContent")
        page.evaluate("localStorage.setItem('basal-ui.lang','pl')")
        page.reload()
        page.wait_for_function("() => statusCache !== null && !document.querySelector('#pendingStatus').textContent")
        page.evaluate("""() => {
          const status=$('#pendingStatus'),descriptor=Object.getOwnPropertyDescriptor(Node.prototype,'textContent'),prepend=Element.prototype.prepend;
          window.__statusTextWrites=0;window.__statusMoveCalls=0;
          Object.defineProperty(status,'textContent',{get(){return descriptor.get.call(this)},set(value){window.__statusTextWrites++;descriptor.set.call(this,value)}});
          Element.prototype.prepend=function(...nodes){if(nodes.includes(status))window.__statusMoveCalls++;return prepend.apply(this,nodes)};
        }""")
        page.evaluate(
            "window.__firstPending=withPending('',()=>new Promise(resolve=>window.__firstResolve=resolve));undefined"
        )
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Trwa przetwarzanie…")
        page.evaluate("""() => {
          const status=$('#pendingStatus'),button=$('#openSettings'),box=status.getBoundingClientRect();
          button.style.cssText=`position:fixed;z-index:39;left:${box.left+8}px;top:${box.top+8}px;width:32px;height:28px;padding:0`;
        }""")
        box = page.locator("#openSettings").bounding_box()
        assert box
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        sync_api.expect(page.locator("#settings")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.evaluate(
            "window.__secondPending=withPending('',()=>new Promise(resolve=>window.__secondResolve=resolve));undefined"
        )
        assert page.evaluate("window.__statusTextWrites === 1 && window.__statusMoveCalls === 0")
        page.evaluate("window.__firstResolve()")
        sync_api.expect(page.locator("#pendingStatus")).to_have_text("Trwa przetwarzanie…")
        page.evaluate("window.__secondResolve()")
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()
        assert page.evaluate("window.__statusTextWrites === 2 && window.__statusMoveCalls === 0")
    finally:
        context.close()


def test_confirming_destructive_actions_does_not_show_pending_until_accepted(browser, isolated_ui):
    context = browser.new_context(service_workers="block")
    page = context.new_page()
    page.set_default_timeout(10_000)
    deletes = []
    page.on("request", lambda request: deletes.append(request.url) if request.method == "DELETE" else None)
    try:
        page.route(
            "**/api/stats",
            lambda route: route.fulfill(
                json={
                    "models": {
                        "public/pending-test": {
                            "requests": 1,
                            "questions": 1,
                            "avg_best_prob": None,
                            "avg_latency_ms": None,
                            "p95_ms": None,
                            "input_tokens": 1,
                            "last_used": None,
                            "by_type": {},
                        }
                    },
                    "benchmarks": {},
                }
            ),
        )
        page.goto(isolated_ui.url + "/")
        page.wait_for_function("() => statusCache !== null && !document.querySelector('#pendingStatus').textContent")
        manager_tab(page, "usage")
        page.locator('#statsTable [data-reset="public/pending-test"]').click()
        sync_api.expect(page.locator("#confirmDialog")).to_be_visible()
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()
        page.locator("#confirmCancel").click()
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()

        view(page, "history")
        page.locator("#clearHistory").click()
        sync_api.expect(page.locator("#confirmDialog")).to_be_visible()
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()
        page.locator("#confirmCancel").click()
        sync_api.expect(page.locator("#pendingStatus")).to_be_empty()
        assert deletes == []
    finally:
        context.close()


@pytest.mark.parametrize("width", [390, 1099, 1100, 1440, 1920])
def test_polish_navigation_hit_targets_and_keyboard(browser, isolated_ui, width):
    context = browser.new_context(viewport={"width": width, "height": 900})
    page = context.new_page()
    try:
        page.goto(isolated_ui.url)
        page.evaluate("localStorage.setItem('basal-ui.lang', 'pl')")
        page.reload()
        page.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache")
        settings = page.locator("#openSettings")
        tools = page.locator(".nav-tools > summary")
        settings.click(timeout=5000)
        sync_api.expect(page.locator("#settings")).to_be_visible()
        tools.click(timeout=5000)
        assert page.locator(".nav-tools").evaluate("(el) => el.open")
        tools.press("Enter")
        assert not page.locator(".nav-tools").evaluate("(el) => el.open")
        tools.focus()
        tools.press("Tab")
        assert settings.evaluate("(el) => document.activeElement === el")
        assert settings.evaluate(
            "(el) => getComputedStyle(el).outlineStyle !== 'none' || getComputedStyle(el).boxShadow !== 'none'"
        )
        settings.press("Enter")
        sync_api.expect(page.locator("#settings")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.evaluate("""() => {
            const el = document.createElement('h3');
            document.querySelector('.model-card-body').append(el);
            const style = getComputedStyle(el);
            const ratio = parseFloat(style.lineHeight) / parseFloat(style.fontSize);
            el.remove();
            return ratio >= 1.2 && ratio <= 1.3;
        }""")
    finally:
        context.close()


def test_dashboard_default_records_real_decisions_and_resets_model_traffic(browser, isolated_ui, text_model):
    model_id = text_model["id"]
    isolated_ui.load(model_id)
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    page = context.new_page()
    page.set_default_timeout(WAIT)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(isolated_ui.url + "/")
        page.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache && modelData.length > 0")
        sync_api.expect(page.locator("#dashboard")).to_be_visible()
        before = isolated_ui.get("/api/traffic", params={"minutes": 15})
        assert before["requests"] == before["input_tokens"] == 0
        assert isolated_ui.get("/api/stats")["models"].get(model_id) is None

        view(page, "playground")
        page.select_option("#playgroundModel", model_id)
        page.evaluate("request => setRequest(request)", CHOICE)
        with page.expect_response(lambda response: response.url.endswith("/api/decide"), timeout=WAIT) as decision:
            page.click("#sendButton")
        assert decision.value.status == 200, decision.value.text()
        sync_api.expect(page.locator("#results article.answer")).to_be_visible()

        view(page, "dashboard")
        page.wait_for_function(
            r"() => Number(document.querySelector('#traffic-requests-note').textContent.match(/\d+/)?.[0]) > 0",
            timeout=WAIT,
        )
        traffic = isolated_ui.get("/api/traffic", params={"minutes": 15})
        stats = isolated_ui.get("/api/stats")["models"][model_id]
        assert traffic["requests"] == 1 and traffic["input_tokens"] > 0
        assert traffic["requests_per_s"] > 0 and traffic["input_tokens_per_s"] > 0
        assert len(traffic["endpoints"]) == 1
        endpoint = traffic["endpoints"][0]
        assert (endpoint["endpoint"], endpoint["method"], endpoint["requests"], endpoint["errors"]) == (
            "/api/decide",
            "POST",
            1,
            0,
        )
        assert re.search(r"[1-9]\d*(?:\.\d+)?|0\.\d*[1-9]", page.locator("#traffic-requests").inner_text())
        assert re.search(r"[1-9]\d*(?:\.\d+)?|0\.\d*[1-9]", page.locator("#traffic-tokens").inner_text())
        endpoint_row = page.locator("#trafficEndpoints tr").filter(has_text="/api/decide")
        sync_api.expect(endpoint_row).to_be_visible()
        sync_api.expect(endpoint_row).to_contain_text("POST")
        sync_api.expect(endpoint_row).to_contain_text("1")

        page.select_option("#trafficWindow", "1h")
        sync_api.expect(page.locator("#traffic-requests")).not_to_have_text("—", timeout=WAIT)
        sync_api.expect(page.locator("#traffic-requests-note")).to_contain_text("1")
        sync_api.expect(endpoint_row).to_be_visible()
        page.locator('[data-traffic-metric="requests_per_s"]').click()
        sync_api.expect(page.locator('[data-traffic-metric="requests_per_s"]')).to_have_attribute(
            "aria-pressed", "true"
        )

        manager_tab(page, "usage")
        reset_control = page.locator(f'#statsTable [data-reset="{model_id}"]')
        sync_api.expect(reset_control).to_be_visible()
        model_row = reset_control.locator("xpath=ancestor::tr")
        for value in (stats["requests"], stats["input_tokens"]):
            sync_api.expect(model_row).to_contain_text(str(value))
        view(page, "dashboard")
        dashboard_models = page.locator("#trafficModels")
        sync_api.expect(dashboard_models).to_be_visible()
        for value in (stats["requests"], stats["input_tokens"]):
            sync_api.expect(dashboard_models).to_contain_text(str(value))

        model_article = dashboard_models.locator(f'.traffic-model:has(strong[title="{model_id}"])')
        sync_api.expect(model_article.locator(".traffic-model-requests")).to_have_text(str(stats["requests"]))
        sync_api.expect(model_article.locator(".traffic-model-tokens")).to_have_text(str(stats["input_tokens"]))

        isolated_ui.delete(f"/api/stats/{model_id}")
        assert isolated_ui.get("/api/stats")["models"].get(model_id) is None
        assert isolated_ui.get("/api/traffic", params={"minutes": 15})["requests"] == 0
        page.wait_for_function(
            r"() => Number(document.querySelector('#traffic-requests-note').textContent.match(/\d+/)?.[0]) === 0",
            timeout=WAIT,
        )
        sync_api.expect(page.locator("#trafficEndpoints")).not_to_contain_text("/api/decide")
        assert not errors, errors
    finally:
        context.close()


def test_dashboard_unavailable_stats_and_status_recover(browser, isolated_ui, text_model):
    model_id = text_model["id"]
    isolated_ui.load(model_id)
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    page = context.new_page()
    page.set_default_timeout(WAIT)
    try:
        page.goto(isolated_ui.url + "/")
        page.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache && modelData.length > 0")
        view(page, "playground")
        page.select_option("#playgroundModel", model_id)
        page.evaluate("request => setRequest(request)", CHOICE)
        with page.expect_response(lambda response: response.url.endswith("/api/decide"), timeout=WAIT) as decision:
            page.click("#sendButton")
        assert decision.value.status == 200, decision.value.text()
        stats = isolated_ui.get("/api/stats")["models"][model_id]
        assert stats["requests"] > 0 and stats["input_tokens"] > 0

        def unavailable_stats(route):
            if route.request.method == "GET":
                route.fulfill(status=503, content_type="application/json", body='{"detail":"temporarily unavailable"}')
            else:
                route.continue_()

        view(page, "dashboard")
        page.route("**/api/stats", unavailable_stats)
        with page.expect_response(
            lambda response: response.url.endswith("/api/stats") and response.status == 503,
            timeout=WAIT,
        ):
            page.reload()
        page.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache && modelData.length > 0")
        sync_api.expect(page.locator(".traffic-model-requests")).to_have_text("—")
        sync_api.expect(page.locator(".traffic-model-tokens")).to_have_text("—")
        sync_api.expect(page.locator("#traffic-requests")).not_to_have_text("—", timeout=WAIT)

        page.unroute("**/api/stats", unavailable_stats)
        page.reload()
        page.wait_for_function(
            """model => {
              const requests = document.querySelector('.traffic-model-requests');
              const tokens = document.querySelector('.traffic-model-tokens');
              return requests && tokens && requests.textContent.trim() !== '—' &&
                tokens.textContent.trim() !== '—' && document.querySelector('.traffic-model strong')?.title === model;
            }""",
            arg=model_id,
        )
        model_article = page.locator(f'.traffic-model:has(strong[title="{model_id}"])')
        sync_api.expect(model_article.locator(".traffic-model-requests")).to_have_text(str(stats["requests"]))
        sync_api.expect(model_article.locator(".traffic-model-tokens")).to_have_text(str(stats["input_tokens"]))

        def unavailable_status(route):
            if route.request.method == "GET":
                route.fulfill(status=503, content_type="application/json", body='{"detail":"temporarily unavailable"}')
            else:
                route.continue_()

        page.route("**/api/status", unavailable_status)
        with page.expect_response(
            lambda response: response.url.endswith("/api/status") and response.status == 503,
            timeout=WAIT,
        ):
            page.evaluate("() => refreshStatus()")
        page.wait_for_function(
            """() => document.querySelector('#trafficModels .traffic-model') === null &&
              document.querySelector('#trafficActivityCounts').textContent.trim() === '' &&
              ['#traffic-tokens','#traffic-requests','#traffic-latency','#traffic-errors']
                .every(selector => document.querySelector(selector).textContent.trim() === '—')"""
        )

        page.unroute("**/api/status", unavailable_status)
        page.evaluate("() => refreshStatus()")
        page.wait_for_function(
            """model => {
              const article = [...document.querySelectorAll('#trafficModels .traffic-model')]
                .find(el => el.querySelector('strong')?.title === model);
              return article !== undefined;
            }""",
            arg=model_id,
        )
    finally:
        context.close()


def test_manager_tab_routes_follow_click_keyboard_reload_and_back(page):
    manager_tab(page, "library")
    benchmarks = page.locator('[data-manager-tab="benchmarks"]')
    benchmarks.click()
    sync_api.expect(page.locator("#manager-benchmarks")).to_be_visible()
    sync_api.expect(page).to_have_url(re.compile(r"#manager/benchmarks$"))

    benchmarks.focus()
    page.keyboard.press("ArrowRight")
    calibration = page.locator('[data-manager-tab="calibration"]')
    sync_api.expect(calibration).to_have_attribute("aria-selected", "true")
    sync_api.expect(page.locator("#manager-calibration")).to_be_visible()
    sync_api.expect(page).to_have_url(re.compile(r"#manager/calibration$"))

    page.reload()
    sync_api.expect(page.locator('[data-manager-tab="calibration"]')).to_have_attribute("aria-selected", "true")
    sync_api.expect(page.locator("#manager-calibration")).to_be_visible()

    page.go_back()
    sync_api.expect(page.locator('[data-manager-tab="benchmarks"]')).to_have_attribute("aria-selected", "true")
    sync_api.expect(page.locator("#manager-benchmarks")).to_be_visible()
    sync_api.expect(page).to_have_url(re.compile(r"#manager/benchmarks$"))


def test_every_view_renders(page, text_model):
    sync_api.expect(page.locator("#dashboard")).to_be_visible()
    for name in VIEWS:
        view(page, name)
    for name in MANAGER_TABS:
        manager_tab(page, name)
    manager_tab(page, "library")
    sync_api.expect(page.locator("#loadedModels")).to_contain_text(text_model["id"])
    sync_api.expect(page.locator("#footerState")).to_contain_text("ready")


@pytest.mark.parametrize("skin", ["green", "orange"])
def test_visible_ui_text_meets_wcag_contrast_in_both_themes(page, skin):
    def low_contrast():
        return page.evaluate("""() => {
          const rgb = value => {
            const m = value.match(/[\\d.]+/g);
            return m ? m.slice(0,3).map(Number) : null;
          };
          const alpha = value => value.startsWith('rgba(') ? Number(value.match(/,\\s*([\\d.]+)\\s*\\)$/)?.[1] ?? 1) : 1;
          const luminance = c => {
            const s = c.map(v => v / 255).map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4);
            return .2126*s[0] + .7152*s[1] + .0722*s[2];
          };
          const visible = el => el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden';
          const targets = [...document.querySelectorAll('button,.badge,.chip,[role="tab"],.side-nav button,[role="alert"],.banner')];
          return targets.filter(el => visible(el) && !(el instanceof HTMLButtonElement && el.disabled) && el.textContent.trim()).flatMap(el => {
            const style = getComputedStyle(el), fg = rgb(style.color);
            const ancestors=[];for(let node=el;node;node=node.parentElement)ancestors.unshift(node);
            let bg=[255,255,255], opacity=1;
            for(const node of ancestors){
              const computed=getComputedStyle(node), color=computed.backgroundColor, a=alpha(color), c=rgb(color);
              if(c)bg=c.map((v,i)=>v*a+bg[i]*(1-a));
              opacity*=Number(computed.opacity);
            }
            if (!fg) return [];
            const displayed=fg.map((v,i)=>v*opacity+bg[i]*(1-opacity));
            const ratio = (Math.max(luminance(displayed), luminance(bg)) + .05) / (Math.min(luminance(displayed), luminance(bg)) + .05);
            const size = parseFloat(style.fontSize), bold = parseInt(style.fontWeight, 10) >= 700;
            const required = size >= 24 || (bold && size >= 18.66) ? 3 : 4.5;
            return ratio + .01 < required ? [{text: el.textContent.trim().slice(0,60), ratio, required, fg: style.color, bg}] : [];
          });
        }""")

    page.evaluate("skin => StudioShell.applySkin(skin)", skin)
    for theme in ("light", "dark"):
        appearance = page.locator(".appearance-controls")
        choice = appearance.locator(f'[data-theme-choice="{theme}"]')
        if not choice.is_visible():
            appearance.locator("summary").click()
        choice.click()
        page.wait_for_timeout(300)
        for name in VIEWS:
            view(page, name)
            assert not low_contrast(), f"{theme} {name}: {low_contrast()}"
            if name == "models":
                page.click("#allModelsTab")
                assert not low_contrast(), f"{theme} models/all: {low_contrast()}"
        for name in MANAGER_TABS:
            manager_tab(page, name)
            assert not low_contrast(), f"{theme} manager/{name}: {low_contrast()}"
    page.evaluate("() => applyTheme('system')")


@pytest.mark.parametrize("request_", advanced_requests(), ids=lambda r: r["id"])
def test_the_playground_builds_sends_and_renders_each_question_type(page, text_model, request_):
    if request_["id"] == "rank-passages" and not feature("rank"):
        pytest.skip("Engine lacks rank questions")
    view(page, "playground")
    page.select_option("#playgroundModel", text_model["id"])
    index = page.evaluate("id => examples.findIndex(e => e.file === 'advanced' && e.id === id)", request_["id"])
    page.select_option("#examples", str(index))
    built = page.evaluate("() => buildRequest()")
    assert built["state"] == request_["state"]
    assert built["questions"] == request_["questions"]  # exactly the request: the builder never rewrites it
    page.click("#sendButton")
    page.wait_for_selector("#results article.answer")
    sync_api.expect(page.locator("#decideError")).to_be_hidden()
    articles = page.locator("#results article.answer")
    sync_api.expect(articles).to_have_count(len(request_["questions"]))
    q_type = next(iter(request_["questions"].values()))["type"]
    sync_api.expect(articles.first.locator("h3 .chip").first).to_have_text(q_type)
    if q_type in ("compress", "extract"):
        sync_api.expect(page.locator("#results .source-view mark").first).to_be_visible()
    if q_type == "verify":
        sync_api.expect(articles.first.locator("tbody tr")).to_have_count(3)
    if q_type == "rank":
        sync_api.expect(articles.first.locator("tbody tr")).to_have_count(2)


def test_playground_request_names_media_and_history_replay_are_lossless_until_send(page, text_model):
    view(page, "playground")
    page.evaluate("() => { addQuestion(); addQuestion(); }")
    assert page.evaluate("() => [...document.querySelectorAll('.q-name')].slice(-2).map(x => x.value)") == [
        "question2",
        "question3",
    ]

    page.evaluate("() => { document.querySelector('.q-name').value = '__proto__'; }")
    assert page.evaluate("() => Object.hasOwn(buildRequest().questions, '__proto__')")

    request = {
        "model": text_model["id"],
        "state": "inspect",
        "questions": {"q": {"type": "choice", "instructions": "Choose", "criteria": {"a": None, "b": None}}},
        "media": [{"type": "image", "data": "aGVsbG8="}],
        "detail": "high",
    }
    page.evaluate("r => setRequest(r)", request)
    assert page.evaluate("() => selectedModel") == text_model["id"]
    assert page.evaluate("() => [selectedMedia.length, $('#mediaDetail').value, buildRequest().media[0].data]") == [
        1,
        "high",
        "aGVsbG8=",
    ]
    unsupported = {**request, "vendor_extension": {"keep": True}}
    page.evaluate("r => setRequest(r)", unsupported)
    assert page.locator("#editJsonToggle").is_checked()
    sync_api.expect(page.locator("#mediaError")).to_be_visible()
    assert page.evaluate("() => JSON.parse($('#requestJson').value).vendor_extension") == {"keep": True}
    assert page.evaluate("() => selectedMedia.length") == 0
    for unsupported_value in (
        {"media": "opaque"},
        {"media": [{"type": "image", "data": "aGVsbG8=", "name": "x.png"}]},
        {"lang": "fr"},
    ):
        page.evaluate("([base,extra]) => setRequest({...base,...extra})", [request, unsupported_value])
        assert page.locator("#editJsonToggle").is_checked()
        assert page.evaluate("() => JSON.parse($('#requestJson').value)") == {**request, **unsupported_value}

    page.evaluate(
        "r => setRequest(r)",
        {"state": "inspect", "questions": {"q": request["questions"]["q"], "q2": request["questions"]["q"]}},
    )
    page.locator(".q-name").first.fill("same")
    page.locator(".q-name").nth(1).fill("same")
    decide_calls = []

    def reject_decision(route):
        decide_calls.append(1)
        route.fulfill(status=500, body="unexpected send")

    page.route("**/api/decide", reject_decision)
    page.click("#sendButton")
    sync_api.expect(page.locator("#decideError")).to_contain_text("non-blank and unique")
    assert page.locator(".q-name:invalid").count() == 1
    assert not decide_calls

    page.locator(".q-name").nth(1).fill("")
    page.click("#sendButton")
    sync_api.expect(page.locator("#decideError")).to_contain_text("non-blank and unique")
    assert not decide_calls
    preset_calls = []

    def count_presets(route):
        if route.request.method == "PUT":
            preset_calls.append(route.request.method)
        route.continue_()

    page.route("**/api/presets", count_presets)
    page.click("#saveRequestPreset")
    page.fill("#presetName", "invalid")
    page.click("#presetNameSave")
    assert "PUT" not in preset_calls

    page.evaluate(
        "([model,r]) => replayRequest({model,replay_request:r,replay_error:null})",
        [text_model["id"], {"state": "replayed", "questions": {"q": request["questions"]["q"]}}],
    )
    assert page.locator("#stateInput").input_value() == "replayed"
    assert page.locator("#results article.answer").count() == 0
    assert not decide_calls


def test_history_preserves_data_fields_through_recording_and_browser_replay(page, ui, text_model):
    """PR #4: recording and Replay must not rewrite ordinary fields named data."""
    request = {
        "state": {"data": "The customer reports a privacy leak.", "ticket": "e2e-data-field"},
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Choose the kind of problem.",
                "criteria": {"data": "A data or privacy problem", "other": "Other"},
            }
        },
    }
    view(page, "playground")
    page.evaluate("request => setRequest(request)", request)
    with page.expect_response(lambda response: "/api/decide" in response.url, timeout=WAIT) as sent:
        page.click("#sendButton")
    assert sent.value.status == 200
    assert sent.value.json()["answers"]["q"]["choice"] in request["questions"]["q"]["criteria"]

    def latest_record():
        items = ui.get(
            "/api/history", params={"model": text_model["id"], "source": "playground", "q": "e2e-data-field"}
        )["items"]
        return ui.get(f"/api/history/{items[0]['id']}")

    recorded = latest_record()
    assert recorded["request"]["state"] == request["state"]
    assert recorded["request"]["questions"] == request["questions"]
    assert recorded["replay_error"] is None
    assert recorded["replay_request"]["questions"] == request["questions"]

    view(page, "history")
    row = page.locator(f'tr[data-history="{recorded["id"]}"]')
    row.locator(".history-open").click()
    page.locator(f'tr[data-history="{recorded["id"]}"] + .history-detail .replay-request').click()
    sync_api.expect(page.locator('section.view[data-page="playground"]')).to_be_visible()
    replay = page.evaluate("() => $('#editJsonToggle').checked ? JSON.parse($('#requestJson').value) : buildRequest()")
    assert replay["state"] == request["state"]
    assert replay["questions"] == request["questions"]
    with page.expect_response(lambda response: "/api/decide" in response.url, timeout=WAIT) as resent:
        page.click("#sendButton")
    assert resent.value.status == 200
    assert latest_record()["request"]["questions"] == request["questions"]


def test_server_messages_translate_in_polish_and_remain_english(page):
    page.evaluate("localStorage.setItem('basal-ui.lang', 'pl')")
    page.reload()
    page.wait_for_function("() => typeof statusCache !== 'undefined' && modelData.length > 0")
    fixture = page.evaluate("""async () => {
      const data = await fetch('/api/models').then(r => r.json());
      const source = data.models.find(m => m.runnable);
      let unavailable = data.models.find(m => !m.runnable && m.reason_code &&
        ['basal-1.0', 'basal-1.5'].includes(m.family));
      if (!unavailable) {
        unavailable = {...source, id: '__e2e_older_unavailable__', family: 'basal-1.5', port: 'GGUF',
          label: 'GGUF Q8_0', runnable: false,
          reason: 'this GGUF conversion ships no tokenizer or calibration and its model card names no base model',
          reason_code: 'gguf_base', reason_params: {}};
        data.models.push(unavailable);
      }
      const packed = {...source, id: '__e2e_packed__', family: 'basal-2.0', tier: 'mini',
        label: 'MLX 8-bit', runnable: true};
      const multimodal = {...source, id: '__e2e_multimodal__', family: 'basal-omni-1.0',
        tier: 'mini', runnable: true};
      data.models.push(packed, multimodal);
      const packedParams = {tier: 'mini', label: 'MLX 8-bit', estimate: 3.7, memory: 6.4};
      const packedText = 'mini in MLX 8-bit: needs about 3.7 GB of 6.4 GB available; about 1.5x faster with --mlx-packed (Load options)';
      const multimodalParams = {kinds: ['image', 'audio'], mode: 'eager'};
      const multimodalText = 'images and audio, served with --mode eager';
      data.suggestions.push(
        {slot: 'recommended', id: packed.id, why: packedText, why_code: 'suggest_packed', why_params: packedParams},
        {slot: 'multimodal', id: multimodal.id, why: multimodalText,
          why_code: 'suggest_multimodal', why_params: multimodalParams});
      return {data, unavailable,
              suggestion: data.suggestions.find(s => s.why_code),
              packed: data.suggestions.find(s => s.id === packed.id),
              multimodal: data.suggestions.find(s => s.id === multimodal.id)};
    }""")
    page.route(re.compile(r"/api/models(?:\?.*)?$"), lambda route: route.fulfill(json=fixture["data"]))
    page.evaluate("() => loadModels()")
    unavailable, suggestion = fixture["unavailable"], fixture["suggestion"]
    assert unavailable and suggestion
    assert unavailable["family"] in {"basal-1.0", "basal-1.5"}
    view(page, "models")
    page.click("#allModelsTab")
    page.select_option("#modelRunAvailabilityFilter", "unavailable")
    page.check("#olderToggle")
    translated_reason = page.evaluate("m => ts(m.reason, m.reason_code, m.reason_params)", unavailable)
    assert translated_reason != unavailable["reason"]
    reason = page.locator("#modelsTable .reason").filter(has_text=translated_reason)
    sync_api.expect(reason.first).to_be_visible()
    sync_api.expect(reason.first).to_have_text(translated_reason)

    page.click("#suggestedTab")
    translated_why = page.evaluate("s => ts(s.why, s.why_code, s.why_params)", suggestion)
    assert translated_why != suggestion["why"]
    sync_api.expect(page.locator("#suggested .why").filter(has_text=translated_why).first).to_be_visible()
    for key in ("packed", "multimodal"):
        card = fixture[key]
        translated = page.evaluate("s => ts(s.why, s.why_code, s.why_params)", card)
        assert translated != card["why"]
        sync_api.expect(page.locator("#suggested .why").filter(has_text=translated).first).to_be_visible()
    assert "obrazy i audio" in page.evaluate("s => ts(s.why, s.why_code, s.why_params)", fixture["multimodal"])
    assert "--mlx-packed" in page.evaluate("s => ts(s.why, s.why_code, s.why_params)", fixture["packed"])
    assert (
        page.evaluate("""() => ts('mini in bf16: needs about — of a 8.6 GB budget',
      'suggest_recommended_budget', {tier: 'mini', label: 'bf16', estimate: null, memory: 8.6})""")
        == "mini w formacie bf16: potrzeba około — z budżetu 8.6 GB"
    )

    options_target = page.evaluate("""async () => {
      for (const m of modelData.filter(x => x.runnable)) {
        const data = await fetch(`/api/models/options?id=${encodeURIComponent(m.id)}`).then(r => r.json());
        const mode = data.modes.find(x => x.reason_code);
        if (mode) return {id: m.id, mode, text: ts(mode.reason, mode.reason_code, mode.reason_params)};
      }
      return null;
    }""")
    assert options_target
    page.click("#allModelsTab")
    page.select_option("#modelRunAvailabilityFilter", "available")
    page.locator(f'#modelsTable .options-model[data-id="{options_target["id"]}"]').click()
    sync_api.expect(page.locator("#loadOptions")).to_be_visible()
    sync_api.expect(
        page.locator("#loadOptions .option-mode.unavailable small").filter(has_text=options_target["text"]).first
    ).to_be_visible()
    assert options_target["text"] != options_target["mode"]["reason"]

    page.evaluate("localStorage.setItem('basal-ui.lang', 'en')")
    page.reload()
    page.wait_for_function("() => typeof statusCache !== 'undefined' && modelData.length > 0")
    view(page, "models")
    page.click("#allModelsTab")
    page.select_option("#modelRunAvailabilityFilter", "unavailable")
    page.check("#olderToggle")
    sync_api.expect(page.locator("#modelsTable .reason").filter(has_text=unavailable["reason"]).first).to_be_visible()
    page.click("#suggestedTab")
    sync_api.expect(page.locator("#suggested .why").filter(has_text=suggestion["why"]).first).to_be_visible()
    page.click("#allModelsTab")
    page.select_option("#modelRunAvailabilityFilter", "available")
    page.locator(f'#modelsTable .options-model[data-id="{options_target["id"]}"]').click()
    sync_api.expect(
        page.locator("#loadOptions .option-mode.unavailable small")
        .filter(has_text=options_target["mode"]["reason"])
        .first
    ).to_be_visible()


UNTRANSLATED = """() => {  // visible text and labels that are a key of the Polish dictionary, shown in English
  const shown = el => el && el.getClientRects().length > 0;
  const english = s => Object.hasOwn(PL, s) && PL[s] !== s;
  const out = new Set(), walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = walk.nextNode());) { const s = n.nodeValue.trim(); if (s && shown(n.parentElement) && english(s)) out.add(s); }
  for (const a of ['title', 'placeholder', 'aria-label'])
    for (const el of document.querySelectorAll(`[${a}]`)) { const s = el.getAttribute(a).trim(); if (shown(el) && english(s)) out.add(`@${a}: ${s}`); }
  return [...out];
}"""


def test_polish_ui_leaves_no_frontend_text_in_english(page, text_model):
    page.evaluate("localStorage.setItem('basal-ui.lang', 'pl')")
    page.reload()
    page.wait_for_function("() => typeof statusCache !== 'undefined' && modelData.length > 0")
    assert page.evaluate("() => [document.documentElement.lang, LANG]") == ["pl", "pl"]
    left = {}
    appearance = page.locator(".appearance-controls")
    appearance.locator("summary").click()
    left["appearance"] = page.evaluate(UNTRANSLATED)
    appearance.locator("summary").click()
    disclosure = page.locator(".nav-tools")
    if not disclosure.evaluate("(el) => el.open"):
        disclosure.locator("summary").click()
    left["Tools navigation"] = page.evaluate(UNTRANSLATED)
    disclosure.locator("summary").click()
    for name in VIEWS:
        view(page, name)
        page.wait_for_timeout(300)
        if name == "history":
            page.evaluate("""() => renderHistory(['mcp','api','playground'].map((source,i) => ({
              id:'stub'+i,ts:1,model:'Remek/basal-2.0-mini',source,state_preview:'test',
              answers:{},latency_ms:1,status:'ok'
            })))""")
        left[name] = page.evaluate(UNTRANSLATED)
        if name == "models":
            for tab in ("#suggestedTab", "#allModelsTab"):
                page.click(tab)
                left[f"models {tab}"] = page.evaluate(UNTRANSLATED)
    for tab in MANAGER_TABS:
        manager_tab(page, tab)
        page.wait_for_timeout(300)
        if tab == "benchmarks":
            page.evaluate("""() => {
              statsData.benchmarks = {stub: [{kind:'modes', model:'Remek/basal-2.0-mini',
                set:'bundled', when:1, modes:[{mode:'eager',dec_s:2}]}]};
              renderBenchmarkResults();
            }""")
        left[f"manager {tab}"] = page.evaluate(UNTRANSLATED)
    view(page, "models")
    page.click("#allModelsTab")
    page.locator(f'#modelsTable .options-model[data-id="{text_model["id"]}"]').click()
    sync_api.expect(page.locator("#loadOptions")).to_be_visible()
    left["load options"] = page.evaluate(UNTRANSLATED)
    page.click("#optionsCancel")
    page.evaluate("id => openModelCard(id)", text_model["id"])
    sync_api.expect(page.locator("#modelCardDialog")).to_be_visible()
    left["model card"] = page.evaluate(UNTRANSLATED)
    assert not {key: value for key, value in left.items() if value}, left


def test_model_manager_disk_rows_stack_without_overflow_at_mobile_width(page, text_model):
    page.set_viewport_size({"width": 390, "height": 844})
    view(page, "manager")
    rows = page.locator("#diskModels .disk-row")
    sync_api.expect(rows.filter(has=page.locator(f'[data-id="{text_model["id"]}"]'))).to_be_visible()
    for index in range(rows.count()):
        row = rows.nth(index)
        assert row.locator(".disk-info").evaluate("(el) => el.getBoundingClientRect().width") > 100
        assert row.locator(".disk-actions").evaluate("""el => {
          const row = el.closest('.disk-row'), a = el.getBoundingClientRect(), b = row.getBoundingClientRect();
          return a.left >= b.left && a.right <= b.right;
        }""")


def test_media_example_loads_with_a_notice_and_draws_element_probabilities(page, text_model):
    view(page, "playground")
    page.select_option("#playgroundModel", text_model["id"])
    index = page.evaluate("() => examples.findIndex(e => e.id === 'media-01-checkout-elements')")
    page.select_option("#examples", str(index))
    sync_api.expect(page.locator("#mediaError")).to_contain_text("Load with media")  # a text model takes no images
    assert page.evaluate("() => selectedMedia.map(m => m.file.name)") == ["checkout.png"]
    sync_api.expect(page.locator("#mediaField")).to_be_visible()
    sync_api.expect(page.locator("#mediaInput")).to_be_disabled()
    decide_calls = []
    page.route("**/api/decide", lambda route: (decide_calls.append(1), route.fulfill(status=500, body="sent")))
    page.click("#sendButton")
    sync_api.expect(page.locator("#decideError")).to_contain_text("does not take images")  # refused before sending
    assert not decide_calls
    page.evaluate("() => { loadedMedia = ['image', 'audio']; }")  # as on a media model: evidence is what is refused
    open_request_settings(page)

    page.check("#editJsonToggle")
    page.evaluate("""() => { const r = JSON.parse($('#requestJson').value); r.questions.click_target.evidence = true;
      $('#requestJson').value = JSON.stringify(r); }""")
    page.click("#sendButton")
    sync_api.expect(page.locator("#decideError")).to_contain_text('turn off "Evidence spans" on click_target')
    assert not decide_calls
    page.evaluate("() => { loadedMedia = []; }")
    page.evaluate("""() => renderResults({answers: {click_target: {type: 'choice', choice: '1',
      probabilities: {'1': 0.7, '2': 0.2, '3': 0.05, '4': 0.05}}}}, buildRequest())""")
    overlay = page.locator("#results .image-source svg")
    assert overlay.locator("rect").count() == 4
    assert "checkout.png" in overlay.get_attribute("aria-label")
    sync_api.expect(overlay.locator("text").first).to_have_text("1 · 70.0%")
    page.select_option(
        "#examples", str(page.evaluate("() => examples.findIndex(e => e.id === 'media-04-voice-complaint')"))
    )
    sync_api.expect(page.locator("#mediaItems audio.media-audio")).to_have_count(1)
    assert page.evaluate("() => selectedMedia.map(m => m.file.name)") == ["complaint_pl.wav"]


RUBRIC = {
    "state": "Od wczoraj nie mogę zalogować się do aplikacji.",
    "questions": {
        "category": {
            "type": "classify",
            "option_keys": "show",
            "labels": [{"name": "bug", "rubric": "błąd aplikacji"}, {"name": "billing"}],
        },
        "dept": {"type": "choice", "instructions": "Który dział?", "criteria": ["it", "sales"]},
    },
}


def test_the_builder_keeps_what_it_cannot_write_in_its_own_form(page):
    view(page, "playground")
    page.evaluate("r => setRequest(r)", RUBRIC)
    assert page.evaluate("() => buildRequest().questions") == RUBRIC["questions"]
    cards = page.locator(".question")
    cards.nth(0).locator(".q-instructions-input").fill("Jaka to kategoria?")  # an edit elsewhere on the card
    cards.nth(1).locator(".q-instructions-input").fill("Do którego działu?")
    built = page.evaluate("() => buildRequest().questions")
    assert built["category"]["labels"] == RUBRIC["questions"]["category"]["labels"]  # still {name, rubric} objects
    assert built["category"]["option_keys"] == "show" and built["category"]["instructions"] == "Jaka to kategoria?"
    assert built["dept"]["criteria"] == ["it", "sales"] and "option_keys" not in built["dept"]
    cards.nth(0).locator('[data-f="labels"]').fill("bug: błąd aplikacji\nbilling: płatności\nother")
    assert page.evaluate("() => buildRequest().questions.category.labels") == [
        {"name": "bug", "rubric": "błąd aplikacji"},
        {"name": "billing", "rubric": "płatności"},
        {"name": "other"},
    ]


def test_no_automation_claim_where_the_certificate_does_not_hold(page, text_model):
    """A media answer (calibration fitted on text) or one with unvalidated calibration is never "Automatable"."""
    view(page, "playground")
    probe = """([model, calibration]) => {
      const m = statusCache.models.find(x => x.id === model);
      const saved = m.entry; m.entry = {...saved, certified: {"0.01": {choice: 0.5}, "0.05": {choice: 0.4}},
                                        temperature_per_prim: {choice: 1.2}};
      renderResults({answers: {q: {type: 'choice', choice: 'a', probabilities: {a: 0.99, b: 0.01}, confidence: 0.99,
                                   ...(calibration ? {calibration} : {})}}},
                    {model, state: 's', questions: {q: {type: 'choice', criteria: {a: 'A', b: 'B'}}}});
      m.entry = saved;
      return document.querySelector('#results .chips.safety').textContent;
    }"""
    for calibration in ("text", "unvalidated"):
        strip = page.evaluate(probe, [text_model["id"], calibration])
        assert "Automatable" not in strip and "Not certified for this answer" in strip
    probe = """([model, answer, warning]) => {
      const m=statusCache.models.find(x=>x.id===model), saved=m.entry;
      m.entry={...saved,certified:{"0.01":{choice:0.5},"0.05":{choice:0.4}},temperature_per_prim:{choice:1.2},
               ...(warning?{calibration_warning:warning}:{})};
      renderResults({answers:{q:{type:'choice',choice:'a',probabilities:{a:0.99,b:0.01},confidence:0.99,...answer}}},
        {model,state:'s',questions:{q:{type:'choice',criteria:{a:'A',b:'B'}}}});
      m.entry=saved; return document.querySelector('#results .chips.safety').textContent;
    }"""
    for answer, warning in (({"deferred": True}, None), ({"max_error": "0.01"}, None), ({}, "missing calibration")):
        strip = page.evaluate(probe, [text_model["id"], answer, warning])
        assert "Automatable" not in strip and "review" in strip


def test_string_state_is_preserved_until_the_state_field_is_edited(page):
    view(page, "playground")
    literal = '{"not": "json"}'
    page.evaluate("state => setRequest({state, questions: {}})", literal)
    assert page.evaluate("() => buildRequest().state") == literal
    page.evaluate("() => setRequest({state: {structured: true}, questions: {}})")
    assert page.evaluate("() => buildRequest().state") == {"structured": True}
    page.evaluate("state => setRequest({state, questions: {}})", literal)
    page.fill("#stateInput", '{"edited": true}')
    assert page.evaluate("() => buildRequest().state") == {"edited": True}


def test_question_set_insertion_preserves_request_and_sends(page, text_model):
    if not feature("presets"):
        pytest.skip("the Engine has no question sets")
    view(page, "playground")
    page.select_option("#playgroundModel", text_model["id"])
    request = {
        "state": "This is a billing complaint.",
        "questions": {"urgency": {"type": "noul", "instructions": "Is it urgent?"}},
        "facts": "auto",
        "lang": "en",
    }
    page.evaluate("r => setRequest(r)", request)
    page.locator("#questionSets summary").click()
    page.select_option("#questionSet", "triage")
    page.select_option("#questionSetLang", "en")
    page.fill("#questionSetError", "0.05")
    page.click("#insertQuestionSet")
    page.wait_for_function("() => document.querySelectorAll('.q-name').length === 4")
    for name in ("urgency_2", "category", "needs_human"):
        card = page.locator(".question").filter(has=page.locator(f'.q-name[value="{name}"]'))
        card.locator(".q-instructions-input").fill(f"Edited {name}?")
    built = page.evaluate("() => buildRequest()")
    for name in ("urgency_2", "category", "needs_human"):
        assert built["questions"][name]["max_error"] == 0.05
    assert built["state"] == request["state"] and built["facts"] == "auto" and built["lang"] == "en"
    assert built["questions"]["urgency"] == request["questions"]["urgency"]
    assert built["questions"]["urgency_2"]["max_error"] == 0.05
    open_request_settings(page)
    page.check("#editJsonToggle")
    page.click("#insertQuestionSet")
    page.wait_for_function(
        "() => Object.keys(JSON.parse(document.querySelector('#requestJson').value).questions).length === 7"
    )
    merged = json.loads(page.input_value("#requestJson"))
    assert merged["state"] == built["state"] and merged["facts"] == "auto" and merged["lang"] == "en"
    assert all(merged["questions"][key] == value for key, value in built["questions"].items())
    assert merged["questions"]["urgency_3"]["max_error"] == 0.05
    page.uncheck("#editJsonToggle")
    if os.environ.get("BASAL_E2E_QUESTION_SETS_SCREENSHOT"):
        page.locator("details.request-settings summary").click()
        if page.locator("#quickActionsRail").is_visible():
            page.locator("#toggleQuickActions").click()
        page.screenshot(path=os.environ["BASAL_E2E_QUESTION_SETS_SCREENSHOT"])
    with page.expect_response(lambda response: response.url.endswith("/api/decide"), timeout=WAIT) as decision:
        page.click("#sendButton")
    response = decision.value
    assert response.status == 200
    sent = response.request.post_data_json
    for name in ("urgency_2", "category", "needs_human"):
        assert sent["questions"][name]["max_error"] == 0.05
        assert sent["questions"][name]["instructions"] == f"Edited {name}?"
        assert isinstance(response.json()["answers"][name]["abstain"], bool)
    page.wait_for_selector("#results article.answer")
    sync_api.expect(page.locator("#decideError")).to_be_hidden()
    sync_api.expect(page.locator("#results article.answer")).to_have_count(7)


def test_question_set_controls_show_translated_unsupported_reason(page):
    page.route("**/api/question-sets", lambda route: route.fulfill(status=503, json={"detail": "unavailable"}))
    page.evaluate("() => localStorage.setItem('basal-ui.lang', 'pl')")
    page.reload()
    view(page, "playground")
    page.locator("#questionSets summary").click()
    sync_api.expect(page.locator("#questionSetHint")).to_have_text("Zestawy pytań są niedostępne w tym silniku.")
    for control in ("#questionSet", "#questionSetLang", "#questionSetError", "#insertQuestionSet"):
        sync_api.expect(page.locator(control)).to_be_disabled()


def test_edit_json_rebuilds_the_builder_and_keeps_invalid_json_open(page):
    view(page, "playground")
    open_request_settings(page)

    page.check("#editJsonToggle")
    page.fill("#requestJson", "{ invalid")
    page.click("#editJsonToggle")  # stays checked: the toggle refuses to leave invalid JSON
    sync_api.expect(page.locator("#editJsonToggle")).to_be_checked()
    sync_api.expect(page.locator("#editJsonArea")).to_be_visible()
    sync_api.expect(page.locator("#mediaError")).to_contain_text("Invalid request JSON")
    request = {
        "state": "builder from edited JSON",
        "questions": {"priority": {"type": "choice", "criteria": ["low", "high"]}},
        "facts": "auto",
        "lang": "pl",
    }
    page.fill("#requestJson", json.dumps(request))
    page.click("#generateRequestCode")
    sync_api.expect(page.locator("#copyRequestCode")).to_be_enabled()
    request["state"] = "changed after generating the API example"
    page.fill("#requestJson", json.dumps(request))
    sync_api.expect(page.locator("#copyRequestCode")).to_be_disabled()
    page.uncheck("#editJsonToggle")
    sync_api.expect(page.locator("#builder")).to_be_visible()
    assert page.evaluate("() => buildRequest()")["questions"] == request["questions"]
    assert page.evaluate("() => buildRequest().state") == request["state"]


@pytest.mark.parametrize("draft_key", ["", "lost"])
def test_the_builder_switches_types_and_edits_a_cost_matrix(page, draft_key):
    view(page, "playground")
    page.evaluate("() => setRequest({state: 'Paczka nie dotarła.', questions: {}})")
    page.evaluate("() => addQuestion()")
    card = page.locator(".question").first
    card.locator(".q-type").select_option("act")
    # Removing an option must not affect later outcomes restored from a language draft.
    card.locator(".choice-editor-add").click()
    card.locator(".choice-editor-key").fill("discarded")
    card.locator(".choice-editor-remove").click()
    for index, (key, description) in enumerate((("late", "opóźnienie"), ("lost", "zaginięcie"))):
        card.locator(".choice-editor-add").click()
        option = card.locator(".choice-editor-row").nth(index)
        option.locator(".choice-editor-key").fill(key)
        option.locator(".choice-editor-description").fill(description)
    card.locator('[data-cost-mode="matrix"]').click()
    card.locator(".add-action").click()
    row = card.locator(".cost-table tbody tr").last
    row.locator(".cost-action").fill("human")
    for cell in row.locator(".cost-cell").all():
        cell.fill("2")
    costs = page.evaluate("() => buildRequest().questions.question.costs")
    assert costs["human"] == {"late": 2, "lost": 2} and costs["defer"] == {"late": 1, "lost": 1}
    card.locator(".choice-editor-key").first.fill("delayed")
    costs = page.evaluate("() => buildRequest().questions.question.costs")
    assert costs["human"] == {"delayed": 2, "lost": 2}
    assert costs["defer"] == {"delayed": 1, "lost": 1}
    card.locator(".choice-editor-key").first.fill(draft_key)
    card.locator(".q-type").select_option("tool")
    sync_api.expect(card.locator(".q-type")).to_have_value("act")
    open_appearance_controls(page)
    page.click('[data-lang-choice="pl"]')
    sync_api.expect(page.locator("html")).to_have_attribute("lang", "pl")
    sync_api.expect(card.locator(".choice-editor-row")).to_have_count(2)
    card.locator(".choice-editor-key").first.fill("resumed")
    costs = page.evaluate("() => buildRequest().questions.question.costs")
    assert costs["human"] == {"resumed": 2, "lost": 2}
    assert costs["defer"] == {"resumed": 1, "lost": 1}
    forwarded = []
    page.on("request", lambda request: forwarded.append(request) if request.url.endswith("/api/decide") else None)
    row = card.locator(".cost-table tbody tr").last
    row.locator(".cost-cell").first.fill("")
    sync_api.expect(card.locator(".q-error")).to_be_visible()
    page.click("#sendButton")
    sync_api.expect(page.locator("#decideError")).to_be_visible()
    assert not forwarded
    card.locator(".q-type").select_option("tool")
    card.locator('[data-f="tools"]').fill("not json")
    page.click("#sendButton")
    sync_api.expect(page.locator("#decideError")).to_be_visible()
    assert not forwarded


def test_safety_strip_and_inspect_button_on_a_decision(page, ui, text_model):
    view(page, "playground")
    page.evaluate("r => setRequest(r)", CHOICE)
    page.click("#sendButton")
    strip = page.locator("#results .chips.safety")
    sync_api.expect(strip.first).to_contain_text(
        re.compile("Automatable|Below the certified|No certificate|uncalibrated|calibrated")
    )
    sync_api.expect(page.locator("#inspectDecision")).to_be_visible()
    if "context" in (ui.model(text_model["id"])["entry"] or {}):  # the meter needs the engine's context policy
        sync_api.expect(page.locator("#results")).to_contain_text("Longest prompt")


def test_the_load_options_dialog_lists_the_modes(page, text_model):
    manager_tab(page, "library")  # the loaded model's restart options
    page.click(f'#loadedModels .options-model[data-id="{text_model["id"]}"]')
    dialog = page.locator("#loadOptions")
    sync_api.expect(dialog).to_be_visible()
    sync_api.expect(page.locator("#optionsApply")).to_have_text("Restart model")
    sync_api.expect(page.locator("#optionsSetupNote")).to_be_hidden()
    sync_api.expect(dialog.locator(f'input[name="optMode"][value="{text_model["mode"]}"]')).to_be_checked()
    assert dialog.locator('input[name="optMode"]').count() == len(MODE_ORDER)  # every basal-serve mode, int8 included
    assert dialog.locator('input[name="optMode"][disabled]').count() >= 1
    sync_api.expect(dialog.locator("#optExperimentalNote")).not_to_be_empty()
    assert dialog.locator("#opt-soam option").all_text_contents() == ["auto", "on", "off"]
    assert dialog.locator("#opt-long_lane option").all_text_contents() in (
        ["off", "on"],
        ["on", "off"],
        ["auto", "on", "off"],
    )

    for key, modes in (("gemma_attn", "fast"), ("eager_attn", "eager"), ("merge", "fast"), ("ple_offload", "eager")):
        field = dialog.locator(f'[data-opt="{key}"]')  # each switch shows for the backend that reads it
        assert modes in field.get_attribute("data-modes").split() and (
            "eager" in field.get_attribute("data-modes").split()
        ) == (modes == "eager")
        if text_model["mode"] not in field.get_attribute("data-modes").split():
            sync_api.expect(field).to_be_hidden()
    page.click("#optionsCancel")
    sync_api.expect(dialog).to_be_hidden()


def test_models_set_up_without_loading_and_the_model_manager_loads(page, ui, text_model):
    view(page, "manager")  # the fixture loaded the model: its row on disk offers Unload
    row = page.locator("#diskModels .disk-row", has=page.locator(f'[data-id="{text_model["id"]}"]'))
    sync_api.expect(row.locator(".unload-model")).to_be_visible()
    view(page, "models")
    page.click("#allModelsTab")
    loads = []
    page.route("**/api/load", lambda route: (loads.append(1), route.fulfill(status=500, body="loaded")))
    page.click(f'#modelsTable .options-model[data-action="save"][data-id="{text_model["id"]}"]')
    sync_api.expect(page.locator("#optionsApply")).to_have_text("Save")
    sync_api.expect(page.locator("#optionsSetupNote")).to_be_visible()
    sync_api.expect(page.locator("#optionsSetupNote")).to_contain_text("Media loads choose their mode")
    sync_api.expect(page.locator("#optionsRemember")).to_be_hidden()
    page.fill("#opt-revision", "main")
    page.click("#optionsApply")
    sync_api.expect(page.locator("#loadOptions")).to_be_hidden()
    try:
        saved = ui.get("/api/models/options", params={"id": text_model["id"]})
        assert saved["saved"] and saved["options"]["revision"] == "main" and not loads
    finally:
        ui.put("/api/models/options", {"id": text_model["id"], "options": {}})


def test_models_tabs_and_manager_loaded_section(page, text_model):
    manager_tab(page, "library")
    sync_api.expect(page.locator("#loadedModels")).to_contain_text(text_model["id"])
    for tab in MANAGER_TABS:
        manager_tab(page, tab)
    view(page, "models")
    assert page.locator('#models [role="tab"]').all_text_contents() == ["Suggested", "All models"]
    sync_api.expect(page.locator("#suggestedTab")).to_have_attribute("aria-selected", "true")
    page.evaluate("localStorage.setItem('basal-ui.tab', 'loaded')")
    page.reload()
    page.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache && modelData.length > 0")
    view(page, "models")
    sync_api.expect(page.locator("#suggestedTab")).to_have_attribute("aria-selected", "true")


def test_batch_view_runs_a_file_and_lists_the_answers(page, text_model, tmp_path):
    view(page, "batch")
    page.select_option("#batchModel", text_model["id"])
    page.fill("#batchInput", str(EXAMPLES / "questions.jsonl"))
    page.fill("#batchOutput", str(tmp_path / "answers.jsonl"))
    page.fill("#batchConcurrency", "4")
    page.click("#runBatch")
    sync_api.expect(page.locator("#downloadBatch")).to_be_visible()
    sync_api.expect(page.locator("#batchRows tbody tr")).to_have_count(20)
    sync_api.expect(page.locator("#batchSummary")).to_contain_text("20 items")


@pytest.mark.parametrize("start_action", ["run", "restart"])
@pytest.mark.parametrize("new_phase", ["running", "done"])
def test_batch_discards_rows_from_an_older_result_load(page, ui, text_model, start_action, new_phase):
    """Controlled browser race: delayed rows from a prior result must not repopulate or duplicate rows."""
    view(page, "batch")
    status = ui.get("/api/status")
    state = {"status": status}

    def batch_job(label, phase, started):
        return {
            "kind": "batch",
            "model": text_model["id"],
            "label": label,
            "phase": phase,
            "done": 20 if phase == "done" else 0,
            "total": 20,
            "error": None,
            "running": phase == "running",
            "started": started,
            "finished": started + 1 if phase == "done" else None,
            "result": {
                "input": f"/synthetic/{label}.jsonl",
                "output": f"/synthetic/{label}-answers.jsonl",
                "model": text_model["id"],
                "items": 20,
                "errors": 0,
                "seconds": 1,
                "items_per_s": 20,
                "server_latency_p50_ms": 1,
            },
        }

    state["status"]["jobs"]["batch"] = batch_job("old", "done", 1)
    page.route("**/api/status", lambda route: route.fulfill(json=state["status"]))

    new_rows = [{"id": i, "option": "answer", "prediction": "q", "confidence": 1, "latency_ms": 1} for i in range(20)]
    old_rows = [{**row, "id": row["id"] + 100} for row in new_rows]
    old_request = []

    row_requests = 0

    def batch_rows(route):
        nonlocal row_requests
        row_requests += 1
        if row_requests == 1:
            old_request.append(route)
        else:
            route.fulfill(json={"rows": new_rows, "total": len(new_rows)})

    page.route("**/api/batch/rows**", batch_rows)
    with page.expect_request("**/api/batch/rows?offset=0&limit=100"):
        page.reload()
    view(page, "batch")
    assert len(old_request) == 1

    def start_batch(route):
        state["status"]["jobs"]["batch"] = batch_job("new", new_phase, 3)
        route.fulfill(status=202, json={})

    page.route("**/api/batch", start_batch)
    if start_action == "run":
        page.select_option("#batchModel", text_model["id"])
        page.fill("#batchInput", "/synthetic/new.jsonl")
        page.click("#runBatch")
    else:
        partial = batch_job("partial", "stopped_resumable", 2)
        partial["result"] = {
            "id": text_model["id"],
            "input": "/synthetic/new.jsonl",
            "output": "/synthetic/new-answers.jsonl",
            "concurrency": 4,
        }
        state["status"]["jobs"]["batch"] = partial
        page.locator("#restartStoppedBatch").wait_for(state="visible")
        page.click("#restartStoppedBatch")
        sync_api.expect(page.locator("#confirmDialog")).to_be_visible()
        page.click("#confirmAccept")
    if new_phase == "done":
        page.wait_for_function(
            "() => document.querySelector('#batchSummary').textContent.includes('/synthetic/new-answers.jsonl') "
            "&& document.querySelectorAll('#batchRows tbody tr').length === 20"
        )
    else:
        page.wait_for_function("() => statusCache?.jobs?.batch?.running === true")

    with page.expect_response(lambda response: "/api/batch/rows?offset=0&limit=100" in response.url) as old_response:
        old_request[0].fulfill(json={"rows": old_rows, "total": len(old_rows)})
    old_response.value.finished()
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    sync_api.expect(page.locator("#batchRows tbody tr")).to_have_count(20 if new_phase == "done" else 0)


# the language buttons reload the page: until the new page's scripts run, LANG and statusCache do not exist
SWITCHED = """lang => typeof LANG !== 'undefined' && typeof statusCache !== 'undefined' && LANG === lang
  && !sessionStorage.getItem('basal-ui.language-draft') && statusCache && modelData.length > 0"""


def test_playground_builder_draft_survives_language_changes_once(page, text_model):
    view(page, "playground")
    request = {
        "model": text_model["id"],
        "state": "Review this order",
        "facts": "auto",
        "lang": "en",
        "questions": {
            "decision": {"type": "choice", "instructions": "What next?", "criteria": {"buy": "Buy", "wait": "Wait"}},
            "risk": {"type": "noul", "instructions": "Is it risky?"},
        },
        "media": [{"type": "image", "data": "aGVsbG8="}],
    }
    page.evaluate("r => setRequest(r)", request)
    open_appearance_controls(page)

    page.locator('[data-lang-choice="pl"]').click()
    page.wait_for_function(SWITCHED, arg="pl")
    assert page.evaluate(
        "() => [selectedModel, $('#stateInput').value, $('#factsToggle').checked, $('#langSelect').value]"
    ) == [text_model["id"], "Review this order", True, "en"]
    assert page.evaluate(
        "() => JSON.parse(buildRequest().questions.decision.criteria ? JSON.stringify(buildRequest().questions.decision.criteria) : '{}')"
    ) == {"buy": "Buy", "wait": "Wait"}
    assert page.evaluate("() => selectedMedia.length") == 0
    sync_api.expect(page.locator("#mediaError")).to_contain_text("dołącz media ponownie")
    open_appearance_controls(page)

    page.locator('[data-lang-choice="en"]').click()
    page.wait_for_function(SWITCHED, arg="en")
    assert page.evaluate(
        "() => [selectedModel, $('#stateInput').value, $('#factsToggle').checked, $('#langSelect').value]"
    ) == [text_model["id"], "Review this order", True, "en"]
    assert page.evaluate("() => buildRequest().questions.decision.criteria") == {"buy": "Buy", "wait": "Wait"}
    assert page.evaluate("() => Object.keys(buildRequest().questions)") == ["decision", "risk"]
    assert page.evaluate("() => selectedMedia.length") == 0
    page.reload()
    page.wait_for_function("() => statusCache && modelData.length > 0")
    sync_api.expect(page.locator("#stateInput")).to_have_value("")


def test_playground_edit_json_draft_keeps_invalid_text(page):
    view(page, "playground")
    open_request_settings(page)

    page.check("#editJsonToggle")
    text = '{"state": "unfinished", "questions": ['
    page.fill("#requestJson", text)
    open_appearance_controls(page)

    page.locator('[data-lang-choice="pl"]').click()
    page.wait_for_function(SWITCHED, arg="pl")
    sync_api.expect(page.locator("#requestJson")).to_have_value(text)
    assert page.locator("#editJsonToggle").is_checked()
    page.reload()
    page.wait_for_function("() => statusCache && modelData.length > 0")
    assert not page.locator("#editJsonToggle").is_checked()
    assert "unfinished" not in page.locator("#requestJson").input_value()
    sync_api.expect(page.locator("#builder")).to_be_visible()


@pytest.mark.parametrize("draft_case", ["blank-name", "duplicate-names", "invalid-tools", "invalid-schema"])
def test_playground_incomplete_builder_draft_survives_language_switch_once(page, draft_case):
    view(page, "playground")
    if draft_case == "blank-name":
        page.evaluate(
            "() => { $('#questions').innerHTML = ''; addQuestion('first', {type:'choice', criteria:{yes:'Yes'}}); $('.q-name').value = ''; }"
        )
    elif draft_case == "duplicate-names":
        page.evaluate(
            "() => { $('#questions').innerHTML = ''; addQuestion('same', {type:'choice', criteria:{yes:'Yes'}}); addQuestion('same', {type:'noul'}); }"
        )
    elif draft_case == "invalid-tools":
        page.evaluate(
            "() => { $('#questions').innerHTML = ''; addQuestion('tools', {type:'tool', tools:[{name:'lookup'}]}); }"
        )
        page.fill('.question [data-f="tools"]', '{"unfinished":')
    else:
        page.evaluate(
            "() => { $('#questions').innerHTML = ''; addQuestion('schema', {type:'extract', schema:{type:'object', properties:{}}}); }"
        )
        page.fill('.question [data-f="schema"]', '{"unfinished":')

    open_appearance_controls(page)

    page.locator('[data-lang-choice="pl"]').click()
    page.wait_for_function(SWITCHED, arg="pl")
    if draft_case == "blank-name":
        sync_api.expect(page.locator(".question .q-name")).to_have_value("")
    elif draft_case == "duplicate-names":
        assert page.locator(".question .q-name").evaluate_all("(els) => els.map(el => el.value)") == ["same", "same"]
    elif draft_case == "invalid-tools":
        sync_api.expect(page.locator('.question [data-f="tools"]')).to_have_value('{"unfinished":')
    else:
        sync_api.expect(page.locator('.question [data-f="schema"]')).to_have_value('{"unfinished":')

    page.reload()
    page.wait_for_function("() => statusCache && modelData.length > 0")
    sync_api.expect(page.locator("#stateInput")).to_have_value("")
    assert page.locator(".question .q-name").evaluate_all("(els) => els.map(el => el.value)") == ["question"]
    assert not page.locator("#mediaError").is_visible()


def test_playground_language_draft_preserves_blank_act_matrix_rows(page):
    view(page, "playground")
    page.evaluate(
        "() => { $('#questions').innerHTML = ''; addQuestion('decision', {type:'act', criteria:{buy:'Buy', wait:'Wait'}, costs:{wrong:10}}); }"
    )
    page.locator('.question [data-cost-mode="matrix"]').click()
    page.locator(".question .cost-action").nth(0).fill("")
    page.locator(".question .cost-action").nth(1).fill("custom")
    page.locator(".question tbody tr").nth(1).locator(".cost-cell").nth(0).fill("17")
    page.locator(".question tbody tr").nth(1).locator(".cost-cell").nth(1).fill("23")

    open_appearance_controls(page)
    page.locator('[data-lang-choice="pl"]').click()
    page.wait_for_function(SWITCHED, arg="pl")
    assert page.locator(".question .cost-action").evaluate_all("(els) => els.map(el => el.value)") == ["", "custom"]
    assert page.locator(".question tbody tr").evaluate_all(
        "(rows) => rows.map(row => [...row.querySelectorAll('.cost-cell')].map(cell => cell.value))"
    ) == [["0", "10"], ["17", "23"]]


def test_history_and_logs_views(page, ui, text_model):
    ui.decide(text_model["id"], CHOICE)
    view(page, "history")
    rows = page.locator("#historyTable tr.history-row")
    sync_api.expect(rows.first).to_be_visible()
    rows.first.click()
    sync_api.expect(page.locator("#historyTable .history-detail .history-request")).to_contain_text('"questions"')
    view(page, "logs")
    sync_api.expect(page.locator("#logSources")).to_contain_text(text_model["id"].split("/")[-1])


def test_inspect_view_embeds_basal_viz_and_explains_a_playground_decision(page, ui, bf16_model):
    view(page, "inspect")
    page.select_option("#inspectModel", bf16_model["id"])
    page.click("#startInspect")
    frame_el = page.locator("#vizFrame")
    sync_api.expect(frame_el).to_be_visible(timeout=600_000)
    frame = page.frame_locator("#vizFrame")
    sync_api.expect(frame.locator("#modelchip")).to_contain_text(bf16_model["id"])
    view(page, "playground")
    request = {**CHOICE, "state": "Umowa podpisana 3 marca 2025.", "facts": "auto", "lang": "pl"}
    page.evaluate("r => setRequest(r)", request)
    page.click("#sendButton")
    page.click("#inspectDecision")
    sync_api.expect(page.locator("#pageTitle")).to_have_text("Inspect")
    sync_api.expect(frame.locator("#out .result").first).to_be_visible()
    sync_api.expect(frame.locator("#out")).to_contain_text("Do którego działu")
    sync_api.expect(frame.locator("#out .result").first).to_contain_text("Polish prompt")
    sync_api.expect(frame.locator("#out .result .prompt")).to_contain_text("Fakty pomocnicze")
    notice = page.locator("#inspectNotice")
    sync_api.expect(notice).to_be_visible()
    if page.input_value("#playgroundModel") != bf16_model["id"]:  # the served decision came from other weights
        sync_api.expect(notice).to_contain_text("weights: served")
    page.click("#stopInspect")
    sync_api.expect(frame_el).to_be_hidden()
    assert ui.get("/api/inspect")["state"] == "idle"


def test_the_inspect_handoff_names_every_difference_and_refuses_what_it_cannot_explain(page, text_model):
    """inspectHandoff on a served model whose engine, option orders and temperatures differ from the inspector's."""
    probe = """([model, request]) => {
      const saved = statusCache, served = statusCache.models.find(x => x.id === model);
      statusCache = {...saved, inspect: {model, state: 'ready', mode: 'eager', device: 'mps', orders: 1,
                                         temperatures: {choice: 9}},
                     models: [{...served, mode: 'mlx', options: {think: true},
                               entry: {...served.entry, orders: 2, temperature_per_prim: {choice: 1.2}}}]};
      try { return inspectHandoff({model, ...request}); } finally { statusCache = saved; }
    }"""
    mixed = {
        "state": "s",
        "think": "auto",
        "early_exit": "0.99",
        "facts": "auto",
        "questions": {
            "dept": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
            "intent": {"type": "classify", "labels": {"x": "X", "y": "Y"}},
        },
    }
    handoff = page.evaluate(probe, [text_model["id"], mixed])
    assert list(handoff["body"]["questions"]) == ["dept"] and handoff["body"]["facts"] == "auto"
    assert not {"model", "think", "early_exit"} & set(handoff["body"])
    notes = " | ".join(handoff["notes"])
    for part in (
        "intent: task questions are left out",
        "engine: served mlx, explained eager on mps",
        "option orders: served 2, explained 1",
        "calibration: the served temperatures differ",
        "thinking: explained without the reasoning",
        "early exit 0.99",
    ):
        assert part in notes, notes
    assert (
        "remove the media to inspect this request"
        in page.evaluate(probe, [text_model["id"], {**mixed, "media": [{"type": "image"}]}])["blocked"]
    )
    only_tasks = {"state": "s", "questions": {"intent": mixed["questions"]["intent"]}}
    assert "only task questions" in page.evaluate(probe, [text_model["id"], only_tasks])["blocked"]
    other = page.evaluate(
        """([model, request]) => {
      const saved = statusCache; statusCache = {...saved, inspect: {model: 'Remek/basal-1.0-max', state: 'ready'}};
      try { return inspectHandoff({model, ...request}); } finally { statusCache = saved; }
    }""",
        [text_model["id"], mixed],
    )
    assert "the inspector runs Remek/basal-1.0-max" in other["blocked"]


def test_the_tool_builder_sets_the_selection_of_several_tools(page):
    view(page, "playground")
    tools = [{"name": "refund", "description": "zwrot"}, {"name": "track", "description": "śledzenie"}]
    request = {
        "state": "Chcę zwrotu i numeru przesyłki.",
        "questions": {
            "next": {
                "type": "tool",
                "tools": tools,
                "multi": True,
                "objective": "f1",
                "min": 1,
                "max": 2,
                "exclusive": ["refund"],
                "fallback": "track",
                "fallback_threshold": 0.3,
            }
        },
    }
    page.evaluate("r => setRequest(r)", request)
    assert page.evaluate("() => buildRequest().questions") == request["questions"]
    card = page.locator(".question").first
    sync_api.expect(card.locator(".multi-tool-only")).to_be_visible()
    card.locator('[data-f="max"]').fill("1")
    card.locator('[data-f="objective"]').select_option("threshold")
    card.locator('[data-f="threshold"]').fill("0.6")
    built = page.evaluate("() => buildRequest().questions.next")
    assert built["max"] == 1 and built["threshold"] == 0.6 and "objective" not in built
    assert built["exclusive"] == ["refund"] and built["fallback"] == "track"
    card.locator('[data-f="multi"]').uncheck()
    sync_api.expect(card.locator(".multi-tool-only")).to_be_hidden()
    built = page.evaluate("() => buildRequest().questions.next")
    assert not {"multi", "min", "max", "exclusive", "fallback", "threshold"} & set(built)


def test_the_calibration_view_imports_a_file_fitted_elsewhere(page, ui, text_model, tmp_path):
    shipped = ui.get("/api/calibrations", params={"id": text_model["id"]})["shipped"]["file"]
    manager_tab(page, "calibration")
    page.select_option("#calibrationModel", text_model["id"])
    page.fill("#calibrationImportPath", shipped)
    sync_api.expect(page.locator("#calibrationFiles table")).to_be_visible()
    before = page.locator("#calibrationFiles .chip", has_text="imported").count()
    page.click("#importCalibration")
    sync_api.expect(page.locator("#calibrationImportPath")).to_have_value("")  # done: the field is cleared
    sync_api.expect(page.locator("#calibrationFiles .chip", has_text="imported")).to_have_count(before + 1)
    row = page.locator("#calibrationFiles tbody tr", has=page.locator(".chip", has_text="imported")).first
    sync_api.expect(row.locator("td").nth(4)).to_contain_text("5%")  # the shipped file's certified thresholds
    page.fill("#calibrationImportPath", str(tmp_path / "none.json"))
    page.click("#importCalibration")
    sync_api.expect(page.locator(".toast.error").last).to_contain_text("cannot read")


def test_theme_toggle_persists_and_sets_the_document_theme(page):
    appearance = page.locator(".appearance-controls")
    if not appearance.locator('[data-theme-choice="dark"]').is_visible():
        appearance.locator("summary").click()
    appearance.locator('[data-theme-choice="dark"]').click()
    assert page.evaluate("() => [document.documentElement.dataset.theme, localStorage.getItem('basal-ui.theme')]") == [
        "dark",
        "dark",
    ]


def test_theme_choices_and_menu_escape_priority(browser, ui):
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    page = context.new_page()
    try:
        page.goto(ui.url + "/")
        page.wait_for_function("() => typeof applyTheme === 'function'")
        page.locator("#openSettings").click()
        page.locator("#settings-tab-appearance").click()
        settings_dark = page.locator('#settings-appearance [data-theme-choice="dark"]')
        settings_dark.focus()
        page.keyboard.press("Enter")
        assert page.evaluate(
            "() => [document.documentElement.dataset.theme, localStorage.getItem('basal-ui.theme')]"
        ) == [
            "dark",
            "dark",
        ]
        assert settings_dark.evaluate("el => document.activeElement === el")
        assert not page.locator(".appearance-controls details").evaluate("el => el.open")

        header = page.locator(".appearance-controls")
        summary = header.locator("summary")
        summary.click()
        header.locator('[data-theme-choice="light"]').click()
        assert page.evaluate(
            "() => [document.documentElement.dataset.theme, localStorage.getItem('basal-ui.theme')]"
        ) == [
            "light",
            "light",
        ]
        assert summary.evaluate("el => !el.parentElement.open && document.activeElement === el")

        tools = page.locator(".nav-tools")
        tools_summary = tools.locator("summary")
        tools_summary.click()
        page.keyboard.press("?")
        sync_api.expect(page.locator("#shortcutsDialog")).to_be_visible()
        page.keyboard.press("Escape")
        sync_api.expect(page.locator("#shortcutsDialog")).to_be_hidden()
        assert tools.evaluate("el => el.open")
        page.keyboard.press("Escape")
        assert tools.evaluate("el => !el.open && document.activeElement === el.querySelector('summary')")

        tools_summary.click()
        tools.locator(".header-menu-panel button").first.focus()
        page.keyboard.press("Escape")
        assert tools.evaluate("el => !el.open && document.activeElement === el.querySelector('summary')")

        tools_summary.click()
        first_action = tools.locator(".header-menu-panel button").first
        first_action.evaluate(
            """el => {
              el.addEventListener('keydown', event => event.preventDefault(), {once: true});
              el.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}));
            }"""
        )
        assert tools.evaluate("el => el.open")
        page.keyboard.press("Escape")
        assert tools.evaluate("el => !el.open && document.activeElement === el.querySelector('summary')")
    finally:
        context.close()


def test_control_enter_sends_a_playground_decision(page):
    view(page, "playground")
    page.evaluate("""() => {
      api = async (path, options) => {
        window.sentDecision = path === '/api/decide' && options.method === 'POST';
        return {answers: {q: {type: 'choice', choice: 'yes'}}, usage: {}};
      };
      $('#editJsonToggle').checked = true;
      $('#requestJson').value = JSON.stringify({state: 'state', questions: {q: {type: 'choice', criteria: ['yes']}}});
    }""")
    page.locator("body").click(position={"x": 5, "y": 5})
    page.keyboard.press("Control+Enter")
    page.wait_for_function("() => window.sentDecision === true")


def test_question_mark_opens_shortcut_help(page):
    page.locator("body").click(position={"x": 5, "y": 5})
    page.keyboard.press("?")
    sync_api.expect(page.locator("#shortcutsDialog")).to_be_visible()
    sync_api.expect(page.locator("#shortcutsDialog")).to_contain_text("Ctrl/⌘ + Enter")


def test_alt_digit_opens_the_nth_page_by_key_code(page):
    page.locator("body").click(position={"x": 5, "y": 5})
    page.keyboard.press("Alt+2")
    sync_api.expect(page.locator("#pageTitle")).to_have_text("Models")
    # macOS Option+3 types "£" / "#": the key changes with the layout, the code does not
    page.evaluate("""() => document.body.dispatchEvent(new KeyboardEvent('keydown',
      {key: '£', code: 'Digit3', altKey: true, bubbles: true}))""")
    sync_api.expect(page.locator("#pageTitle")).to_have_text("Model manager")


CENTRED = """sel => {  // where an open modal dialog sits in the viewport
  const d = document.querySelector(sel), r = d.getBoundingClientRect();
  return {open: d.open, shown: r.width > 0 && r.height > 0,
          inside: r.left >= 0 && r.top >= 0 && r.right <= innerWidth + 0.5 && r.bottom <= innerHeight + 0.5,
          dx: Math.round((r.left + r.right) / 2 - innerWidth / 2), dy: Math.round((r.top + r.bottom) / 2 - innerHeight / 2)};
}"""
DIALOGS = {  # every modal of basal-ui and how it opens (without waiting on the user)
    "#confirmDialog": "() => { void confirmDialog({title: 'Delete?', description: 'x', confirmLabel: 'Delete'}); }",
    "#modelCardDialog": "id => openModelCard(id)",
    "#loadOptions": "id => openLoadOptions(id, false, 'save')",
    "#shortcutsDialog": "() => $('#shortcutsDialog').showModal()",
    "#presetNameDialog": "() => $('#presetNameDialog').showModal()",
    "#reportDialog": "() => { $('#reportText').textContent = 'report'; $('#reportDialog').showModal(); }",
    "#backendTestDialog": "() => $('#backendTestDialog').showModal()",
    "#mediaLightbox": "() => $('#mediaLightbox').showModal()",
}


@pytest.mark.parametrize("size", [(1440, 900), (390, 844)], ids=["desktop", "phone"])
def test_every_modal_opens_centred_in_the_viewport_from_any_view(page, text_model, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    view(page, "overview")  # the calibration report lives in Model manager: it must show from any view
    for selector, open_it in DIALOGS.items():
        page.evaluate(open_it, text_model["id"])
        page.wait_for_function("s => document.querySelector(s).open", arg=selector)
        page.wait_for_timeout(250)  # the model card and load options fade in
        assert page.evaluate(CENTRED, selector) == {"open": True, "shown": True, "inside": True, "dx": 0, "dy": 0}, (
            selector
        )
        page.evaluate("s => document.querySelector(s).close()", selector)


DIALOG_LAYOUT = """([dialog, body, header, footer]) => {
  const d = document.querySelector(dialog), b = document.querySelector(body), r = d.getBoundingClientRect();
  const top = document.querySelector(header).getBoundingClientRect(), bottom = document.querySelector(footer).getBoundingClientRect();
  const before = [top.top, bottom.bottom]; b.scrollTop = b.scrollHeight;
  const after = [document.querySelector(header).getBoundingClientRect().top, document.querySelector(footer).getBoundingClientRect().bottom];
  return {inViewport: r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth,
          centred: Math.abs((r.left + r.right) / 2 - innerWidth / 2) < 2, dialogScrolls: d.scrollHeight > d.clientHeight + 1,
          bodyScrolls: b.scrollHeight > b.clientHeight && b.scrollTop > 0, fixedEnds: before.every((v, i) => Math.abs(v - after[i]) < 1),
          footerShown: bottom.bottom <= innerHeight};
}"""


@pytest.mark.parametrize("size", [(1440, 900), (390, 844)], ids=["desktop", "phone"])
def test_options_dialog_keeps_its_header_and_actions_while_the_options_scroll(page, text_model, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.evaluate("id => openLoadOptions(id, false, 'save')", text_model["id"])
    sync_api.expect(page.locator("#loadOptions")).to_be_visible()
    page.evaluate(
        "() => document.querySelectorAll('#optionsForm details').forEach(d => { d.open = true; })"
    )  # all expanded
    page.wait_for_timeout(500)  # Basecoat animates a <details> opening
    layout = page.evaluate(
        DIALOG_LAYOUT, ["#loadOptions", "#optionsForm", "#loadOptions > h3", "#loadOptions .dialog-actions"]
    )
    assert layout == {
        "inViewport": True,
        "centred": True,
        "dialogScrolls": False,
        "bodyScrolls": True,
        "fixedEnds": True,
        "footerShown": True,
    }
    switches = [s.bounding_box() for s in page.locator("#optionsForm input[type=checkbox]:visible").all()]
    assert switches and all(s["height"] < 32 for s in switches)  # the compact field sizing leaves the switches alone
    page.click("#optionsCancel")
    page.evaluate("id => openLoadOptions(id, false, 'save')", text_model["id"])
    assert page.evaluate("() => $('#optionsForm').scrollTop") == 0  # a reopened dialog starts at the top


def test_model_card_keeps_its_header_while_the_card_scrolls(page, text_model):
    page.set_viewport_size({"width": 1440, "height": 700})
    page.evaluate("id => openModelCard(id)", text_model["id"])
    sync_api.expect(page.locator("#modelCardDialog")).to_be_visible()
    page.evaluate("() => document.querySelectorAll('#modelCardBody details').forEach(d => { d.open = true; })")
    page.wait_for_timeout(500)  # Basecoat animates a <details> opening
    layout = page.evaluate(
        DIALOG_LAYOUT, ["#modelCardDialog", "#modelCardBody", ".model-card-head", ".model-card-head"]
    )
    assert layout["inViewport"] and layout["centred"] and not layout["dialogScrolls"]
    assert layout["bodyScrolls"] and layout["fixedEnds"]
    title = page.locator("#modelCardTitle").inner_text()
    assert title.count("·") == 2 and title.split(" · ")[0] == text_model["family"]  # family · tier · format, once
    facts = page.locator(".model-card-facts dt").all_inner_texts()
    assert not {"Family", "Tier", "Port"} & set(facts)


OPEN_SECTIONS = "() => [...document.querySelectorAll('#optionsForm details.option-section')].filter(d => d.open).map(d => d.dataset.section)"


def test_options_sections_collapse_open_on_changes_and_remember_the_users_choice(page, text_model):
    page.evaluate("id => openLoadOptions(id, false, 'save')", text_model["id"])
    sync_api.expect(page.locator("#loadOptions")).to_be_visible()
    sections = page.evaluate(
        "() => [...document.querySelectorAll('#optionsForm details.option-section')].map(d => d.dataset.section)"
    )
    assert len(sections) >= 6 and "Batching" in sections
    assert page.evaluate(OPEN_SECTIONS) == ["Engine"]  # defaults: only the engine is open
    batch = page.locator('#optionsForm details[data-section="Batching"]')
    sync_api.expect(batch.locator("#opt-max_batch")).to_be_hidden()
    # a saved non-default value opens its section
    page.evaluate("() => renderOptionsForm({...optionsState.data.defaults, max_batch: 8})")
    assert page.evaluate(OPEN_SECTIONS) == ["Engine", "Batching"]
    # a collapsed section still saves what it holds
    page.evaluate("() => { $('#opt-max_batch').value = '12'; }")
    batch.locator("summary").click()  # collapse it
    sync_api.expect(batch.locator("#opt-max_batch")).to_be_hidden()
    assert page.evaluate("() => collectOptions().max_batch") == 12
    # the user's toggles are kept for the next dialog (also for another model), the defaults are not
    page.locator('#optionsForm details[data-section="Engine"] > summary').click()
    page.locator('#optionsForm details[data-section="Caching"] > summary').press("Enter")
    page.click("#optionsCancel")
    page.evaluate("id => openLoadOptions(id, false, 'save')", text_model["id"])
    assert page.evaluate(OPEN_SECTIONS) == ["Caching"]
    page.click("#optionsCancel")


def test_model_card_long_blocks_start_collapsed(page, text_model):
    page.evaluate("id => openModelCard(id)", text_model["id"])
    sync_api.expect(page.locator("#modelCardDialog")).to_be_visible()
    blocks = page.locator("#modelCardBody details")
    assert blocks.count() >= 1
    assert page.evaluate("() => [...document.querySelectorAll('#modelCardBody details')].every(d => !d.open)")
    sync_api.expect(blocks.first.locator("pre")).to_be_hidden()
    blocks.first.locator("summary").click()
    sync_api.expect(blocks.first.locator("pre")).to_be_visible()
    sync_api.expect(page.locator("#modelCardBody .model-card-facts")).to_be_visible()  # the facts stay in view


def test_model_card_dialog_renders_api_card_data(page):
    page.evaluate("""() => {
      api = async () => ({
        id: 'community/model', repo: 'community/model', url: 'https://huggingface.co/community/model',
        label: 'Model label', author: 'community', community: true, base_repo: 'base/model',
        family: 'basal-2.0', tier: 'mini', port: 'MLX', size_bytes: 1000, media: [],
        downloaded: true, revisions: ['abc'], local_dir: '/models/model', basal_json: {prompt_format: 'chat'},
        shipped_calibration: {thresholds: {'0.01': {choice: 0.9}}},
        assessment: {mode: 'mlx', runnable: true, fit: 'fits', fit_now: 'fits', est_memory_bytes: 2000},
        loaded: null, readme: 'A model README.'
      });
      openModelCard('community/model');
    }""")
    sync_api.expect(page.locator("#modelCardDialog")).to_contain_text("Model label")
    sync_api.expect(page.locator("#modelCardDialog")).to_contain_text("base/model")
    sync_api.expect(page.locator("#modelCardDialog")).to_contain_text("A model README.")


def test_result_views_drop_descriptions_that_only_repeat_the_key(page):
    criteria = {"88412": "88412", "4": "[4] Payment status", "7": "[7]", "9": "[9]x", "none": "Nie podano numeru"}
    page.evaluate(
        """c => renderResults({answers: {q: {type: 'choice', choice: '4', confidence: 0.6,
      probabilities: {'4': 0.6, '88412': 0.2, '7': 0.1, '9': 0.05, none: 0.05}}}},
      {questions: {q: {type: 'choice', criteria: c}}})""",
        criteria,
    )
    sync_api.expect(page.locator("#results .answer .headline")).to_have_text("4 · Payment status")
    bars = page.locator("#results .prob > span").all_inner_texts()
    assert bars == ["4 · Payment status", "88412", "7", "9 · [9]x", "none · Nie podano numeru"]
    assert "4 · [4]" not in page.locator("#results").inner_text()


ANSWERING = """([model, batch]) => {  // the status of this basal-ui with requests and a batch in flight (no polling)
  const s = structuredClone(statusCache), m = s.models.find(x => x.id === model);
  m.inflight = [{source: 'playground', seconds: 2.4}, {source: 'api', seconds: 0.3}];
  m.health = {reachable: true, running: 2, queued: 1};
  s.jobs = batch ? {batch: {kind: 'batch', running: true, model, phase: 'running', phase_code: 'phase_running',
                            phase_params: {}, done: 3, total: 10}} : {};
  renderStatus(s); clearTimeout(pollTimer);
}"""


def test_manager_library_shows_inference_in_flight_and_idle_otherwise(page, text_model):
    manager_tab(page, "library")
    sync_api.expect(page.locator("#inferenceNow")).to_be_visible()
    rows = page.locator("#inferenceNow .inference-row")
    sync_api.expect(rows).to_have_count(1)
    sync_api.expect(rows.first).to_contain_text("Idle")
    assert page.locator("#inferenceNow .status-dot.active").count() == 0
    page.evaluate(ANSWERING, [text_model["id"], True])
    sync_api.expect(rows).to_have_count(2)
    sync_api.expect(rows.nth(0)).to_contain_text(text_model["id"])
    sync_api.expect(rows.nth(0)).to_contain_text("2 running · 1 queued · Playground 1 · API server 1 · longest 2.4 s")
    sync_api.expect(rows.nth(1)).to_contain_text("Batch")
    sync_api.expect(rows.nth(1)).to_contain_text("3 / 10")
    assert page.locator("#inferenceNow .status-dot.active").count() == 2
    sync_api.expect(
        page.locator(f'#loadedModels .model-row:has-text("{text_model["id"]}") .status-dot.active')
    ).to_have_count(1)
    sync_api.expect(page.locator("#footerState")).to_contain_text("1 answering")
    assert "active" in page.locator("#footerDot").get_attribute("class")
    # basal-serve's counters not read yet (zeros) while basal-ui waits on requests: the requests are what is shown
    page.evaluate(
        """m => { const s = structuredClone(statusCache); const x = s.models.find(y => y.id === m);
      x.inflight = [{source: 'playground', seconds: 0.5}, {source: 'playground', seconds: 0.2}];
      x.health = {reachable: true, running: 0, queued: 0}; s.jobs = {}; renderStatus(s); clearTimeout(pollTimer); }""",
        text_model["id"],
    )
    sync_api.expect(rows).to_have_count(1)
    sync_api.expect(rows.first).to_contain_text("2 requests · Playground 2 · longest 0.5 s")
    assert "running" not in rows.first.inner_text()
    page.evaluate(
        """m => { const s = structuredClone(statusCache); const x = s.models.find(y => y.id === m);
      x.inflight = []; x.health = {reachable: true, running: 0, queued: 0}; s.jobs = {}; renderStatus(s); clearTimeout(pollTimer); }""",
        text_model["id"],
    )
    sync_api.expect(rows).to_have_count(1)
    sync_api.expect(rows.first).to_contain_text("Idle")
    assert page.locator(".status-dot.active").count() == 0
    assert "answering" not in page.locator("#footerState").inner_text()


def test_manager_inference_after_a_decision_and_in_polish(page, ui, text_model):
    ui.decide(text_model["id"], CHOICE)
    manager_tab(page, "library")
    sync_api.expect(page.locator("#inferenceNow")).to_contain_text("last decision")  # the idle line says when
    assert page.evaluate("() => !$('#manager-library').hidden")
    page.evaluate("localStorage.setItem('basal-ui.lang', 'pl')")
    page.reload()
    page.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache?.models?.length > 0")
    manager_tab(page, "library")
    page.evaluate(ANSWERING, [text_model["id"], True])
    rows = page.locator("#inferenceNow .inference-row")
    sync_api.expect(rows.nth(0)).to_contain_text(
        "2 w toku · 1 w kolejce · Playground 1 · Serwer API 1 · najdłuższe 2.4 s"
    )
    sync_api.expect(page.locator("#inference .section-index")).to_have_text("WNIOSKOWANIE")


def test_a_running_batch_shows_in_manager_library(page, ui, text_model, tmp_path):
    many = tmp_path / "many.jsonl"
    many.write_text((EXAMPLES / "questions.jsonl").read_text() * 50)
    ui.post(
        "/api/batch",
        {"id": text_model["id"], "input": str(many), "output": str(tmp_path / "out.jsonl"), "concurrency": 1},
    )
    try:
        manager_tab(page, "library")
        row = page.locator("#inferenceNow .inference-row", has_text="Batch")
        sync_api.expect(row).to_be_visible(timeout=10_000)
        sync_api.expect(row).to_contain_text(" / 1000")  # done / total of the real job
    finally:
        ui.delete("/api/batch")
        ui.wait_job("batch")


def test_usage_line_includes_branches_and_lane(page):
    page.evaluate("""() => renderResults(
      {answers: {q: {type: 'choice', choice: 'yes'}},
       usage: {latency_ms: 1, branches: 3, second_order_branches: 2, lane: 'long'}},
      {model: selectedModel, questions: {q: {type: 'choice'}}}
    )""")
    line = page.locator("#results .answer-meta").first
    sync_api.expect(line).to_contain_text("branches: 3")
    sync_api.expect(line).to_contain_text("second_order_branches: 2")
    sync_api.expect(line).to_contain_text("lane: long")


def test_load_preset_save_and_apply_round_trip(page, text_model):
    manager_tab(page, "library")
    page.click(f'#loadedModels [data-id="{text_model["id"]}"].options-model')
    dialog = page.locator("#loadOptions")
    sync_api.expect(dialog).to_be_visible()
    page.fill("#opt-revision", "test-revision")
    page.click("#saveLoadPreset")
    page.fill("#presetName", "e2e-load-preset")
    page.click("#presetNameSave")
    sync_api.expect(dialog).to_contain_text("e2e-load-preset")
    page.select_option("#loadPresetSelect", "e2e-load-preset")
    page.fill("#opt-revision", "")
    page.click("#applyLoadPreset")
    sync_api.expect(page.locator("#opt-revision")).to_have_value("test-revision")
    page.click("#deleteLoadPreset")
    sync_api.expect(dialog.locator("#loadPresetSelect")).not_to_contain_text("e2e-load-preset")
    page.click("#optionsCancel")


@pytest.mark.parametrize("width", [1440, 390])
def test_dashboard_live_updates_preserve_scroll_and_copy_selection(page, ui, text_model, width):
    ui.post("/api/decide", {**CHOICE, "model": text_model["id"]})
    page.set_viewport_size({"width": width, "height": 700})
    view(page, "dashboard")
    endpoint = page.locator("#trafficEndpoints code").filter(has_text="/api/decide")
    sync_api.expect(endpoint).to_be_visible()
    endpoint.scroll_into_view_if_needed()
    endpoint.evaluate("""node => {
      const range = document.createRange(); range.selectNodeContents(node);
      const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range);
    }""")
    before = page.evaluate("scrollY")
    assert before > 100
    # What the user sees must stay put: the selected row keeps its position in the viewport. Sections above it may
    # still grow while data of a long session arrives (more models, longer charts), which scroll anchoring absorbs.
    anchor = endpoint.evaluate("node => node.getBoundingClientRect().top")
    for _ in range(3):
        with page.expect_response(lambda response: "/api/traffic?" in response.url):
            pass
        assert abs(endpoint.evaluate("node => node.getBoundingClientRect().top") - anchor) < 3
        assert page.evaluate("window.getSelection().toString()") == "/api/decide"
    page.evaluate("window.getSelection().removeAllRanges()")


def test_downloaded_model_loads_from_dashboard_and_batch_without_losing_input(browser, isolated_ui, text_model):
    model_id = text_model["id"]
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    page = context.new_page()
    page.set_default_timeout(WAIT)
    try:
        page.goto(isolated_ui.url)
        page.wait_for_function("() => typeof catalogData !== 'undefined' && catalogData && modelData.length")

        def load_here():
            page.click("#openModelLoader")
            row = page.locator(".model-loader-row").filter(has=page.get_by_text(model_id, exact=True))
            with page.expect_response(lambda response: response.url.endswith("/api/load")) as loaded:
                row.locator(".load-model:not([data-media])").click()
            assert loaded.value.status == 202
            page.wait_for_function(
                "id => statusCache?.models?.some(model => model.id === id && model.state === 'ready')",
                arg=model_id,
                timeout=LOAD_WAIT,
            )
            row.locator(".use-loaded-model").click()
            sync_api.expect(page.locator("#modelLoaderDialog")).to_be_hidden()

        load_here()
        sync_api.expect(page.locator(f'#trafficModels strong[title="{model_id}"]')).to_be_visible()
        for name in ("models", "playground", "api", "backends"):
            view(page, name)
            page.click("#openModelLoader")
            row = page.locator(".model-loader-row").filter(has=page.get_by_text(model_id, exact=True))
            row.locator(".use-loaded-model").click()
            if name == "playground":
                assert page.input_value("#playgroundModel") == model_id
        for panel, selector in (("benchmarks", "#benchmarkModel"), ("calibration", "#calibrationModel")):
            manager_tab(page, panel)
            page.click("#openModelLoader")
            page.locator(".model-loader-row").filter(has=page.get_by_text(model_id, exact=True)).locator(
                ".use-loaded-model"
            ).click()
            assert page.input_value(selector) == model_id

        view(page, "inspect")
        page.click("#openModelLoader")
        if text_model["inspect_reason"]:
            assert not page.locator(".model-loader-row").filter(has=page.get_by_text(model_id, exact=True)).is_visible()
        page.locator('button[data-close="modelLoaderDialog"]').click()

        view(page, "batch")
        page.fill("#batchInput", "/tmp/preserved-requests.jsonl")
        isolated_ui.unload(model_id)
        page.wait_for_function(
            "id => statusCache?.models && !statusCache.models.some(model => model.id === id)", arg=model_id
        )
        load_here()
        assert page.input_value("#batchModel") == model_id
        assert page.input_value("#batchInput") == "/tmp/preserved-requests.jsonl"
    finally:
        context.close()


def test_backend_recommendation_load_preserves_saved_revision_and_settings(browser, isolated_ui, text_model):
    backend = "mlx" if text_model["port"].startswith("MLX") else "torch"
    data = isolated_ui.get("/api/models", params={"backend": backend})
    downloaded = {model["id"] for model in data["models"] if model["downloaded"]}
    choice = next((item for item in data["suggestions"] if not item["media"] and item["id"] in downloaded), None)
    if choice is None:
        pytest.skip("No downloaded text recommendation for the model's installed Backend")
    model_id = choice["id"]
    cached = isolated_ui.get("/api/models/card", params={"id": model_id})
    assert cached["local_dir"]
    revision = Path(cached["local_dir"]).name
    isolated_ui.put("/api/models/options", {"id": model_id, "options": {"revision": revision, "orders": "1"}})
    before = isolated_ui.get("/api/models/options", params={"id": model_id})["options"]
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    page.set_default_timeout(WAIT)
    try:
        page.goto(isolated_ui.url + "/#models")
        page.wait_for_function("() => typeof catalogData !== 'undefined' && catalogData")
        page.select_option("#recommendationBackend", backend)
        page.wait_for_function("backend => catalogData.recommendation_backend === backend", arg=backend)
        page.click("#suggestedTab")
        page.locator(f'#suggested .load-model[data-id="{model_id}"]').first.click()
        sync_api.expect(page.locator("#loadOptions")).to_be_visible()
        assert page.input_value("#opt-revision") == revision
        sync_api.expect(page.locator(f'input[name="optMode"][value="{choice["mode"]}"]')).to_be_checked()
        sync_api.expect(page.locator("#optionsRemember")).not_to_be_checked()
        page.click("#optionsApply")
        page.wait_for_function(
            "id => statusCache.models.some(model => model.id === id && ['ready', 'error'].includes(model.state))",
            arg=model_id,
            timeout=LOAD_WAIT,
        )
        loaded = next(model for model in isolated_ui.get("/api/status")["models"] if model["id"] == model_id)
        assert loaded["state"] == "ready", f"model load failed: {loaded}"
        assert loaded["mode"] == choice["mode"]
        assert loaded["options"]["revision"] == revision
        assert loaded["options"]["orders"] == "1"
        assert isolated_ui.get("/api/models/options", params={"id": model_id})["options"] == before
    finally:
        context.close()


@pytest.mark.parametrize("with_options", [False, True])
def test_loading_from_batch_preserves_the_hidden_playground_media_draft(
    browser, isolated_ui, text_model, second_model, with_options
):
    isolated_ui.load(text_model["id"])
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    page.set_default_timeout(WAIT)

    def previous_media_capability(route):
        # Exercise client-side draft transitions without claiming image inference from these text checkpoints.
        response = route.fetch()
        payload = response.json()
        for model in payload["models"]:
            if model["id"] == text_model["id"]:
                model["media"] = ["image"]
        route.fulfill(response=response, json=payload)

    page.route("**/api/status", previous_media_capability)
    try:
        page.goto(isolated_ui.url + "/#playground")
        page.wait_for_function("() => typeof catalogData !== 'undefined' && catalogData && !$('#mediaInput').disabled")
        page.evaluate("request => setRequest(request)", CHOICE)
        page.fill("#stateInput", "Preserve this Playground draft while loading in Batch.")
        page.set_input_files(
            "#mediaInput", str(Path(__file__).resolve().parents[2] / "basal_ui/examples/media/checkout.png")
        )
        sync_api.expect(page.locator(".media-item img")).to_be_visible()
        before = page.evaluate("buildRequest()")

        view(page, "batch")
        page.click("#openModelLoader")
        row = page.locator(".model-loader-row").filter(has=page.get_by_text(second_model["id"], exact=True))
        if with_options:
            row.locator(".options-model").click()
            page.click("#optionsApply")
        else:
            row.locator(".load-model:not([data-media])").click()
        page.wait_for_function(
            "id => statusCache.models.some(model => model.id === id && model.state === 'ready')",
            arg=second_model["id"],
            timeout=LOAD_WAIT,
        )
        if with_options:
            page.click("#openModelLoader")
        row.locator(".use-loaded-model").click()

        view(page, "playground")
        sync_api.expect(page.locator(".media-item img")).to_be_visible()
        assert page.input_value("#stateInput") == before["state"]
        assert page.evaluate("buildRequest().media") == before["media"]
        assert page.evaluate("buildRequest().questions") == before["questions"]
        assert page.evaluate("loadedMedia") == []
        posted = []
        page.on(
            "request",
            lambda request: posted.append(request) if request.url.endswith("/api/decide") else None,
        )
        page.click("#sendButton")
        sync_api.expect(page.locator("#decideError")).to_be_visible()
        assert posted == []  # Preserved media must not be sent to a model without image support.
    finally:
        context.close()


def test_the_mcp_example_targets_the_selected_model_where_the_engine_routes_it(page, ui, text_model, second_model):
    """Engine 2.5.0: the MCP tools take `model`, so the example names the selected model; 2.4.1: the gateway answers
    with the first loaded model, so an example for another one is refused."""
    if not ui.get("/api/serve")["mcp_available"]:
        pytest.skip("the API server's MCP needs basal-ui[mcp]")
    ui.load(second_model["id"])
    ui.put("/api/serve", {"enabled": True, "port": free_port(), "mcp": True})
    ui.post("/api/serve/restart")
    try:
        page.reload()
        page.wait_for_function(
            "() => statusCache?.serving?.running && statusCache.serving.mcp && statusCache.serving.models.length > 1"
        )
        first = ui.status()["serving"]["models"][0]
        other = second_model["id"] if first != second_model["id"] else text_model["id"]
        view(page, "playground")
        page.select_option("#playgroundModel", other)
        page.evaluate("r => setRequest(r)", CHOICE)
        page.click("#request-code-mcp")
        page.click("#generateRequestCode")
        note = page.locator("#requestCodeNote")
        if feature("mcp_models"):
            sync_api.expect(note).not_to_have_class(re.compile("error-box"))
            call = json.loads(page.locator("#requestCodeText").text_content())
            assert call["params"]["name"] == "decide_many" and call["params"]["arguments"]["model"] == other
            sync_api.expect(note).to_contain_text("list_models")
        else:
            sync_api.expect(note).to_have_class(re.compile("error-box"))
            sync_api.expect(note).to_contain_text("MCP routes to")
    finally:
        ui.put("/api/serve", {"enabled": False, "mcp": False})
        ui.post("/api/serve/restart")
        ui.unload(second_model["id"])


@pytest.mark.parametrize(
    ("language", "skip", "dashboard", "models"),
    [("en", "Skip to main content", "Dashboard", "Models"), ("pl", "Przejdź do treści głównej", "Pulpit", "Modele")],
)
def test_keyboard_view_navigation_and_model_tabs(browser, ui, language, skip, dashboard, models):
    context = browser.new_context()
    page = context.new_page()
    page.add_init_script(f"localStorage.setItem('basal-ui.lang', '{language}')")
    page.goto(ui.url + "/#dashboard")
    sync_api.expect(page).to_have_title(f"{dashboard} | basal")
    page.keyboard.press("Tab")
    link = page.get_by_role("link", name=skip)
    sync_api.expect(link).to_be_focused()
    page.keyboard.press("Enter")
    sync_api.expect(page.locator("main")).to_be_focused()
    page.keyboard.press("Alt+2")
    sync_api.expect(page.locator("#pageTitle")).to_be_focused()
    sync_api.expect(page).to_have_title(f"{models} | basal")
    for _ in range(12):
        if page.locator('#models [role="tab"][aria-selected="true"]').evaluate("el => el === document.activeElement"):
            break
        page.keyboard.press("Tab")
    selected = page.locator('#models [role="tab"][aria-selected="true"]')
    sync_api.expect(selected).to_be_focused()
    for key, target in [
        ("End", "allModelsTab"),
        ("ArrowLeft", "suggestedTab"),
        ("ArrowRight", "allModelsTab"),
        ("Home", "suggestedTab"),
    ]:
        page.keyboard.press(key)
        tab = page.locator(f"#{target}")
        sync_api.expect(tab).to_be_focused()
        sync_api.expect(tab).to_have_attribute("aria-selected", "true")
        sync_api.expect(tab).to_have_attribute("tabindex", "0")
        sync_api.expect(page.locator('#models [role="tab"][aria-selected="false"]')).to_have_attribute("tabindex", "-1")
    page.evaluate("() => new Promise(resolve => document.addEventListener('app:status', resolve, {once: true}))")
    sync_api.expect(page.locator("#suggestedTab")).to_be_focused()
    page.keyboard.press("Alt+1")
    sync_api.expect(page.locator("#pageTitle")).to_be_focused()
    page.go_back()
    sync_api.expect(page.locator("#pageTitle")).to_be_focused()
    sync_api.expect(page).to_have_title(f"{models} | basal")
    page.reload()
    page.keyboard.press("Tab")
    sync_api.expect(link).to_be_focused()
    sync_api.expect(page).to_have_title(f"{models} | basal")
    context.close()


@pytest.mark.parametrize("fragment", ["", "#dashboard", "#manager/calibration"])
def test_initial_keyboard_focus_preserves_requested_url(browser, ui, fragment):
    context = browser.new_context()
    page = context.new_page()
    page.add_init_script("""(() => {
      window.historyWrites = [];
      for (const method of ['pushState', 'replaceState']) {
        const original = history[method];
        history[method] = function(...args) { window.historyWrites.push(args[2]); return original.apply(this, args); };
      }
    })()""")
    seen = []

    def check_url(route):
        seen.append(page.evaluate("location.hash"))
        route.continue_()

    page.route("**/static/app.js", check_url)
    page.goto(ui.url + "/" + fragment)
    assert seen == [fragment]
    if fragment:
        assert page.evaluate("location.hash") == fragment
        assert page.evaluate("window.historyWrites") == []
    page.keyboard.press("Tab")
    sync_api.expect(page.locator(".skip-link")).to_be_focused()
    context.close()


def test_failed_script_preserves_deep_link(browser, ui):
    context = browser.new_context()
    page = context.new_page()
    page.route("**/static/app.js", lambda route: route.abort())
    page.goto(ui.url + "/#manager/calibration")
    assert page.evaluate("location.hash") == "#manager/calibration"
    context.close()


def test_fetch_draft_generation_and_replay_do_not_submit(page):
    view(page, "playground")
    page.evaluate("""() => {
      const original = window.fetch; window.pendingFetch = []; window.decisionCount = 0;
      window.fetch = (url, options) => {
        if (url === '/api/decide') { window.decisionCount++; return original(url, options); }
        if (url !== '/api/fetch') return original(url, options);
        return new Promise(resolve => window.pendingFetch.push(resolve));
      };
      window.completeFetch = (index, state, url) => window.pendingFetch[index](new Response(JSON.stringify({
        url, final_url:url, content_type:'application/json', bytes:4, truncated:false, state
      }), {status:200, headers:{'Content-Type':'application/json'}}));
    }""")
    page.click("#openFetchDialog")
    page.fill("#fetchUrl", "https://example.com/first")
    page.click("#fetchSubmit")
    page.keyboard.press("Control+Enter")
    page.click("#fetchCancel")
    page.click("#openFetchDialog")
    page.fill("#fetchUrl", "https://example.com/second")
    page.click("#fetchSubmit")
    page.evaluate("() => completeFetch(0, 'old', 'https://example.com/first')")
    sync_api.expect(page.locator("#fetchSubmit")).to_be_disabled()
    page.evaluate("() => completeFetch(1, {source_url:'inside',value:null}, 'https://example.com/second')")
    sync_api.expect(page.locator("#fetchDialog")).not_to_be_visible()
    assert page.evaluate("buildRequest().state") == {"source_url": "inside", "value": None}
    assert page.evaluate("buildRequest().source_url") == "https://example.com/second"
    assert page.evaluate("window.decisionCount") == 0
    page.click("#openFetchDialog")
    page.fill("#fetchUrl", "https://example.com/third")
    page.click("#fetchSubmit")
    page.evaluate("""() => { const input = $('#stateInput'); input.value = 'new draft';
      input.dispatchEvent(new Event('input', {bubbles:true})); }""")
    page.evaluate("() => completeFetch(2, 'stale', 'https://example.com/third')")
    assert page.input_value("#stateInput") == "new draft"
    assert page.evaluate("buildRequest().source_url") == "https://example.com/second"
    page.click("#fetchCancel")
    page.evaluate("""() => replayRequest({model:$('#playgroundModel').value, replay_request:{
      state:null, questions:{q:{type:'choice',criteria:['a','b']}}, source_url:'https://example.com/recorded'}})""")
    sync_api.expect(page.locator("#openFetchDialog")).to_be_hidden()
    assert page.evaluate("buildRequest().state") is None
    assert "https://example.com/recorded" in page.locator("#fetchProvenance").inner_text()
    page.evaluate("""() => setRequest({state:'ordinary',questions:{q:{type:'choice',criteria:['a','b']}},
      source_url:'https://example.com/saved'})""")
    sync_api.expect(page.locator("#openFetchDialog")).to_be_visible()
    assert page.evaluate("window.pendingFetch.length") == 3


def test_batch_refused_resume_offers_confirmed_restart_with_original_output(page, ui, text_model, tmp_path):
    if not ui.get("/api/batch/capabilities")["restart"]:
        pytest.skip("installed Engine does not support Batch resume")
    source = tmp_path / "requests.jsonl"
    source.write_text(
        '{"state":"A customer asks for help.","question":"Choose a reply", "options":["Help", "Ignore"]}\n'
    )
    out = tmp_path / "original.jsonl"
    part = tmp_path / "original.jsonl.part"
    part.write_text('{"id":0,"prediction":0}\n')
    (tmp_path / "original.jsonl.part.json").write_text("{}")
    view(page, "batch")
    page.select_option("#batchModel", text_model["id"])
    page.fill("#batchInput", str(source))
    page.fill("#batchOutput", str(out))
    page.click("#runBatch")
    sync_api.expect(page.locator("#batchChoiceDialog")).to_be_visible()
    page.locator('#batchChoiceDialog button[value="resume"]').click()
    sync_api.expect(page.locator("#restartStoppedBatch")).to_be_visible(timeout=WAIT)
    assert part.read_text() == '{"id":0,"prediction":0}\n'
    other = tmp_path / "other.jsonl"
    page.fill("#batchOutput", str(other))
    page.locator("#restartStoppedBatch").focus()
    page.evaluate("async () => { await refreshStatus(); await refreshStatus(); }")
    sync_api.expect(page.locator("#restartStoppedBatch")).to_be_focused()
    page.click("#restartStoppedBatch")
    sync_api.expect(page.locator("#confirmDialog")).to_be_visible()
    sync_api.expect(page.locator("#confirmDescription")).to_contain_text(str(out))
    page.click("#confirmCancel")
    assert part.read_text() == '{"id":0,"prediction":0}\n'
    page.click("#restartStoppedBatch")
    page.click("#confirmAccept")
    sync_api.expect(page.locator("#batchSummary")).to_contain_text("1 item", timeout=WAIT)
    assert out.exists() and not other.exists()


def test_mcp_picker_merge_refresh_and_token_is_not_saved(page):
    view(page, "playground")
    original = {"type": "function", "function": {"name": "local", "description": "Local", "parameters": {}}}
    page.evaluate(
        "tool => setRequest({state: 'x', questions: {q: {type: 'tool', instructions: 'weather', tools: [tool]}}})",
        original,
    )
    catalogue = [
        {"name": "weather", "description": "Forecast", "inputSchema": {"type": "object"}},
        {"name": "clock", "description": "Time", "inputSchema": {"type": "object"}},
    ]
    bodies = []

    def imported(route):
        bodies.append(route.request.post_data_json)
        route.fulfill(json={"tools": catalogue})

    page.route("**/api/mcp/tools", imported)
    page.locator(".mcp-open").click()
    page.locator("#mcp-url").fill("http://localhost:9000/mcp")
    page.locator("#mcp-token").fill("test-secret")
    page.locator("#mcp-import").click()
    sync_api.expect(page.locator(".mcp-item")).to_have_count(2)
    page.locator(".mcp-item").nth(1).locator("input").uncheck()
    assert page.locator("#mcp-token").input_value() == "test-secret"
    page.locator("#mcp-apply").click()
    question = page.evaluate("() => buildRequest().questions.q")
    assert question["tools"] == [original, catalogue[0]]
    assert question["_mcp_source"]["selected"] == ["weather"]
    assert bodies[0]["token"] == "test-secret"
    assert "test-secret" not in json.dumps(question)
    page.locator(".mcp-open").click()
    page.locator("#mcp-import").click()
    sync_api.expect(page.locator(".mcp-item")).to_have_count(2)
    assert page.locator(".mcp-item").nth(0).locator("input").is_checked()
    assert not page.locator(".mcp-item").nth(1).locator("input").is_checked()
    assert "token" not in bodies[1]
    page.locator("#mcp-close").click()


def test_mcp_picker_ignores_late_result_after_close(page):
    view(page, "playground")
    page.evaluate("() => setRequest({state:'x', questions:{q:{type:'tool',tools:[{name:'local',inputSchema:{}}]}}})")
    page.evaluate("""() => {
      window.originalFetch = window.fetch;
      window.fetch = (url, options) => String(url) === '/api/mcp/tools'
        ? new Promise(resolve => { window.finishMcp = () => resolve(new Response(JSON.stringify({tools:[{name:'late',inputSchema:{}}]}), {status:200})); })
        : window.originalFetch(url, options);
    }""")
    page.locator(".mcp-open").click()
    page.locator("#mcp-url").fill("http://localhost:9000/mcp")
    page.locator("#mcp-token").fill("temporary-secret")
    page.locator("#mcp-import").click()
    page.wait_for_function("() => !!window.finishMcp")
    page.locator("#mcp-close").click()
    page.evaluate(
        "() => { setRequest({state:'new', questions:{other:{type:'tool',tools:[{name:'current',inputSchema:{}}]}}}); window.finishMcp(); }"
    )
    page.locator(".mcp-open").click()
    assert page.locator(".mcp-item").count() == 0
    assert page.locator("#mcp-token").input_value() == ""
    assert page.evaluate("() => buildRequest().questions.other.tools[0].name") == "current"
    assert "temporary-secret" not in page.evaluate("() => JSON.stringify({...localStorage, ...sessionStorage})")
    page.locator("#mcp-close").click()
    page.evaluate("() => { window.fetch = window.originalFetch; }")


def test_mcp_language_draft_keeps_offline_tools_without_token(page):
    view(page, "playground")
    request = {
        "state": {"_mcp_source": "business"},
        "questions": {
            "q": {
                "type": "tool",
                "tools": [{"name": "weather", "inputSchema": {"_mcp_source": "schema"}}],
                "_mcp_source": {"url": "http://localhost:9000/mcp", "selected": ["weather"]},
            }
        },
    }
    page.evaluate("request => setRequest(request)", request)
    page.locator(".mcp-open").click()
    page.locator("#mcp-token").fill("draft-secret")
    draft = page.evaluate(
        "() => { preparePlaygroundLanguageSwitch(); return sessionStorage.getItem('basal-ui.language-draft'); }"
    )
    assert "draft-secret" not in draft
    page.locator("#mcp-close").click()
    page.evaluate("() => restorePlaygroundLanguageDraft()")
    assert page.evaluate("() => buildRequest()") == request


def test_mcp_picker_shortlists_existing_tools_offline(page):
    view(page, "playground")
    tools = [{"name": f"tool{i}", "description": "ordinary", "inputSchema": {}} for i in range(12)]
    tools[8] = {"type": "function", "function": {"name": "weather", "description": "forecast", "parameters": {}}}
    source = {"url": "http://localhost:9000/mcp", "selected": ["weather", "tool0"]}
    page.evaluate(
        "([tools, source]) => setRequest({state:'x',questions:{q:{type:'tool',instructions:'forecast',tools,_mcp_source:source}}})",
        [tools, source],
    )
    page.locator(".mcp-open").click()
    page.locator("#mcp-k").fill("2")
    page.locator("#mcp-shortlist").click()
    sync_api.expect(page.locator(".mcp-item")).to_have_count(2)
    page.locator("#mcp-apply").click()
    question = page.evaluate("() => buildRequest().questions.q")
    assert question["tools"] == [tools[8], tools[0]]
    assert question["_mcp_source"] == source


def test_library_totals_and_setup_for_not_downloaded_model(browser, isolated_ui):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    try:
        data = isolated_ui.get("/api/models")
        base = next(m for m in data["models"] if m["runnable"])
        ordinary = {
            **base,
            "id": "fixture/ordinary",
            "repo": "fixture/ordinary",
            "family": "fixture",
            "attached": False,
            "downloaded": False,
            "downloaded_bytes": None,
        }
        data["models"] = [
            ordinary,
            {**ordinary, "id": "fixture/on-disk", "downloaded": True, "downloaded_bytes": 2000000000},
            {
                **ordinary,
                "id": "attached/test",
                "family": "attached",
                "attached": True,
                "downloaded": True,
                "downloaded_bytes": 8000000000,
            },
        ]
        data["suggestions"] = []
        status = isolated_ui.status()
        page.route("**/api/models*", lambda route: route.fulfill(json=data))
        page.route("**/api/status", lambda route: route.fulfill(json=status))
        page.goto(isolated_ui.url + "/#models")
        page.locator("#allModelsTab").click()
        page.wait_for_selector('.options-model[data-id="fixture/ordinary"][data-action="save"]')
        assert page.locator('.options-model[data-id="fixture/ordinary"][data-action="save"]').count() == 1
        total = page.locator("#diskTotal").inner_text()
        assert "2.0 GB" in total and "1 model" in total and "8.0 GB" not in total
    finally:
        context.close()


def test_attached_decision_refuses_inspect_handoff(browser, isolated_ui):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    try:
        data = isolated_ui.get("/api/models")
        status = isolated_ui.status()
        data["models"] = []
        data["suggestions"] = []
        page.route("**/api/models*", lambda route: route.fulfill(json=data))
        page.route("**/api/status", lambda route: route.fulfill(json=status))
        page.goto(isolated_ui.url + "/#playground")
        page.wait_for_function("typeof renderResults === 'function' && typeof modelData !== 'undefined'")
        page.evaluate("""() => {
          modelData = [{id:'attached/qwen-qwen3-4b', inspect_reason:'attached models cannot be inspected'}];
          const request={model:'attached/qwen-qwen3-4b',state:'synthetic',questions:{q:{type:'choice'}}};
          const response={answers:{q:{type:'choice',choice:'yes',probabilities:{yes:0.8,no:0.2}}}};
          renderResults(response,request);
        }""")
        assert page.locator("#inspectDecision").count() == 0
        assert "attached models cannot be inspected" in page.locator("#results").inner_text()
        page.evaluate("""() => {
          modelData=[];
          inspectDecision({model:'attached/qwen-qwen3-4b',state:'synthetic',questions:{q:{type:'choice'}}});
        }""")
        assert page.locator("#playground").is_visible()
        assert "attached models cannot be inspected" in page.locator("#toastStack").inner_text()
        handoff = page.evaluate("""() => {
          const saved=statusCache;
          modelData=[{id:'fixture/gguf',family:'basal-2.0',tier:'mini',label:'GGUF',inspect_reason:'bf16 weights required'},
                     {id:'fixture/bf16',family:'basal-2.0',tier:'mini',label:'bf16',inspect_reason:null}];
          statusCache={...saved,inspect:{model:'fixture/bf16',state:'ready',mode:'eager',orders:2},models:[]};
          const request={model:'fixture/gguf',state:'synthetic',questions:{q:{type:'choice'}}};
          renderResults({answers:{q:{type:'choice',choice:'yes'}}},request);
          try {return inspectHandoff(request);} finally {statusCache=saved;}
        }""")
        assert page.locator("#inspectDecision").is_visible()
        assert handoff["body"]["questions"]["q"]["type"] == "choice"
        assert any("fixture/bf16" in note and "fixture/gguf" in note for note in handoff["notes"])
    finally:
        context.close()


def test_cleanup_failure_path_is_visible_in_library(browser, isolated_ui, tmp_path):
    context = browser.new_context(viewport={"width": 320, "height": 800})
    page = context.new_page()
    try:
        data = isolated_ui.get("/api/models")
        base = next(m for m in data["models"] if m["runnable"])
        data["models"] = [{**base, "id": "attached/test", "family": "attached", "attached": True, "downloaded": False}]
        data["suggestions"] = []
        status = isolated_ui.status()
        page.route("**/api/models*", lambda route: route.fulfill(json=data))
        page.route("**/api/status", lambda route: route.fulfill(json=status))
        page.goto(isolated_ui.url + "/#manager")
        page.locator("#diskModels .remove-attached").first.click()
        page.route(
            "**/api/attach/attached%2Ftest",
            lambda route: route.fulfill(
                json={
                    "deleted": "attached/test",
                    "freed_bytes": 0,
                    "retained_directory": True,
                    "retained_path": "/Users/pawelkiszczak/.cache/basal-ui-issue26-attach-tests/hub/attached/.removing-abcdefghijklmnopqrstuvwxyz0123456789",
                    "cleanup_error": True,
                }
            ),
        )
        page.locator("#confirmAccept").click()
        notice = page.locator("#attachRecovery")
        sync_api.expect(notice).to_contain_text(".removing-abcdefghijklmnopqrstuvwxyz0123456789")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert notice.evaluate("el => el.scrollWidth <= el.clientWidth")
        notice.scroll_into_view_if_needed()
        page.screenshot(path=str(tmp_path / "recovery-320.png"))
    finally:
        context.close()


def test_attached_evidence_invalidates_without_another_decision(browser, isolated_ui, tmp_path):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    try:
        data = isolated_ui.get("/api/models")
        base = next(m for m in data["models"] if m["runnable"])
        attached = "attached/qwen-qwen3-4b"
        normal = "fixture/normal"
        data["models"] = [
            {**base, "id": attached, "family": "attached", "attached": True, "uncalibrated": False},
            {**base, "id": normal, "family": "basal-2.0", "attached": False},
        ]
        data["suggestions"] = []
        status = isolated_ui.status()
        entry = {"orders": 2, "temperature_per_prim": {"choice": 0.8}, "certified": {"0.05": {"choice": 0.8}}}
        status["models"] = [
            {
                "id": attached,
                "state": "ready",
                "generation": "one",
                "uncalibrated": False,
                "entry": entry,
                "mode": "mps",
                "options": {},
                "media": [],
                "health": {},
                "inflight": [],
            },
            {
                "id": normal,
                "state": "ready",
                "generation": "normal",
                "entry": entry,
                "mode": "mps",
                "options": {},
                "media": [],
                "health": {},
                "inflight": [],
            },
        ]
        requests = []

        def decide(route):
            request = route.request.post_data_json
            requests.append(request["model"])
            route.fulfill(
                json={
                    "model": request["model"],
                    "answers": {
                        "dept": {
                            "type": "choice",
                            "choice": "cards",
                            "confidence": 0.95,
                            "probabilities": {"cards": 0.95, "loans": 0.03, "online": 0.02},
                        }
                    },
                }
            )

        page.route("**/api/models*", lambda route: route.fulfill(json=data))
        page.route("**/api/status", lambda route: route.fulfill(json=status))
        page.route("**/api/decide", decide)
        page.goto(isolated_ui.url + "/#playground")
        page.wait_for_function("document.querySelectorAll('#decisionCompare .dt-model option').length >= 4")
        page.select_option("#playgroundModel", attached)
        page.evaluate("request => setRequest(request)", CHOICE)
        page.click("#sendButton")
        sync_api.expect(page.locator("#results")).to_contain_text("Automatable at 5% error")
        selects = page.locator("#decisionCompare .dt-model")
        selects.nth(0).select_option(attached)
        selects.nth(1).select_option(normal)
        page.click("#dt-run")
        cards = page.locator("#decisionCompare .dt-model-result")
        sync_api.expect(cards).to_have_count(2)
        sync_api.expect(cards.nth(1)).to_contain_text("Automatable at 5% error")
        sync_api.expect(cards.nth(0)).to_contain_text("Automatable at 5% error")
        before = len(requests)
        status["models"][0]["uncalibrated"] = True
        page.evaluate("() => refreshStatus()")
        sync_api.expect(page.locator("#results .evidence-stale")).to_be_visible()
        sync_api.expect(cards.nth(0).locator(".evidence-stale")).to_be_visible()
        assert "Automatable" not in page.locator("#results").inner_text()
        assert "Automatable" not in cards.nth(0).inner_text()
        assert "Automatable at 5% error" in cards.nth(1).inner_text()
        assert "cards" in page.locator("#results").inner_text() and "cards" in cards.nth(0).inner_text()
        assert len(requests) == before
        assert selects.nth(0).input_value() == attached and selects.nth(1).input_value() == normal
        assert page.locator("#playgroundModel").input_value() == attached
        page.locator("#decisionCompare").scroll_into_view_if_needed()
        page.screenshot(path=str(tmp_path / "evidence-invalidated.png"))
    finally:
        context.close()


def test_inflight_attached_evidence_keeps_safety_facts(browser, isolated_ui, tmp_path):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    try:
        data = isolated_ui.get("/api/models")
        base = next(m for m in data["models"] if m["runnable"])
        attached, normal = "attached/qwen-qwen3-4b", "fixture/normal"
        data["models"] = [
            {**base, "id": attached, "family": "attached", "attached": True, "uncalibrated": False},
            {**base, "id": normal, "family": "basal-2.0", "attached": False},
        ]
        data["suggestions"] = []
        status = isolated_ui.status()
        entry = {"orders": 2, "temperature_per_prim": {"choice": 0.8}, "certified": {"0.05": {"choice": 0.8}}}

        def model(id, generation):
            return {
                "id": id,
                "state": "ready",
                "generation": generation,
                "uncalibrated": False,
                "entry": entry,
                "mode": "mps",
                "options": {},
                "media": [],
                "health": {},
                "inflight": [],
            }

        status["models"] = [model(attached, "one"), model(normal, "normal")]
        request = {
            "state": "Synthetic order SYN-123",
            "questions": {
                "action": {"type": "act", "criteria": {"yes": "Yes", "no": "No"}},
                "claims": {"type": "verify", "claims": {"c1": "Order exists"}},
                "fields": {"type": "extract", "fields": {"id": "Order ID"}},
            },
        }
        answers = {
            "action": {
                "type": "act",
                "action": "manual",
                "answer": "yes",
                "confidence": 0.95,
                "deferred": True,
                "refused": "synthetic refusal",
                "probabilities": {"yes": 0.95, "no": 0.05},
            },
            "claims": {
                "type": "verify",
                "claims": {"c1": {"verdict": "supported", "confidence": 0.9, "automated": {"0.05": True}}},
                "all_supported": True,
            },
            "fields": {
                "type": "extract",
                "fields": {
                    "id": {"value": "SYN-123", "confidence": 0.9, "source": "state", "automated": {"0.05": True}}
                },
                "data": {"id": "SYN-123"},
            },
        }
        held, requests = [], []

        def decide(route):
            model_id = route.request.post_data_json["model"]
            requests.append(model_id)
            if model_id == attached:
                held.append(route)
            else:
                route.fulfill(json={"model": model_id, "answers": answers})

        page.route("**/api/models*", lambda route: route.fulfill(json=data))
        page.route("**/api/status", lambda route: route.fulfill(json=status))
        page.route("**/api/decide", decide)
        page.goto(isolated_ui.url + "/#playground")
        page.wait_for_function("document.querySelectorAll('#decisionCompare .dt-model option').length >= 4")
        page.select_option("#playgroundModel", attached)
        open_request_settings(page)
        page.check("#editJsonToggle")
        page.fill("#requestJson", json.dumps(request))
        with page.expect_request(lambda r: r.url.endswith("/api/decide")):
            page.click("#sendButton")
        status["models"][0]["uncalibrated"] = True
        page.evaluate("() => refreshStatus()")
        assert len(held) == 1
        held.pop().fulfill(json={"model": attached, "answers": answers})
        result = page.locator("#results")
        sync_api.expect(result.locator(".evidence-stale")).to_be_visible()
        assert "Deferred to a person" in result.inner_text() and "synthetic refusal" in result.inner_text()
        assert "supported" in result.inner_text() and "SYN-123" in result.inner_text()
        assert result.locator("[data-certification-evidence]").count() == 0
        assert json.loads(page.locator("#rawResponse").text_content())["answers"] == answers
        editor = page.locator("#requestJson").input_value()
        status["models"][0]["uncalibrated"] = False
        page.evaluate("() => refreshStatus()")
        selects = page.locator("#decisionCompare .dt-model")
        selects.nth(0).select_option(attached)
        selects.nth(1).select_option(normal)
        with page.expect_request(lambda r: r.url.endswith("/api/decide") and r.post_data_json.get("model") == attached):
            page.click("#dt-run")
        status["models"][0]["uncalibrated"] = True
        page.evaluate("() => refreshStatus()")
        assert len(held) == 1
        held.pop().fulfill(json={"model": attached, "answers": answers})
        cards = page.locator("#decisionCompare .dt-model-result")
        sync_api.expect(cards.nth(0).locator(".evidence-stale")).to_be_visible()
        assert "Deferred to a person" in cards.nth(0).inner_text() and "synthetic refusal" in cards.nth(0).inner_text()
        assert "supported" in cards.nth(0).inner_text() and "SYN-123" in cards.nth(0).inner_text()
        assert cards.nth(0).locator("[data-certification-evidence]").count() == 0
        assert cards.nth(1).locator("[data-certification-evidence]").count() > 0
        assert "automated" in cards.nth(1).inner_text()
        assert len(requests) == 3 and page.locator("#requestJson").input_value() == editor
        assert selects.nth(0).input_value() == attached and selects.nth(1).input_value() == normal
        cards.nth(0).scroll_into_view_if_needed()
        page.screenshot(path=str(tmp_path / "inflight-safety.png"))
        cards.nth(0).evaluate("el => window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - 90)")
        page.screenshot(path=str(tmp_path / "inflight-outcomes.png"))
    finally:
        context.close()


def test_comparison_server_keyboard_attach_and_detach(page, child, tmp_path):
    child.models = [{"id": "comparison-fixture"}]
    manager_tab(page, "library")
    page.locator("#decisionServerName").fill("Local fixture")
    page.locator("#decisionServerUrl").fill("https://example.com")
    sync_api.expect(page.locator("#decisionServerConsentField")).to_be_visible()
    sync_api.expect(page.locator("#decisionServerConsentText")).to_contain_text("example.com")
    page.locator("#decisionServerConsent").check()
    page.locator("#decisionServerUrl").fill("https://another.example")
    sync_api.expect(page.locator("#decisionServerConsent")).not_to_be_checked()
    sync_api.expect(page.locator("#decisionServerConsentText")).to_contain_text("another.example")
    page.locator("#decisionServerUrl").fill(child.url)
    sync_api.expect(page.locator("#decisionServerConsentField")).to_be_hidden()
    page.locator("#addDecisionServer").focus()
    page.keyboard.press("Enter")
    row = page.locator("#decisionServerList .disk-row").filter(has_text="Local fixture")
    sync_api.expect(row).to_contain_text("comparison-fixture", timeout=10_000)
    badge = row.locator("details summary")
    badge.focus()
    page.keyboard.press("Enter")
    sync_api.expect(row.locator("details")).to_have_attribute("open", "")
    explanation = row.locator("details p")
    sync_api.expect(explanation).to_be_visible()
    assert explanation.evaluate("el => el.getBoundingClientRect().right <= innerWidth")
    view(page, "playground")
    sync_api.expect(page.locator("#decisionCompare .dt-model").nth(1)).to_contain_text("Comparison")
    assert "Comparison" not in page.locator("#decisionCompare .dt-model").first.inner_text()
    page.evaluate("request => setRequest(request)", CHOICE)
    child.gate.clear()
    try:
        page.locator("#dt-run").click()
        page.wait_for_function("() => document.querySelector('#decisionCompare .dt-model-result:first-child .dt-raw')")
        assert child.post_started.wait(10)
        sync_api.expect(page.locator("#decisionCompare .dt-model-result").nth(1)).to_have_attribute(
            "data-running", "true"
        )
        sync_api.expect(
            page.locator("#decisionCompare .dt-model-result").nth(1).locator(".comparison-badge")
        ).to_be_visible()
        child.reply_status = 500
        child.gate.set()
        sync_api.expect(page.locator("#decisionCompare .dt-model-result").nth(1).locator(".error-box")).to_be_visible()
        sync_api.expect(page.locator("#decisionCompare .dt-model-result").first.locator(".dt-raw")).to_be_visible()
    finally:
        child.gate.set()
    child.reply_status = 200
    original_reply = child.reply
    child.reply = {
        "answers": {
            "dept": {
                "type": "choice",
                "choice": "cards",
                "probabilities": {"cards": 0.8, "loans": 0.1, "online": 0.1},
                "confidence": 0.8,
            }
        },
        "usage": {
            "truncated": {
                "dropped_tokens": 30,
                "state_tokens": 100,
                "head_tokens": 50,
                "tail_tokens": 20,
                "diagnostic": "synthetic-secret",
            }
        },
    }
    page.locator("#dt-run").click()
    second = page.locator("#decisionCompare .dt-model-result").nth(1)
    sync_api.expect(second.locator(".dt-raw")).to_be_visible(timeout=30000)
    sync_api.expect(second.locator(".error-box")).to_contain_text("dropped 30 of 100 tokens")
    assert "synthetic-secret" not in second.inner_text()
    child.reply = original_reply
    child.post_started.clear()
    child.gate.clear()
    source = tmp_path / "batch.jsonl"
    source.write_text(json.dumps({"state": "synthetic", "question": "Pick", "options": ["a", "b"]}) + "\n")
    try:
        view(page, "batch")
        model = next(
            o.get_attribute("value")
            for o in page.locator("#batchModel option").all()
            if "comparison-fixture" in (o.get_attribute("value") or "")
        )
        page.locator("#batchModel").select_option(model)
        page.locator("#batchInput").fill(str(source))
        page.locator("#runBatch").click()
        assert child.post_started.wait(30)
        manager_tab(page, "library")
        job = page.locator("#inferenceNow .inference-row").filter(has_text="Batch")
        sync_api.expect(job.locator(".chip")).to_have_text("Comparison", timeout=10000)
    finally:
        child.gate.set()
    manager_tab(page, "library")
    button = row.get_by_role("button", name="Detach")
    button.focus()
    page.keyboard.press("Enter")
    page.locator("#confirmAccept").focus()
    page.keyboard.press("Enter")
    sync_api.expect(row).to_have_count(0)
    page.evaluate("localStorage.setItem('basal-ui.lang', 'pl')")
    page.reload()
    manager_tab(page, "library")
    sync_api.expect(page.locator("#decisionServers h2")).to_have_text("Serwery decyzji")
    page.locator("#decisionServerUrl").fill("https://example.com")
    sync_api.expect(page.locator("#decisionServerConsentText")).to_contain_text("hosta example.com")


def test_calibration_origin_warning_appears_on_model_row(page):
    manager_tab(page, "library")
    page.evaluate("""() => renderLoadedRows([{
      id: 'synthetic', state: 'ready', media: [], options: {}, health: {},
      calibration_origin_warning: 'basal: warning: copied calibration',
      calibration_origin_warning_code: 'calibration_origin'
    }])""")
    sync_api.expect(page.locator("#loadedModels .model-row .reason")).to_have_text("basal: warning: copied calibration")


def test_answer_sets_and_conditional_replay_in_browser(page, ui, text_model):
    if not feature("answer_sets") or not feature("conditional_questions"):
        pytest.skip("Engine does not support answer sets and conditional questions")
    request = {
        "state": "A blocked card",
        "questions": {
            "first": {"type": "noul", "instructions": "Is this about a card?", "coverage": 0.9, "max_error": 0.001},
            "second": {
                "type": "noul",
                "instructions": "Is this urgent?",
                "ask_if": {"first": ["false"]},
                "depends_on": ["first"],
            },
        },
    }
    view(page, "playground")
    page.evaluate("request => setRequest(request)", request)
    assert page.evaluate("() => buildRequest()") == request
    assert page.locator("[data-shared-coverage]").first.input_value() == "0.9"
    page.locator(".question").nth(1).locator(".q-gates summary").click()
    assert page.locator('[data-gate-question="first"][data-gate-answer="false"]').is_checked()
    with page.expect_response(lambda response: "/api/decide" in response.url, timeout=WAIT) as sent:
        page.click("#sendButton")
    assert sent.value.status == 200
    sync_api.expect(page.locator("#results")).to_contain_text("Answer set")
    sync_api.expect(page.locator("#results")).to_contain_text("Abstain")
    record = ui.get("/api/history", params={"model": text_model["id"], "source": "playground"})["items"][0]
    saved = ui.get(f"/api/history/{record['id']}")
    assert saved["replay_request"]["questions"] == request["questions"]
    page.evaluate("r => replayRequest(r)", saved)
    assert page.evaluate("() => buildRequest().questions") == request["questions"]


def test_conditional_questions_follow_renamed_and_removed_sources(browser, ui):
    status = ui.get("/api/status")
    status["features"]["conditional_questions"] = True
    status["models"] = [{"id": "synthetic", "state": "ready", "media": [], "entry": {}}]
    context = browser.new_context()
    try:
        page = context.new_page()
        page.route("**/api/status", lambda route: route.fulfill(json=status))
        page.goto(f"{ui.url}/#playground")
        page.wait_for_function("statusCache?.features?.conditional_questions")
        page.evaluate("""() => setRequest({state: 'synthetic', questions: {
            first: {type: 'noul', instructions: 'First?'},
            independent: {type: 'noul', instructions: 'Independent?'},
            next: {type: 'noul', instructions: 'Next?', depends_on: ['first', 'independent'],
                   ask_if: {first: ['false'], independent: ['true']}}
        }})""")
        source, dependent = page.locator(".question").first, page.locator(".question").last
        dependent.locator(".q-gates summary").click()
        source.locator(".q-name").fill("renamed")
        source.locator(".q-name").press("Tab")
        sync_api.expect(dependent.locator('[data-dependency="renamed"]')).to_be_checked()
        sync_api.expect(dependent.locator('[data-gate-question="renamed"][data-gate-answer="false"]')).to_be_checked()
        assert page.evaluate("buildRequest().questions.next") == {
            "type": "noul",
            "instructions": "Next?",
            "depends_on": ["renamed", "independent"],
            "ask_if": {"renamed": ["false"], "independent": ["true"]},
        }
        source.locator(".remove-question").click()
        remaining = page.evaluate("buildRequest().questions.next")
        assert remaining["depends_on"] == ["independent"]
        assert remaining["ask_if"] == {"independent": ["true"]}
        page.evaluate("""() => setRequest({state: 'synthetic', questions: {
            gate: {type: 'choice', instructions: 'Gate?', criteria: {yes: 'Yes', no: 'No'}},
            independent: {type: 'noul', instructions: 'Independent?'},
            level: {type: 'score', instructions: 'Level?', option_keys: 'hide', criteria: {low: 'Low', high: 'High'}},
            next: {type: 'noul', instructions: 'Next?', ask_if: {gate: ['yes'], level: ['Low'], untouched: []}}
        }})""")
        dependent.locator(".q-gates summary").click()
        source.locator(".q-type").select_option("verify")
        assert page.evaluate("buildRequest().questions.next.ask_if") == {
            "gate": ["yes"],
            "level": ["Low"],
            "untouched": [],
        }
        clear = dependent.get_by_role("button", name="Remove condition on gate: yes")
        sync_api.expect(clear).to_be_visible()
        dependent.locator('[data-gate-question="independent"][data-gate-answer="true"]').check()
        clear.click()
        sync_api.expect(dependent.locator(".q-gates summary")).to_be_focused()
        assert page.evaluate("buildRequest().questions.next.ask_if") == {
            "level": ["Low"],
            "untouched": [],
            "independent": ["true"],
        }
    finally:
        context.close()


def test_rank_invalid_instructions_show_engine_error_on_card(page, text_model):
    if not feature("rank"):
        pytest.skip("Engine lacks rank questions")
    view(page, "playground")
    index = page.evaluate("() => examples.findIndex(e => e.id === 'rank-passages')")
    page.select_option("#examples", str(index))
    page.locator(".q-instructions-input").fill("Is this relevant?")
    page.click("#sendButton")
    sync_api.expect(page.locator(".question .q-error")).to_contain_text("{candidate}")


def test_rank_builder_pastes_candidates_and_preserves_groups(page, ui):
    if not ui.get("/api/status")["features"]["rank"]:
        pytest.skip("Engine lacks rank questions")
    view(page, "playground")
    page.locator(".q-type").select_option("rank")
    page.locator(".q-instructions-input").fill("Does {candidate} match?")
    page.locator('[data-f="candidates"]').fill("a: first\nsecond")
    page.locator('[data-f="groups"]').fill('{"a":"g"}')
    page.locator('[data-f="prior"]').fill('{"a":1.5}')
    page.locator('[data-f="top"]').fill("2")
    q = next(iter(page.evaluate("() => buildRequest().questions").values()))
    assert q == {
        "type": "rank",
        "instructions": "Does {candidate} match?",
        "candidates": [{"key": "a", "text": "first", "group": "g"}, {"key": "1", "text": "second"}],
        "prior": {"a": 1.5},
        "top": 2,
        "choice_context": "auto",
        "order": "state_first",
    }
    page.evaluate("q => setRequest({state:'s',questions:{q}})", q)
    page.locator('[data-f="chunk"]').fill("5")
    assert page.evaluate("() => buildRequest().questions.q.candidates") == q["candidates"]


def test_rank_media_engine_error_reaches_only_rank_cards(page, audio_model):
    if not feature("rank"):
        pytest.skip("Engine lacks rank questions")
    view(page, "playground")
    page.select_option("#playgroundModel", audio_model["id"])
    audio = Path(__file__).resolve().parents[2] / "basal_ui/examples/media/appointment_en.wav"
    request = {
        "state": "text",
        "questions": {
            "first": {"type": "rank", "instructions": "Does {candidate} match?", "candidates": ["a"]},
            "second": {"type": "rank", "instructions": "Does {candidate} match?", "candidates": ["b"]},
            "other": {"type": "choice", "instructions": "Choose", "criteria": {"a": "A", "b": "B"}},
        },
        "media": [{"type": "audio", "data": base64.b64encode(audio.read_bytes()).decode()}],
    }
    page.evaluate("r => setRequest(r)", request)
    with page.expect_response(lambda response: response.url.endswith("/api/decide")) as result:
        page.click("#sendButton")
    response = result.value
    assert response.status == 422 and response.json()["error"] == "rank questions do not take media"
    sync_api.expect(page.locator("#decideError")).to_contain_text("rank questions do not take media")
    cards = page.locator(".question")
    for index in (0, 1):
        sync_api.expect(cards.nth(index).locator(".q-error")).to_have_text("rank questions do not take media")
    sync_api.expect(cards.nth(2).locator(".q-error")).to_be_hidden()


def test_editing_only_rank_groups_preserves_candidate_keys_and_text(browser, ui):
    status = ui.get("/api/status")
    status["features"]["rank"] = True
    status["models"] = [{"id": "synthetic", "state": "ready", "media": [], "entry": {}}]
    context = browser.new_context()
    try:
        page = context.new_page()
        page.route("**/api/status", lambda route: route.fulfill(json=status))
        page.goto(f"{ui.url}/#playground")
        page.wait_for_function("statusCache?.features?.rank")
        question = {
            "type": "rank",
            "instructions": "Does {candidate} match?",
            "candidates": [
                {"key": "north america", "text": "First\nsecond", "group": "old"},
                {"key": "b", "text": "B"},
            ],
            "prior": {"north america": 1.5},
        }
        page.evaluate("q => setRequest({state: 'synthetic', questions: {q}})", question)
        page.locator('[data-f="groups"]').fill('{"north america":"new"}')
        result = page.evaluate("buildRequest().questions.q")
        assert result["candidates"] == [
            {"key": "north america", "text": "First\nsecond", "group": "new"},
            {"key": "b", "text": "B"},
        ]
        assert result["prior"] == question["prior"]
        page.locator('[data-f="groups"]').fill("{}")
        assert page.evaluate("buildRequest().questions.q.candidates[0]") == {
            "key": "north america",
            "text": "First\nsecond",
        }
    finally:
        context.close()


@pytest.mark.parametrize(
    ("language", "title", "missing"),
    [
        ("en", "New cascade", "cascade member missing/one is not loaded"),
        ("pl", "Nowa kaskada", "Model missing/one w kaskadzie nie jest załadowany."),
    ],
)
def test_cascade_name_validation_and_accessibility(browser, isolated_ui, language, title, missing):
    if not feature("router"):
        pytest.skip("the installed Engine has no router")
    isolated_ui.post(
        "/api/cascades",
        {
            "name": "missing",
            "kind": "escalate",
            "levels": [{"model": "missing/one", "below": 0.8}, {"model": "missing/two"}],
        },
    )
    context = browser.new_context()
    try:
        page = context.new_page()
        page.add_init_script(f"localStorage.setItem('basal-ui.lang', '{language}')")
        page.goto(isolated_ui.url + "/")
        manager_tab(page, "library")
        trigger = page.get_by_role("button", name=title, exact=True)
        trigger.focus()
        page.keyboard.press("Enter")
        dialog = page.get_by_role("dialog", name=title)
        sync_api.expect(dialog).to_be_visible()
        name = dialog.locator("#cascadeName")
        sync_api.expect(name).to_have_accessible_description(re.compile("a–z.*0–9"))
        for value in ("", "-name", "Name", "łódź", "a" * 41, "two words"):
            name.fill(value)
            assert not name.evaluate("(input) => input.checkValidity()"), value
        for value in ("0", "a-0", "a" * 40):
            name.fill(value)
            assert name.evaluate("(input) => input.checkValidity()"), value
        page.keyboard.press("Escape")
        sync_api.expect(dialog).to_be_hidden()
        sync_api.expect(trigger).to_be_focused()
        page.locator('[data-cascade="missing"]').click()
        sync_api.expect(page.locator("#toastStack")).to_contain_text(missing)
    finally:
        context.close()


def test_cascade_router_keyboard_focus_protocol_and_attribution(browser, isolated_ui, text_model, second_model):
    """Real router, native models and browser controls; the fallback endpoint is a controlled local fixture."""
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import httpx

    from tests.e2e.support import alive

    if not feature("router"):
        pytest.skip("the installed Engine has no router")
    first, second = text_model["id"], second_model["id"]
    isolated_ui.load(first)
    memory = isolated_ui.status()["memory"]
    second_assessment = next(model for model in isolated_ui.get("/api/models")["models"] if model["id"] == second)
    estimate = second_assessment["est_memory_bytes"]
    if estimate is not None and memory["committed_bytes"] + estimate > memory["budget_bytes"] - memory["reserve_bytes"]:
        pytest.skip(
            f"Cascade needs two models: {memory['committed_bytes']} committed + {estimate} estimated bytes exceeds "
            f"the {memory['budget_bytes'] - memory['reserve_bytes']} byte memory budget after reserve"
        )
    isolated_ui.load(second)
    received = []
    send_logprobs = threading.Event()

    class Fallback(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers.get("Authorization"), body.get("model")))
            choice = {"message": {"content": '{"answer":"A"}'}}
            if send_logprobs.is_set():
                choice["logprobs"] = {
                    "content": [
                        {
                            "token": '{"answer": "A"}',
                            "logprob": -2.0,
                            "top_logprobs": [{"token": '{"answer": "B"}', "logprob": -0.1}],
                        }
                    ]
                }
            result = json.dumps({"choices": [choice]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Fallback)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    page = context.new_page()
    page.set_default_timeout(WAIT)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    router_pids = []
    try:
        page.goto(isolated_ui.url + "/")
        page.wait_for_function("() => typeof statusCache !== 'undefined' && statusCache && modelData.length > 0")
        manager_tab(page, "library")
        page.locator("#newCascade").focus()
        page.keyboard.press("Enter")
        page.locator("#cascadeName").fill("e2e-blend-keyboard")
        page.locator("#cascadeFallback summary").focus()
        page.keyboard.press("Enter")
        page.locator("#cascadeFallbackUrl").fill("not-a-url")
        page.locator("#cascadeFallbackBelow").fill("0")
        kind = page.locator("#cascadeKind")
        kind.focus()
        page.keyboard.press("b")
        sync_api.expect(kind).to_have_value("blend")
        sync_api.expect(page.locator("#cascadeFallback")).to_be_hidden()
        sync_api.expect(page.locator("#cascadeFallbackUnavailable")).to_be_visible()
        assert page.locator("#cascadeFallback input:disabled").count() == 6
        page.locator("#cascadeName").focus()
        kind.focus()
        page.keyboard.press("e")
        sync_api.expect(kind).to_have_value("escalate")
        assert page.locator("#cascadeFallbackUrl").input_value() == "not-a-url"
        assert page.locator("#cascadeFallbackBelow").input_value() == "0"
        assert page.locator("#cascadeFallback input:disabled").count() == 0
        page.locator("#cascadeName").focus()
        kind.focus()
        page.keyboard.press("b")
        with page.expect_response(
            lambda response: response.url.endswith("/api/cascades") and response.request.method == "POST"
        ) as created:
            page.locator("#cascadeForm button[type=submit]").focus()
            page.keyboard.press("Enter")
        assert created.value.status == 201 and created.value.request.post_data_json.get("fallback") is None
        sync_api.expect(page.locator("#cascadeDialog")).to_be_hidden()
        saved = next(row for row in isolated_ui.get("/api/cascades")["cascades"] if row["name"] == "e2e-blend-keyboard")
        assert saved["kind"] == "blend" and saved["fallback"] is None
        page.locator("#newCascade").focus()
        page.keyboard.press("Enter")
        page.locator("#cascadeName").fill("e2e-route")
        sync_api.expect(page.locator("#cascadeFallback")).to_be_visible()
        page.locator(".cascade-threshold input").first.fill("1")
        page.locator("#cascadeForm button[type=submit]").focus()
        page.keyboard.press("Enter")
        sync_api.expect(page.locator("#cascadeDialog")).to_be_hidden()
        action = page.locator('[data-cascade="e2e-route"]')
        sync_api.expect(action).to_have_attribute("data-cascade-action", "start")

        def focus_survives_poll(control):
            control.focus()
            original = control.element_handle()
            for _ in range(2):
                with page.expect_response(
                    lambda response: response.url.endswith("/api/cascades") and response.request.method == "GET",
                    timeout=15000,
                ):
                    pass
                assert original.evaluate("node => node === document.activeElement && node.isConnected")

        focus_survives_poll(action)
        page.keyboard.press("Enter")
        sync_api.expect(action).to_have_attribute("data-cascade-action", "stop", timeout=WAIT)
        router_pids.append(isolated_ui.model("e2e-route")["pid"])
        focus_survives_poll(action)
        delete = page.locator('[data-cascade-delete="e2e-route"]')
        focus_survives_poll(delete)

        # The router's own health polls may lag its first health response.
        deadline = time.monotonic() + 30
        while True:
            result = isolated_ui.decide("e2e-route", CHOICE)
            if result["answers"]["dept"].get("answered_by") == "escalated":
                break
            assert time.monotonic() < deadline, result
            time.sleep(0.2)
        isolated_ui.delete("/api/stats")
        isolated_ui.delete("/api/history")
        view(page, "playground")
        page.select_option("#playgroundModel", "e2e-route")
        page.evaluate("request => setRequest(request)", CHOICE)
        page.click("#sendButton")
        sync_api.expect(page.locator("#results .safety")).to_contain_text("Cascade level 2", timeout=WAIT)
        assert page.locator("#inspectDecision").count() == 0
        assert isolated_ui.get("/api/stats")["models"]["e2e-route"]["requests"] == 1
        history = isolated_ui.get("/api/history", params={"model": "e2e-route"})["items"]
        assert len(history) == 1 and history[0]["model"] == "e2e-route" and history[0]["source"] == "playground"
        traffic = isolated_ui.get("/api/traffic", params={"minutes": 15})
        assert traffic["requests"] == 1 and traffic["endpoints"][0]["endpoint"] == "/api/decide"
        page.evaluate("localStorage.setItem('basal-ui.lang', 'pl')")
        page.reload()
        page.wait_for_function(
            "() => (statusCache?.models || []).some(model => model.id === 'e2e-route' && model.state === 'ready')"
        )
        view(page, "playground")
        page.select_option("#playgroundModel", "e2e-route")
        page.evaluate("request => setRequest(request)", CHOICE)
        page.click("#sendButton")
        sync_api.expect(page.locator("#results .safety")).to_contain_text("Odpowiedział kolejny model", timeout=WAIT)
        assert json.loads(page.locator("#rawResponse").text_content())["answers"]["dept"]["answered_by"] == "escalated"
        assert page.locator("#inspectDecision").count() == 0

        port = free_port()
        mcp_available = isolated_ui.get("/api/serve")["mcp_available"] and feature("mcp_models")
        isolated_ui.put(
            "/api/serve",
            {"enabled": True, "host": "127.0.0.1", "port": port, "require_key": False, "mcp": bool(mcp_available)},
        )
        isolated_ui.post("/api/serve/restart")
        decisions = {
            "model": "e2e-route",
            "input": CHOICE["state"],
            "questions": [
                {
                    "type": "choice",
                    "name": "dept",
                    "instructions": CHOICE["questions"]["dept"]["instructions"],
                    "choices": [
                        {"value": value, "description": description}
                        for value, description in CHOICE["questions"]["dept"]["criteria"].items()
                    ],
                }
            ],
        }
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120) as gateway:
            native = gateway.post("/v1/systemone", json={"model": "e2e-route", **CHOICE})
            assert native.status_code == 200 and native.json()["answers"]["dept"]["answered_by"] == "escalated"
            if mcp_available:
                rpc = gateway.post(
                    "/mcp",
                    headers={"Accept": "application/json, text/event-stream"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "decide",
                            "arguments": {
                                "model": "e2e-route",
                                "state": CHOICE["state"],
                                "type": "choice",
                                "question": CHOICE["questions"]["dept"]["instructions"],
                                "options": CHOICE["questions"]["dept"]["criteria"],
                            },
                        },
                    },
                )
                assert (
                    rpc.status_code == 200 and rpc.json()["result"]["structuredContent"]["answered_by"] == "escalated"
                ), rpc.text
                assert any(
                    row["source"] == "mcp"
                    for row in isolated_ui.get("/api/history", params={"model": "e2e-route"})["items"]
                )
            for path in ("/v1/decisions", "/decisions"):
                response = gateway.post(path, json=decisions)
                assert response.status_code == 200, response.text
                answer = response.json()["answers"][0]
                assert (
                    answer["answered_by"] == "escalated" and answer["choice"] in CHOICE["questions"]["dept"]["criteria"]
                )
                assert sum(item["probability"] for item in answer["probabilities"]) == pytest.approx(1, abs=0.01)
            refused = gateway.post("/decisions", json={**decisions, "questions": []})
            assert refused.status_code == 400 and refused.json()["error"]["code"] == "INVALID_REQUEST"

            levels = [{"model": first, "below": 1}, {"model": second}]
            isolated_ui.post(
                "/api/cascades",
                {
                    "name": "e2e-blend",
                    "kind": "blend",
                    "levels": [{"model": first}, {"model": second}],
                    "weights": [1, 2],
                },
            )
            isolated_ui.post("/api/cascades/e2e-blend/start")
            router_pids.append(isolated_ui.model("e2e-blend")["pid"])
            isolated_ui.post(
                "/api/cascades",
                {
                    "name": "e2e-fallback",
                    "kind": "escalate",
                    "levels": levels,
                    "fallback": {
                        "url": f"http://127.0.0.1:{server.server_port}/v1",
                        "model": "controlled",
                        "below": 1,
                        "key": "synthetic-secret",
                    },
                },
            )
            isolated_ui.post("/api/cascades/e2e-fallback/start")
            router_pids.append(isolated_ui.model("e2e-fallback")["pid"])
            for name, expected in (("e2e-blend", "calibrated"), ("e2e-fallback", "answered_by")):
                deadline = time.monotonic() + 30
                while True:
                    response = gateway.post("/v1/decisions", json={**decisions, "model": name})
                    assert response.status_code == 200, response.text
                    answer = response.json()["answers"][0]
                    if (expected == "calibrated" and answer.get("calibrated") is False) or answer.get(
                        "answered_by"
                    ) == "fallback":
                        break
                    assert time.monotonic() < deadline, answer
                    time.sleep(0.2)
                assert answer["calibrated"] is False
                if name == "e2e-fallback":
                    assert answer["probabilities"] is None and answer["confidence"] is None
                    native = gateway.post("/v1/systemone", json={"model": name, **CHOICE})
                    assert native.status_code == 200
                    assert native.json()["answers"]["dept"]["basal"]["model"] == second
                    assert received[-1] == ("/v1/chat/completions", "Bearer synthetic-secret", "controlled")
                    send_logprobs.set()
                    for path in ("/v1/decisions", "/decisions"):
                        response = gateway.post(path, json={**decisions, "model": name})
                        assert response.status_code == 200, response.text
                        conflict = response.json()["answers"][0]
                        assert conflict["answered_by"] == "fallback" and conflict["calibrated"] is False
                        assert conflict["choice"] == "cards"
                        assert conflict["probabilities"][0]["probability"] < conflict["probabilities"][1]["probability"]

        batch_file = isolated_ui.root / "cascade-input.jsonl"
        batch_file.write_text(json.dumps(CHOICE) + "\n", encoding="utf-8")
        isolated_ui.run_job("/api/batch", {"id": "e2e-route", "input": str(batch_file)}, "batch")
        rows = isolated_ui.get("/api/batch/rows")["rows"]
        assert len(rows) == 1 and rows[0]["answers"]["dept"]["answered_by"] == "escalated"
        for name in ("e2e-blend", "e2e-fallback"):
            assert isolated_ui.http.post("/api/batch", json={"id": name, "input": str(batch_file)}).status_code == 400

        manager_tab(page, "library")
        action.focus()
        page.keyboard.press("Enter")
        sync_api.expect(action).to_have_attribute("data-cascade-action", "start", timeout=WAIT)
        isolated_ui.unload(first)
        assert isolated_ui.model("e2e-blend") is None and isolated_ui.model("e2e-fallback") is None
        assert all(not alive(pid) for pid in router_pids)
        assert not errors, errors
    finally:
        context.close()
        server.shutdown()
        server.server_close()
        worker.join(5)
        assert not worker.is_alive()
