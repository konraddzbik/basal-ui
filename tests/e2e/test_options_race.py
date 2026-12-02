"""Browser regression for overlapping Load options requests, without loading a model."""

import socket
import threading
import time

import pytest
import uvicorn

from basal_ui import catalog, settings
from basal_ui.app import create_app

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def options_server(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    settings.set_check_updates(False)
    settings.set_auto_load(False)
    # hermetic: the harness variants share a real Hub repository, so ignore whatever the machine's HF cache holds
    monkeypatch.setattr(catalog, "is_downloaded", lambda *args, **kwargs: None)
    monkeypatch.setattr(catalog, "downloaded_bytes", lambda *args, **kwargs: None)
    variants = [
        catalog.Variant(name, "Remek/basal-2.0-mini", "basal-2.0", "mini", "bf16", "bf16", None, 3190000000, False)
        for name in ("mini", "other")
    ]
    app = create_app(catalog_fn=lambda **_: (variants, "test"))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(20)
        sock.close()
        assert not thread.is_alive()


@pytest.fixture
def options_page(options_server):
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(viewport={"width": 1280, "height": 900}, service_workers="block")
        context.route_web_socket("**/*", lambda ws: ws.close())
        context.route(
            "**/*",
            lambda route: route.continue_() if route.request.url.startswith(options_server + "/") else route.abort(),
        )
        page = context.new_page()
        try:
            page.goto(options_server + "/#models")
            page.wait_for_function("() => typeof catalogData !== 'undefined' && catalogData")
            page.click("#allModelsTab")
            page.locator('#modelsTable .options-model[data-id="other"][data-action="save"]').first.wait_for()
            yield page
        finally:
            context.close()
            browser.close()


def hold_first(page, pattern):
    held = []

    def hold(route):
        if not held:
            held.append((route, route.fetch()))
        else:
            route.continue_()

    page.route(pattern, hold)
    page.expose_function("heldReady", lambda: bool(held))
    return held


def wait_held(page):
    page.wait_for_function("() => window.heldReady()", timeout=10000)


@pytest.mark.parametrize("delayed", ["options", "presets"])
def test_latest_load_options_survives_out_of_order_responses(options_page, delayed):
    page = options_page
    pattern = "**/api/models/options?id=mini" if delayed == "options" else "**/api/presets"
    held = hold_first(page, pattern)
    page.evaluate("() => { window.firstOptions = openLoadOptions('mini', false, 'load'); }")
    wait_held(page)
    page.locator('#modelsTable .options-model[data-id="other"][data-action="save"]').first.click()
    sync_api.expect(page.locator("#loadOptions")).to_be_visible()
    sync_api.expect(page.locator("#optionsModel")).to_contain_text("other")
    sync_api.expect(page.locator("#optionsApply")).to_have_text("Save")
    page.fill("#opt-revision", "newer")
    held[0][0].fulfill(response=held[0][1])
    page.evaluate("() => window.firstOptions")
    sync_api.expect(page.locator("#optionsModel")).to_contain_text("other")
    sync_api.expect(page.locator("#optionsApply")).to_have_text("Save")
    assert page.input_value("#opt-revision") == "newer"
    with page.expect_request(
        lambda request: request.url.endswith("/api/models/options") and request.method == "PUT"
    ) as saved:
        page.click("#optionsApply")
    assert saved.value.post_data_json["id"] == "other"
    sync_api.expect(page.locator("#loadOptions")).to_be_hidden()


def test_closing_dialog_invalidates_pending_options(options_page):
    page = options_page
    page.locator('#modelsTable .options-model[data-id="other"][data-action="save"]').first.click()
    sync_api.expect(page.locator("#loadOptions")).to_be_visible()
    held = hold_first(page, "**/api/models/options?id=mini")
    page.evaluate("() => { window.firstOptions = openLoadOptions('mini', false, 'load'); }")
    wait_held(page)
    page.evaluate("""() => { window.dialogClosed = new Promise(resolve =>
        document.querySelector('#loadOptions').addEventListener('close', resolve, {once: true})); }""")
    page.click("#optionsCancel")
    page.evaluate("() => window.dialogClosed")
    held[0][0].fulfill(response=held[0][1])
    page.evaluate("() => window.firstOptions")
    sync_api.expect(page.locator("#loadOptions")).to_be_hidden()


def test_stale_options_error_is_suppressed_but_current_error_is_shown(options_page):
    page = options_page
    held = hold_first(page, "**/api/models/options?id=mini")
    page.evaluate("() => { window.firstOptions = act(() => openLoadOptions('mini', false, 'load')); }")
    wait_held(page)
    page.locator('#modelsTable .options-model[data-id="other"][data-action="save"]').first.click()
    sync_api.expect(page.locator("#loadOptions")).to_be_visible()
    held[0][0].fulfill(status=400, json={"detail": "stale options failure"})
    page.evaluate("() => window.firstOptions")
    sync_api.expect(page.locator("#optionsModel")).to_contain_text("other")
    assert page.get_by_text("stale options failure", exact=False).count() == 0
    page.click("#optionsCancel")
    page.route(
        "**/api/models/options?id=mini",
        lambda route: route.fulfill(status=400, json={"detail": "current options failure"}),
    )
    page.locator('#modelsTable .options-model[data-id="mini"][data-action="save"]').first.click()
    sync_api.expect(page.locator("#toastStack .error")).to_contain_text("current options failure")


def test_untrusted_markup_and_link_schemes_stay_inert(options_page):
    page = options_page
    attack = '<img src=x onerror="window.pwned=1">'
    page.route(
        "**/api/addons",
        lambda route: route.fulfill(
            json={
                "environment": {},
                "extras": [
                    {
                        "id": "test",
                        "name": attack,
                        "version": attack,
                        "source": attack,
                        "compatible": True,
                        "installed": False,
                    }
                ],
            }
        ),
    )
    page.evaluate("loadAddons()")
    sync_api.expect(page.locator("#addonInventory h4")).to_have_text(attack)
    assert page.locator("#addonInventory img").count() == 0
    assert page.locator("#addonInventory button[data-addon-install]").inner_text() == f"Install {attack}"

    page.route(
        "**/api/schedules",
        lambda route: route.fulfill(
            json={
                "schedules": [
                    {
                        "id": "bad-cursor",
                        "model": "mini",
                        "input_dir": "/tmp/in",
                        "pattern": "*.jsonl",
                        "output_dir": "/tmp/out",
                    },
                    {
                        "id": "no-cursor",
                        "model": "mini",
                        "input_dir": "/tmp/in",
                        "pattern": "*.jsonl",
                        "output_dir": "/tmp/out",
                    },
                ]
            }
        ),
    )
    page.route(
        "**/api/schedules/*/runs",
        lambda route: route.fulfill(
            json={
                "runs": [],
                **(
                    {"next_cursor": '"><img src=x onerror="window.pwned=1">'}
                    if "bad-cursor" in route.request.url
                    else {}
                ),
            }
        ),
    )
    page.evaluate("showView('batch', true)")
    page.locator("#batchSchedulesTab").click()
    sync_api.expect(page.locator("#scheduleList [data-id='bad-cursor'][data-action='more']")).to_be_visible()
    assert page.locator("#scheduleList img").count() == 0
    assert page.locator("#scheduleList [data-id='no-cursor'][data-action='more']").count() == 0

    page.route(
        "**/api/models/card**",
        lambda route: route.fulfill(json={"id": "other", "repo": attack, "url": "javascript:alert(1)"}),
    )
    page.evaluate("openModelCard('other')")
    sync_api.expect(page.locator("#modelCardRepo")).to_contain_text(attack)
    assert page.locator("#modelCardRepo a").count() == 0

    page.locator("#modelCardDialog").evaluate("(dialog) => dialog.close()")
    page.evaluate("showView('overview', true)")
    updates = {
        "newer": True,
        "latest": "1",
        "installed": "0",
        "url": "javascript:alert(1)",
        "engine": {
            "newer": True,
            "latest_supported": True,
            "latest": "2.8.1",
            "version": "2.8.0",
            "url": "javascript:alert(1)",
        },
    }
    page.route("**/api/updates**", lambda route: route.fulfill(json=updates))
    page.evaluate("refreshUpdates()")
    cards = page.locator("#updatesBanner .card")
    sync_api.expect(cards).to_have_count(2)
    assert cards.nth(0).locator("a").count() == 0
    assert cards.nth(1).locator("a").count() == 0
    updates["url"] = "https://ui.example/release"
    updates["engine"]["url"] = "https://engine.example/release"
    page.evaluate("refreshUpdates()")
    sync_api.expect(page.locator("#updatesBanner .card a")).to_have_count(2)
    assert page.locator("#updatesBanner .card a").evaluate_all("nodes => nodes.map(node => node.href)") == [
        "https://ui.example/release",
        "https://engine.example/release",
    ]

    page.evaluate(
        """() => renderResults(
          {answers: {q: {}}, usage: {input_tokens: '<img src=x onerror="window.pwned=1">',
            latency_ms: '<img src=x>', media: {images: '<img src=x>'}}},
          {model: 'comparison:host/model', state: '', questions: {q: {}}}
        )"""
    )
    assert page.locator("#results img").count() == 0
    assert page.locator("#results").inner_text().count("<img") == 3


def test_translation_plural_counts_in_browser(options_page):
    page = options_page
    counts = [0, 1, 2, 5, 12, 22]
    pairs = [
        ["{n} request", "{n} requests"],
        ["{n} error", "{n} errors"],
        ["{n} item", "{n} items"],
        ["{n} decision", "{n} decisions"],
    ]
    expected = {
        "en": [
            ["0 requests", "1 request", "2 requests", "5 requests", "12 requests", "22 requests"],
            ["0 errors", "1 error", "2 errors", "5 errors", "12 errors", "22 errors"],
            ["0 items", "1 item", "2 items", "5 items", "12 items", "22 items"],
            ["0 decisions", "1 decision", "2 decisions", "5 decisions", "12 decisions", "22 decisions"],
        ],
        "pl": [
            ["0 żądań", "1 żądanie", "2 żądania", "5 żądań", "12 żądań", "22 żądania"],
            ["0 błędów", "1 błąd", "2 błędy", "5 błędów", "12 błędów", "22 błędy"],
            ["0 elementów", "1 element", "2 elementy", "5 elementów", "12 elementów", "22 elementy"],
            ["0 decyzji", "1 decyzja", "2 decyzje", "5 decyzji", "12 decyzji", "22 decyzje"],
        ],
    }

    for language in ("en", "pl"):
        page.evaluate("(language) => localStorage.setItem('basal-ui.lang', language)", language)
        page.reload()
        page.wait_for_function("(language) => document.documentElement.lang === language", arg=language)
        rendered = page.evaluate(
            """({pairs, counts}) => pairs.map(([one, other]) =>
                counts.map(n => tp(n, one, other)))""",
            {"pairs": pairs, "counts": counts},
        )
        assert rendered == expected[language]


def test_batch_stop_help_is_in_batch(options_page):
    page = options_page
    assert page.locator("#batch #batchStopHelp").count() == 1
    assert page.locator("#playground #batchStopHelp").count() == 0


def test_global_shortcuts_ignore_open_dialog(options_page):
    page = options_page
    page.evaluate(
        """() => {
          window.shortcutSendCount=0;
          $('#sendButton').addEventListener('click',()=>window.shortcutSendCount++);
          $('#playground').hidden=false;
          $('#confirmDialog').showModal();
        }"""
    )
    page.keyboard.press("Alt+3")
    page.keyboard.press("?")
    page.keyboard.press("Control+Enter")
    assert page.evaluate("() => location.hash") == "#models"
    assert page.locator("#confirmDialog").evaluate("(node) => node.open")
    assert not page.locator("#shortcutsDialog").evaluate("(node) => node.open")
    assert page.evaluate("() => window.shortcutSendCount") == 0


def test_nested_api_failure_keeps_code_and_params(options_page):
    page = options_page
    page.route(
        "**/api/nested-failure",
        lambda route: route.fulfill(
            status=409,
            json={"detail": {"error": {"message": "nested failure", "code": "NESTED", "params": {"count": 3}}}},
        ),
    )
    result = page.evaluate(
        "() => api('/api/nested-failure').catch(error => ({code:error.code,params:error.params,message:error.message,detail:error.detail}))"
    )
    assert result["code"] == "NESTED"
    assert result["params"] == {"count": 3}
    assert result["detail"] == "nested failure"
    assert "nested failure" in result["message"]


def test_history_row_expands_and_closes_without_duplicate_fetch(options_page):
    page = options_page
    requests = []

    def history(route):
        route.fulfill(json={"request": {"state": "hello"}, "response": {"answer": "yes"}})

    page.on("request", lambda request: requests.append(request.url) if "decision-1" in request.url else None)
    page.route("**/api/history/decision-1", history)
    page.evaluate("() => {document.querySelector('#history').hidden=false}")
    with page.expect_request("**/api/history/decision-1"):
        page.evaluate(
            """() => {
              const host=document.querySelector('#historyTable');
              host.innerHTML='<table><tbody><tr class="history-row" data-history="decision-1"><td><button class="history-open"></button></td></tr></tbody></table>';
              window.testHistoryRow=host.querySelector('[data-history]');
              toggleHistory(window.testHistoryRow);
              toggleHistory(window.testHistoryRow);
            }"""
        )
    page.locator(".history-detail").wait_for()
    assert len(requests) == 1
    page.evaluate("() => toggleHistory(window.testHistoryRow)")
    assert page.locator(".history-detail").count() == 0
    assert len(requests) == 1


def test_loaded_row_focus_survives_ids_with_colons_and_disabled_restart(options_page):
    page = options_page
    result = page.evaluate(
        """() => {
          showView('manager/library',true);
          const model={id:'org:team:model',state:'ready',kind:'model',health:{reachable:true,running:0,queued:0},entry:{},options:{},media:[]};
          renderLoadedRows([model]);
          const button=document.querySelector('#loadedModels [data-unload]');
          button.focus();
          const before= {active:document.activeElement.outerHTML, loaded:$('#dashboard').hidden, button:button.outerHTML};
          renderLoadedRows([model]);
          const focusedUnload=document.activeElement.dataset.unload;
          document.querySelector('#loadedModels [data-restart]').focus();
          renderLoadedRows([{...model,state:'loading'}]);
          return {before,focusedUnload,container:document.activeElement===$('#loadedModels')};
        }"""
    )
    assert result["focusedUnload"] == "org:team:model", result
    assert result["container"]
    page.evaluate(
        """() => {
          window.actionRequests=[];
          const originalApi=window.api;
          window.api=(path,options={})=>{
            if(['/api/restart','/api/unload'].includes(path)){
              window.actionRequests.push({path,body:JSON.parse(options.body)});
              return new Promise(()=>{});
            }
            return originalApi(path,options);
          };
          renderLoadedRows([{id:'org:team:model',state:'ready',kind:'model',health:{reachable:true,running:0,queued:0},entry:{},options:{},media:[]}]);
          document.querySelector('#loadedModels [data-restart="org:team:model"]').click();
          renderLoadedRows([{id:'org:team:model',state:'ready',kind:'model',health:{reachable:true,running:0,queued:0},entry:{},options:{},media:[]}]);
          document.querySelector('#loadedModels [data-unload="org:team:model"]').click();
          renderLoadedRows([{id:'cascade:router',state:'ready',kind:'cascade',health:{reachable:true,running:0,queued:0},entry:{},options:{},media:[]}]);
          document.querySelector('#loadedModels [data-unload="cascade:router"]').click();
        }"""
    )
    assert page.evaluate("() => window.actionRequests") == [
        {"path": "/api/restart", "body": {"id": "org:team:model"}},
        {"path": "/api/unload", "body": {"id": "org:team:model"}},
        {"path": "/api/unload", "body": {"id": "cascade:router"}},
    ]


def test_manager_route_and_benchmark_selector_use_downloaded_ids(options_page):
    page = options_page
    page.route("**/api/modes*", lambda route: route.fulfill(json={"modes": []}))
    page.evaluate(
        """() => {
          modelData=[
            {id:'downloaded:unloaded',downloaded:true,kind:'local',family:'basal-2.0'},
            {id:'cascade:router',downloaded:true,kind:'cascade',family:'basal-2.0'}
          ];
          $('#benchmarkKind').value='modes';benchModelsSignature='';
          renderBenchmarkState(null,[]);
          modelData.push({id:'ready:loaded',downloaded:true,kind:'local',family:'basal-2.0'});
          $('#benchmarkKind').value='benchmark';benchModelsSignature='';
          renderBenchmarkState(null,[{id:'ready:loaded',kind:'local'},{id:'cascade:loaded',kind:'cascade'}]);
          window.standardBenchmarkIds=[...$('#benchmarkModel').options].map(option=>option.value);
          modelData=modelData.filter(model=>model.id!=='ready:loaded');
          $('#benchmarkKind').value='modes';benchModelsSignature='';
          renderBenchmarkState(null,[]);
          showView('#manager/benchmarks');
        }"""
    )
    assert page.locator("#benchmarkModel option").all_text_contents() == ["downloaded:unloaded"]
    assert page.locator("#manager-tab-benchmarks").get_attribute("aria-selected") == "true"
    assert page.evaluate("() => window.standardBenchmarkIds") == ["ready:loaded"]


def test_logs_poll_once_and_bound_rendered_lines(options_page):
    page = options_page
    calls = []

    def logs(route):
        calls.append(route.request.url)
        after = int(route.request.url.split("after=")[1].split("&")[0])
        lines = [] if after >= 1200 else [{"seq": index + 1, "ts": 1, "text": f"line-{index}"} for index in range(1200)]
        route.fulfill(json={"generation": "one", "sources": [{"id": "basal-ui", "state": "running"}], "lines": lines})

    page.route("**/api/logs?*", logs)
    page.evaluate(
        """() => {
          document.querySelector('#logs').hidden=false;
          window.activeLogTimers=new Set();
          const set=window.setTimeout.bind(window),clear=window.clearTimeout.bind(window);
          window.setTimeout=(fn,delay,...args)=>{const id=set(fn,delay,...args);if(delay===2000)activeLogTimers.add(id);return id;};
          window.clearTimeout=id=>{activeLogTimers.delete(id);return clear(id);};
        }"""
    )
    page.evaluate("() => Promise.all([loadLogs(),loadLogs()])")
    page.wait_for_function("() => document.querySelector('#logOutput').textContent.includes('line-1199')")
    assert page.evaluate("() => document.querySelector('#logOutput').textContent.split('\\n').length") <= 1001
    page.evaluate("() => loadLogs()")
    page.wait_for_function("() => typeof logTimer !== 'undefined' && logTimer !== null")
    assert page.evaluate("() => activeLogTimers.size") == 1
    assert page.locator("#logOutput").inner_text().count("line-1199") == 1
    page.evaluate("() => showView('models')")
    assert page.evaluate("() => logTimer === null && activeLogTimers.size === 0")
    assert len(calls) == 3


def test_schedules_refresh_only_when_batch_and_schedules_are_visible(options_page):
    page = options_page
    schedules = []
    schedule = {
        "id": "s1",
        "model": "m1",
        "input_dir": "/input",
        "output_dir": "/output",
        "pattern": "*.jsonl",
        "concurrency": 1,
        "interval": {"every_minutes": 60},
        "overwrite": False,
        "catch_up": False,
        "paused": False,
    }
    page.route(
        "**/api/schedules",
        lambda route: (schedules.append(route.request.url), route.fulfill(json={"schedules": [schedule]})),
    )
    page.evaluate(
        """() => {
          window.runRequests=0;
          const originalApi=window.api;
          window.api=async (url,...args)=>{
            if(String(url).includes('/runs')){
              window.runRequests++;
              if(window.runRequests===1)return new Promise(resolve=>window.resolveFirstRuns=resolve);
              return {runs:[{run_id:'r2',at:1,file:'new.jsonl',model:'m1',duration:1,rows:1,errors:0,output:'/out'}],next_cursor:null};
            }
            return originalApi(url,...args);
          };
          showView('#batch',true);
        }"""
    )
    with page.expect_response("**/api/schedules"):
        page.click("#batchSchedulesTab")
    page.wait_for_function("() => window.runRequests === 1")
    page.evaluate(
        """() => {
          showView('#models');
          document.dispatchEvent(new CustomEvent('app:status',{detail:{models:[]}}));
          window.resolveFirstRuns({runs:[],next_cursor:'older'});
        }"""
    )
    assert len(schedules) == 1
    assert page.locator("#scheduleList").inner_text() == ""
    with page.expect_response("**/api/schedules"):
        page.evaluate("() => showView('#batch',true)")
    page.locator(".schedule-run").wait_for()
    assert "new.jsonl" in page.locator("#scheduleList").inner_text()
    assert len(schedules) == 2
    assert page.evaluate("() => window.runRequests") == 2


def test_schedules_refresh_merges_paginated_runs_by_id_and_cursor(options_page):
    page = options_page
    schedules = []
    spec = {
        "id": "s1",
        "model": "m1",
        "input_dir": "/input",
        "output_dir": "/output",
        "pattern": "*.jsonl",
        "concurrency": 1,
        "interval": {"every_minutes": 60},
        "overwrite": False,
        "catch_up": False,
        "paused": False,
    }
    page.route(
        "**/api/schedules",
        lambda route: (schedules.append(route.request.url), route.fulfill(json={"schedules": [spec]})),
    )
    page.evaluate(
        """() => {
          window.runPage=0;
          const originalApi=window.api;
          const run=(run_id,file)=>({run_id,at:1,file,model:'m1',duration:1,rows:1,errors:0,output:'/out'});
          window.api=async (url,...args)=>{
            if(String(url).includes('/runs')){
              window.runPage++;
              if(window.runPage===1)return {runs:[run('r2','new.jsonl')],next_cursor:'older'};
              if(window.runPage===2)return {runs:[run('r1','old.jsonl')],next_cursor:'older2'};
              return {runs:[run('r2','new.jsonl')],next_cursor:'older'};
            }
            return originalApi(url,...args);
          };
          showView('#batch',true);
        }"""
    )
    with page.expect_response("**/api/schedules"):
        page.click("#batchSchedulesTab")
    page.locator('[data-action="more"][data-cursor="older"]').wait_for()
    page.locator('[data-action="more"][data-cursor="older"]').click()
    sync_api.expect(page.locator(".schedule-run")).to_have_count(2)
    page.evaluate(
        "() => {document.querySelector('#schedulePanelTitle').focus();document.dispatchEvent(new Event('batch:view'))}"
    )
    page.wait_for_function("() => window.runPage === 3")
    sync_api.expect(page.locator(".schedule-run")).to_have_count(2)
    assert page.locator('[data-action="more"]').get_attribute("data-cursor") == "older2"
    assert "old.jsonl" in page.locator("#scheduleList").inner_text()


def test_finetune_waits_for_catalog_and_reloads_once_on_terminal_job(options_page):
    page = options_page
    calls = []

    def finetune(route):
        calls.append(route.request.url)
        if len(calls) == 1:
            route.fulfill(json={"available": False, "models": ["saved-result-model", "other-result"], "results": []})
        else:
            route.fulfill(json={"available": False, "models": ["saved-result-model", "other-result"], "results": []})

    page.route("**/api/finetune*", finetune)
    page.add_init_script(
        """window.addEventListener('app:models',()=>document.dispatchEvent(new CustomEvent(
          'app:status',{detail:{jobs:{finetune:{started:'early-terminal',running:false,phase:'done'}}}}
        )),{once:true})"""
    )
    with page.expect_request("**/api/finetune"):
        page.reload()
    page.wait_for_function("() => document.querySelector('#finetuneModel').value === 'saved-result-model'")
    assert len(calls) == 2
    assert calls[0].endswith("/api/finetune")
    assert calls[1].endswith("/api/finetune?id=saved-result-model")
    with page.expect_response(lambda response: response.url.endswith("/api/finetune?id=other-result")):
        page.evaluate(
            """() => {
              const select=$('#finetuneModel');
              select.value='other-result';
              select.dispatchEvent(new Event('change'));
            }"""
        )
    assert len(calls) == 3
    assert calls[2].endswith("/api/finetune?id=other-result")


def test_addon_terminal_logs_are_fetched_once_and_disclosure_stays_open(options_page):
    page = options_page
    requests = []

    def logs(route):
        requests.append(route.request.url)
        after = int(route.request.url.split("after=")[1].split("&")[0])
        text = "running" if len(requests) == 1 else "final"
        route.fulfill(json={"generation": "addon", "lines": [{"seq": after + 1, "text": text}], "sources": []})

    page.route("**/api/logs?*", logs)
    page.route(
        "**/api/addons",
        lambda route: route.fulfill(
            json={
                "environment": {"python": "python", "version": "3.13"},
                "extras": [
                    {
                        "id": "sample",
                        "name": "Sample",
                        "installed": True,
                        "compatible": True,
                        "version": "1",
                        "source": "test",
                        "command": "install sample",
                    }
                ],
            }
        ),
    )
    page.evaluate(
        """async () => {
          document.querySelector('#backends').hidden=false;
          ensureAddonSection();
          addonInventory={environment:{python:'python',version:'3.13'},extras:[{id:'sample',name:'Sample',installed:true,compatible:true,version:'1',source:'test',command:'install sample'}]};
          statusCache={jobs:{'engine-addon':{started:'addon-1',running:true,phase:'install'}}};
          renderAddons();
          document.querySelector('#addonInventory details').open=true;
          await renderAddonJob(statusCache);
          window.runningAddonLogText=document.querySelector('#addonJob').innerText;
          statusCache={jobs:{'engine-addon':{started:'addon-1',running:false,phase:'done',result:{restart_required:true,extra:'sample'}}}};
          await renderAddonJob(statusCache);
          await renderAddonJob(statusCache);
        }"""
    )
    assert "running" in page.evaluate("() => window.runningAddonLogText")
    assert "final" in page.locator("#addonJob").inner_text()
    assert len(requests) == 2
    assert page.locator("#addonInventory details").get_attribute("open") == ""
    assert "python" in page.locator("#addonEnvironment").inner_text()


def test_choice_editor_revalidates_source_before_cost_remap(options_page):
    page = options_page
    result = page.evaluate(
        """() => {
          const card=document.createElement('div'),field=document.createElement('div'),source=document.createElement('textarea');
          field.className='qf';source.dataset.f='criteria';field.append(source);card.append(field);document.body.append(card);
          const editor=ChoiceEditor.mount(card,'act',{criteria:{yes:'Yes',no:'No'},costs:{yes:{yes:0,no:1},no:{yes:1,no:0}}});
          source.value='same: One\\nsame: Two';
          editor.syncFromSource();
          const invalid=editor.errors();
          source.value='yes: Yes\\nno: No';
          editor.syncFromSource();
          return {invalid,errors:editor.errors(),outcomes:editor.costOutcomes()};
        }"""
    )
    assert result["invalid"]
    assert result["errors"] == []
    assert result["outcomes"] == ["yes", "no"]


def test_request_code_preserves_score_labels_and_rejects_malformed_input(options_page):
    page = options_page
    result = page.evaluate(
        """() => {
          RequestCode.open();
          $('#editJsonToggle').checked=true;
          $('#playgroundModel').value='test-model';
          serveData={settings:{host:'127.0.0.1',port:8000,require_key:false}};
          $('#requestJson').value=JSON.stringify({model:'test-model',state:'state',questions:{q:{type:'score',instructions:'rate',criteria:['Low','High']}}});
          document.querySelector('#request-code-openai').click();
          $('#generateRequestCode').click();
          const snippet=document.querySelector('#requestCodeText').textContent;
          const start=snippet.indexOf("\\n{"), end=snippet.lastIndexOf("\\nBASAL_REQUEST");
          const body=start>=0&&end>start?JSON.parse(snippet.slice(start+1,end)):null;
          $('#requestJson').value=JSON.stringify({model:'test-model',state:'state',questions:{q:null}});
          document.querySelector('#generateRequestCode').click();
          return {labels:body?.questions[0].levels.map(level=>level.label),error:document.querySelector('#requestCodeNote').textContent,snippet};
        }"""
    )
    assert result["labels"] == ["Low", "High"], result
    assert "non-empty text instructions" in result["error"]


def test_backend_status_jobs_refresh_tests_at_completion(options_page):
    page = options_page
    polls = []

    def tests(route):
        polls.append(route.request.url)
        route.fulfill(json={"tests": []})

    page.route("**/api/backends/tests", tests)
    page.evaluate("() => {document.querySelector('#backends').hidden=false}")
    running = "{jobs:{'backend-test':{started:'test-1',running:true}}}"
    terminal = "{jobs:{'backend-test':{started:'test-1',running:false}}}"
    with page.expect_response("**/api/backends/tests"):
        page.evaluate(f"() => document.dispatchEvent(new CustomEvent('app:status',{{detail:{running}}}))")
    with page.expect_response("**/api/backends/tests"):
        page.evaluate(f"() => document.dispatchEvent(new CustomEvent('app:status',{{detail:{terminal}}}))")
    page.evaluate(f"() => document.dispatchEvent(new CustomEvent('app:status',{{detail:{terminal}}}))")
    assert len(polls) == 2
    new_terminal = "{jobs:{'backend-test':{started:'test-2',running:false}}}"
    with page.expect_response("**/api/backends/tests"):
        page.evaluate(f"() => document.dispatchEvent(new CustomEvent('app:status',{{detail:{new_terminal}}}))")
    assert len(polls) == 3
    restore_terminal = "{jobs:{'backend-restore':{started:'restore-1',running:false}}}"
    with page.expect_response("**/api/backends/tests"):
        page.evaluate(f"() => document.dispatchEvent(new CustomEvent('app:status',{{detail:{restore_terminal}}}))")
    page.evaluate(f"() => document.dispatchEvent(new CustomEvent('app:status',{{detail:{restore_terminal}}}))")
    assert len(polls) == 4


def test_viz_queues_latest_handoff_and_keyboard_uses_submit_handler(options_page):
    page = options_page
    page.route(
        "**/api/info",
        lambda route: route.fulfill(
            json={"model": "test", "device": "cpu", "dtype": "bf16", "layers": 1, "prompt_format": "test", "orders": 1}
        ),
    )
    page.route(
        "**/api/examples",
        lambda route: route.fulfill(
            json=[
                {
                    "file": "sample.jsonl",
                    "id": "sample",
                    "request": {
                        "model": "test",
                        "state": "state",
                        "questions": {"q": {"type": "choice", "instructions": "choose", "criteria": ["a", "b"]}},
                    },
                    "gold": {"q": "a"},
                }
            ]
        ),
    )
    page.goto(page.url.split("#", 1)[0] + "viz/")
    page.locator("#ex optgroup").wait_for(state="attached")
    page.wait_for_function("() => document.querySelector('#modelchip').textContent.includes('test · cpu')")
    page.evaluate(
        """() => {
          const fetch=window.fetch.bind(window);
          window.explainBodies=[];window.explainResolvers=[];
          window.fetch=(url,options={})=>{
            if(String(url).endsWith('api/explain')){
              window.explainBodies.push(JSON.parse(options.body));
              return new Promise(resolve=>window.explainResolvers.push(resolve));
            }
            return fetch(url,options);
          };
        }"""
    )
    page.evaluate(
        """() => {
          const request=state=>({model:state,state,questions:{q:{type:'choice',instructions:state,criteria:['a','b']}}});
          for(const state of ['first','second','third'])window.postMessage({request:request(state)},location.origin);
        }"""
    )
    page.wait_for_function("() => document.querySelector('#state').value === 'third'")
    page.wait_for_function("() => window.explainBodies.length === 1")
    assert page.evaluate("() => window.explainBodies[0].state") == "first"
    page.evaluate(
        """() => window.explainResolvers[0](new Response(
          JSON.stringify({questions:[],model:'test',total_ms:1}),
          {status:200,headers:{'Content-Type':'application/json'}}
        ))"""
    )
    page.wait_for_function("() => window.explainBodies.length === 2")
    assert page.evaluate("() => window.explainBodies[1].state") == "third"
    page.evaluate(
        """() => window.explainResolvers[1](new Response(
          JSON.stringify({questions:[],model:'test',total_ms:1}),
          {status:200,headers:{'Content-Type':'application/json'}}
        ))"""
    )
    sync_api.expect(page.locator("#go")).to_be_enabled()
    page.locator("#state").focus()
    page.keyboard.press("Control+Enter")
    page.wait_for_function("() => window.explainBodies.length === 3")
    assert page.evaluate("() => window.explainBodies[2].state") == "third"


def test_element_editor_keeps_pointer_handlers_after_keyboard_delete(options_page):
    page = options_page
    page.evaluate(
        """() => {
          const image=document.createElement('canvas');image.width=100;image.height=100;
          selectedMedia=[{kind:'image',data:image.toDataURL(),file:new File([],'test.png',{type:'image/png'})}];
          openElementsEditor(0);
        }"""
    )
    canvas = page.locator(".elements-dialog canvas")
    canvas.wait_for()
    page.locator(".elements-add").click()
    box = canvas.bounding_box()
    assert box
    page.mouse.move(box["x"] + 50, box["y"] + 50)
    page.mouse.down()
    page.mouse.move(box["x"] + 55, box["y"] + 55)
    page.keyboard.press("Delete")
    page.mouse.up()
    assert page.evaluate("() => typeof document.querySelector('.elements-dialog canvas').onpointerup === 'function'")
    page.mouse.move(box["x"] + 10, box["y"] + 10)
    page.mouse.down()
    page.mouse.move(box["x"] + 30, box["y"] + 30)
    page.evaluate(
        """() => document.querySelector('.elements-dialog canvas').dispatchEvent(
          new PointerEvent('pointercancel',{bubbles:true,pointerId:1})
        )"""
    )
    page.mouse.up()
    assert page.locator(".element-label-row").count() == 1
    assert page.locator(".element-label-row").count() == 1


def test_request_code_refuses_string_criteria_missing_media_and_nonstring_descriptions(options_page):
    page = options_page
    result = page.evaluate(
        """() => {
          $('#editJsonToggle').checked=true;
          serveData={settings:{host:'127.0.0.1',port:8000,require_key:false}};
          document.querySelector('#request-code-openai').click();
          const note=body=>{
            $('#requestJson').value=JSON.stringify(body);
            document.querySelector('#generateRequestCode').click();
            return document.querySelector('#requestCodeNote').textContent;
          };
          const base={model:'test-model',state:'state',questions:{q:{instructions:'choose',criteria:['a','b']}}};
          return [
            note({...base,questions:{q:{...base.questions.q,criteria:'a, b'}}}),
            note({...base,media:[{type:'image'}]}),
            note({...base,questions:{q:{instructions:'choose',criteria:{a:42,b:'second'}}}})
          ];
        }"""
    )
    assert all("cannot preserve" in message for message in result)


def test_elements_decode_before_append_and_save_stays_disabled_while_saving(options_page):
    page = options_page
    page.evaluate(
        """() => {
          selectedMedia=[{kind:'image',data:'%%%invalid%%%',file:new File([],'bad.png',{type:'image/png'})}];
          openElementsEditor(0);
        }"""
    )
    assert page.locator(".elements-dialog").count() == 0
    page.evaluate(
        """() => {
          const image=document.createElement('canvas');image.width=100;image.height=100;
          selectedMedia=[{kind:'image',data:image.toDataURL(),file:new File([],'test.png',{type:'image/png'})}];
          openElementsEditor(0);
        }"""
    )
    page.locator(".elements-dialog canvas").wait_for()
    page.locator(".elements-add").click()
    canvas = page.locator(".elements-dialog canvas")
    rect = canvas.bounding_box()
    assert rect
    page.mouse.move(rect["x"] + rect["width"] * 0.625, rect["y"] + rect["height"] * 0.625)
    page.mouse.down()
    page.mouse.move(rect["x"] + rect["width"] * 0.385, rect["y"] + rect["height"] * 0.385)
    page.mouse.up()
    disabled_during_save = page.evaluate(
        "() => {const button=document.querySelector('.elements-save');button.click();return button.disabled}"
    )
    assert disabled_during_save
    page.locator(".elements-dialog").wait_for(state="detached")
    geometry = page.evaluate("() => selectedMedia[0].elements.boxes['1']")
    x, y, width, height = geometry
    assert width >= 6 and height >= 6
    assert x >= 0 and y >= 0 and x + width <= 100 and y + height <= 100


def test_viz_handles_non_json_errors_empty_examples_and_clamped_meter(options_page):
    page = options_page
    page.route(
        "**/api/info",
        lambda route: route.fulfill(
            json={"model": "test", "device": "cpu", "dtype": "bf16", "layers": 1, "prompt_format": "test", "orders": 1}
        ),
    )
    page.route("**/api/examples", lambda route: route.fulfill(json=[]))
    page.route("**/api/explain", lambda route: route.fulfill(status=500, body="plain server failure"))
    page.goto(page.url.split("#", 1)[0] + "viz/")
    page.wait_for_function("() => document.querySelector('#modelchip').textContent.includes('test · cpu')")
    assert "test · cpu" in page.locator("#modelchip").inner_text()
    page.evaluate(
        """() => window.postMessage({request:{model:'test',state:'state',questions:{q:{type:'choice',instructions:'choose',criteria:['a','b']}}}},location.origin)"""
    )
    page.locator(".err").wait_for()
    assert "plain server failure" in page.locator(".err").inner_text()
    assert page.locator("#ex optgroup").count() == 0
    width = page.evaluate(
        """() => {
          const question={options:['a','b'],answer:{confidence:1.5,index:0,score:1.5},thresholds:{'0.01':0.9,'0.05':0.7},type:'choice'};
          return decisionView(question,{color:'red'}).querySelector('.fill').style.width;
        }"""
    )
    assert width == "100%"


def test_status_polling_survives_failed_model_load(options_page):
    page = options_page
    status_calls = []
    page.route("**/api/status", lambda route: (status_calls.append(route.request.url), route.continue_()))
    page.route(
        "**/api/load",
        lambda route: route.fulfill(status=503, json={"detail": "expected load failure"}),
    )
    page.evaluate("() => {refreshSeconds=1}")
    with page.expect_response("**/api/status"):
        page.evaluate("() => showView('dashboard',true)")
    baseline = len(status_calls)
    with page.expect_response("**/api/status"):
        page.evaluate("() => loadModel('missing-model')")
    assert len(status_calls) == baseline + 1
    with page.expect_response("**/api/status", timeout=5000):
        pass
    assert len(status_calls) == baseline + 2
    page.route(
        "**/api/models/options*",
        lambda route: route.fulfill(
            status=503 if route.request.method == "PUT" else 200,
            json={"detail": "expected options failure"}
            if route.request.method == "PUT"
            else {
                "options": {},
                "defaults": {},
                "saved": False,
                "unavailable": {},
                "modes": [{"mode": "eager", "default": True, "available": True}],
            },
        ),
    )
    page.evaluate("() => openLoadOptions('missing-model')")
    page.locator("#loadOptions[open]").wait_for()
    page.locator("#optionsRemember").check()
    with page.expect_response("**/api/status"):
        page.locator("#optionsApply").click()
    assert "expected options failure" in page.locator("#optionsError").inner_text()
    with page.expect_response("**/api/status", timeout=5000):
        pass


def test_schedules_ignore_second_submit_and_keep_editing_after_failed_delete(options_page):
    page = options_page
    schedules = []
    deletes = []
    page.route(
        "**/api/schedules",
        lambda route: (
            schedules.append(route.request.method),
            route.fulfill(
                json={
                    "schedules": [
                        {
                            "id": "s1",
                            "model": "m1",
                            "input_dir": "/input",
                            "output_dir": "/output",
                            "pattern": "*.jsonl",
                            "concurrency": 1,
                            "interval": {"every_minutes": 60},
                            "overwrite": False,
                            "catch_up": False,
                            "paused": False,
                        }
                    ]
                }
            )
            if route.request.method == "GET"
            else route.fulfill(json={}),
        ),
    )
    page.route("**/api/schedules/*/runs", lambda route: route.fulfill(json={"runs": [], "next_cursor": None}))
    page.route("**/api/paths/check", lambda route: route.fulfill(json={"ok": True}))
    page.route(
        "**/api/schedules/s1",
        lambda route: (deletes.append(True), route.fulfill(status=500, json={"detail": "delete failed"})),
    )
    page.evaluate(
        """() => {
          statusCache={models:[{id:'m1',state:'ready',kind:'local'}]};
          document.dispatchEvent(new CustomEvent('app:status',{detail:{models:statusCache.models}}));
          showView('#batch',true);
        }"""
    )
    page.click("#batchSchedulesTab")
    page.wait_for_function("() => !document.querySelector('#schedulePanel').hidden")
    page.locator("#scheduleList").wait_for(state="attached")
    page.locator("#scheduleList [data-action=edit]").wait_for()
    page.locator("#scheduleFormTitle").wait_for()
    page.evaluate(
        """() => {
          const form=document.querySelector('#scheduleForm');
          document.querySelector('#scheduleInputDir').value='/input';
          document.querySelector('#scheduleOutputDir').value='/output';
          form.requestSubmit();
          form.requestSubmit();
        }"""
    )
    page.wait_for_function("() => document.querySelector('#scheduleForm button[type=submit]').disabled === false")
    assert schedules.count("POST") == 1
    page.locator("#scheduleList [data-action=edit]").wait_for()
    page.click("#scheduleList [data-action=edit]")
    assert page.locator("#scheduleFormTitle").inner_text() == "Edit schedule"
    page.click("#scheduleList [data-action=delete]")
    page.click("#confirmAccept")
    page.locator("#scheduleError").wait_for(state="visible")
    assert deletes
    assert page.locator("#scheduleFormTitle").inner_text() == "Edit schedule"


def test_loaded_rows_reconcile_from_empty_to_many_with_bound_actions(options_page):
    """One status tick that introduces several rows renders them all with working actions (keyed reconciliation)."""
    page = options_page
    result = page.evaluate(
        """() => {
          showView('manager/library',true);
          window.actionRequests=[];
          const originalApi=window.api;
          window.api=(path,options={})=>{
            if(['/api/restart','/api/unload'].includes(path)){
              window.actionRequests.push({path,body:JSON.parse(options.body)});
              return new Promise(()=>{});
            }
            return originalApi(path,options);
          };
          const row=(id,state)=>({id,state,kind:'model',health:{reachable:true,running:0,queued:0},entry:{},options:{},media:[]});
          renderLoadedRows([]);
          renderLoadedRows([row('org:a','ready'),row('org:b','ready')]);
          const rowsAfterInsert=[...document.querySelectorAll('#loadedModels .model-row')].map(node=>node.querySelector('strong').textContent);
          for(const id of ['org:a','org:b'])document.querySelector(`#loadedModels [data-unload="${id}"]`).click();
          renderLoadedRows([row('org:b','ready')]);
          document.querySelector('#loadedModels [data-unload="org:b"]').click();
          let dispatched=false;
          window.addEventListener('app:status',()=>{dispatched=true;},{once:true});
          window.dispatchEvent(new CustomEvent('app:status',{detail:{}}));
          return {rowsAfterInsert,remaining:document.querySelectorAll('#loadedModels .model-row').length,dispatched};
        }"""
    )
    assert result["rowsAfterInsert"] == ["org:a", "org:b"], result
    assert result["remaining"] == 1 and result["dispatched"], result
    assert page.evaluate("() => window.actionRequests") == [
        {"path": "/api/unload", "body": {"id": "org:a"}},
        {"path": "/api/unload", "body": {"id": "org:b"}},
        {"path": "/api/unload", "body": {"id": "org:b"}},
    ]


def test_boot_renders_views_without_script_errors(options_server):
    """Decision Tools is available to app.js before the first status renders; no view throws on a status tick."""
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(viewport={"width": 1280, "height": 900}, service_workers="block")
        context.route_web_socket("**/*", lambda ws: ws.close())
        context.route(
            "**/*",
            lambda route: route.continue_() if route.request.url.startswith(options_server + "/") else route.abort(),
        )
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(options_server + "/#playground")
            page.wait_for_function(
                "() => typeof DecisionTools !== 'undefined' && typeof statusCache !== 'undefined' && statusCache"
            )
            for view in (
                "dashboard",
                "manager/library",
                "playground",
                "history",
                "backends",
                "batch",
                "api",
                "logs",
                "settings",
            ):
                page.evaluate("view => showView(view, true)", view)
                page.evaluate("() => { refreshStatus(); return true; }")  # not awaited: the poll resolves on its own
            page.wait_for_function("() => typeof DecisionTools !== 'undefined'")
            assert page.locator("body").inner_text().count("DecisionTools is not defined") == 0
        finally:
            context.close()
            browser.close()
    assert errors == []


def test_viz_page_loads_i18n_without_the_shared_namespace(options_server):
    """/viz loads i18n.js on its own (no shared.js): the page must keep its translation helpers and stay error-free."""
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(service_workers="block")
        context.route(
            "**/*",
            lambda route: route.continue_() if route.request.url.startswith(options_server + "/") else route.abort(),
        )
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(options_server + "/viz/")
            page.wait_for_load_state("load")
            helpers = page.evaluate("() => [typeof t, typeof translateStatic, typeof window.BasalUI]")
        finally:
            context.close()
            browser.close()
    assert helpers == ["function", "function", "undefined"], helpers
    assert errors == []
