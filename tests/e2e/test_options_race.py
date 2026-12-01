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
    page.evaluate("() => document.querySelector('#shortcutsDialog').showModal()")
    page.keyboard.press("Alt+3")
    assert page.evaluate("() => location.hash") == "#models"
    sync_api.expect(page.locator("#shortcutsDialog")).to_be_visible()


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
        "() => api('/api/nested-failure').catch(error => ({code:error.code,params:error.params,message:error.message}))"
    )
    assert result["code"] == "NESTED"
    assert result["params"] == {"count": 3}
    assert "nested failure" in result["message"]


def test_history_row_expands_and_closes_without_duplicate_fetch(options_page):
    page = options_page
    requests = []
    page.route(
        "**/api/history/decision-1",
        lambda route: (
            requests.append(route.request.url),
            route.fulfill(json={"request": {"state": "hello"}, "response": {"answer": "yes"}}),
        ),
    )
    page.evaluate("() => {document.querySelector('#history').hidden=false}")
    page.evaluate(
        """() => {
          const host=document.querySelector('#historyTable');
          host.innerHTML='<table><tbody><tr class="history-row" data-history="decision-1"><td><button class="history-open"></button></td></tr></tbody></table>';
          window.testHistoryRow=host.querySelector('[data-history]');
          toggleHistory(window.testHistoryRow);
        }"""
    )
    page.locator(".history-detail").wait_for()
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
          showView('#manager/benchmarks');
        }"""
    )
    assert page.locator("#benchmarkModel option").all_text_contents() == ["downloaded:unloaded"]
    assert page.locator("#manager-tab-benchmarks").get_attribute("aria-selected") == "true"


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
    assert len(calls) <= 3


def test_schedules_refresh_only_when_batch_and_schedules_are_visible(options_page):
    page = options_page
    schedules = []
    runs = []
    page.expose_function("scheduleRequestCount", lambda: len(schedules))
    page.route(
        "**/api/schedules", lambda route: (schedules.append(route.request.url), route.fulfill(json={"schedules": []}))
    )
    page.route(
        "**/api/schedules/*/runs", lambda route: (runs.append(route.request.url), route.fulfill(json={"runs": []}))
    )
    page.evaluate("() => showView('#batch',true)")
    page.locator("#batchSchedulesTab").wait_for()
    page.click("#batchSchedulesTab")
    page.wait_for_function("() => document.querySelector('#schedulePanel').hidden === false")
    baseline = len(schedules)
    page.evaluate(
        """() => {
          showView('#models');
          document.dispatchEvent(new CustomEvent('app:status',{detail:{models:[]}}));
        }"""
    )
    assert len(schedules) == baseline
    page.evaluate("() => showView('#batch',true)")
    page.wait_for_function(f"async () => await window.scheduleRequestCount() > {baseline}")
    assert not runs


def test_finetune_waits_for_catalog_and_reloads_once_on_terminal_job(options_page):
    page = options_page
    calls = []
    page.expose_function("finetuneCallCount", lambda: len(calls))

    def finetune(route):
        calls.append(route.request.url)
        route.fulfill(json={"available": False, "models": [], "results": []})

    page.route("**/api/finetune*", finetune)
    page.reload()
    page.wait_for_function("() => modelData.length > 0")
    page.evaluate("() => document.dispatchEvent(new CustomEvent('app:models',{detail:modelData}))")
    page.wait_for_function("async () => modelData.length > 0 && await window.finetuneCallCount() > 0")
    assert len(calls) == 1
    page.evaluate(
        """() => document.dispatchEvent(new CustomEvent('app:status',{detail:{jobs:{finetune:{started:'done-1',running:false,phase:'done'}}}}))"""
    )
    page.wait_for_function("async () => await window.finetuneCallCount() === 2")
    page.evaluate(
        """() => document.dispatchEvent(new CustomEvent('app:status',{detail:{jobs:{finetune:{started:'done-1',running:false,phase:'done'}}}}))"""
    )
    assert len(calls) == 2


def test_addon_terminal_logs_are_fetched_once_and_disclosure_stays_open(options_page):
    page = options_page
    requests = []

    def logs(route):
        requests.append(route.request.url)
        after = int(route.request.url.split("after=")[1].split("&")[0])
        lines = [{"seq": after + 1, "text": "running"}, {"seq": after + 2, "text": "final"}]
        route.fulfill(json={"generation": "addon", "lines": lines, "sources": []})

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
          statusCache={jobs:{'engine-addon':{started:'addon-1',running:false,phase:'done',result:{restart_required:true,extra:'sample'}}}};
          await renderAddonJob(statusCache);
          await renderAddonJob(statusCache);
        }"""
    )
    assert "final" in page.locator("#addonJob").inner_text()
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
          return {errors:editor.errors(),outcomes:editor.costOutcomes()};
        }"""
    )
    assert result["errors"]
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
    page.expose_function("backendPollCount", lambda: len(polls))
    page.route(
        "**/api/backends/tests",
        lambda route: (polls.append(route.request.url), route.fulfill(json={"tests": []})),
    )
    page.evaluate(
        """() => {
          document.querySelector('#backends').hidden=false;
          document.dispatchEvent(new CustomEvent('app:status',{detail:{jobs:{'backend-test':{running:true}}}}));
        }"""
    )
    page.wait_for_function("async () => await window.backendPollCount() === 1")
    page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('app:status',{detail:{jobs:{'backend-test':{running:false}}}}))"
    )
    page.wait_for_function("async () => await window.backendPollCount() === 2")
    assert len(polls) == 2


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
                    "gold": None,
                }
            ]
        ),
    )
    held = []
    posted = []

    def explain(route):
        posted.append(route.request.post_data_json)
        if len(held) < 2:
            held.append(route)
        else:
            route.fulfill(json={"questions": [], "model": "test", "total_ms": 1})

    page.route("**/api/explain", explain)
    page.expose_function("explainCount", lambda: len(posted))
    page.expose_function("heldExplainCount", lambda: len(held))
    page.goto(page.url.split("#", 1)[0] + "viz/")
    page.wait_for_function("() => document.querySelector('#ex optgroup')")
    page.evaluate(
        """() => {
          const first={model:'one',state:'first',questions:{q:{type:'choice',instructions:'first',criteria:['a','b']}}};
          const second={model:'two',state:'second',questions:{q:{type:'choice',instructions:'second',criteria:['a','b']}}};
          window.postMessage({request:first},location.origin);
          window.postMessage({request:second},location.origin);
        }"""
    )
    page.wait_for_function("async () => await window.explainCount() === 1")
    assert len(held) == 1
    held[0].fulfill(json={"questions": [], "model": "test", "total_ms": 1})
    page.wait_for_function("async () => await window.heldExplainCount() === 2")
    assert len(held) == 2
    held[1].fulfill(json={"questions": [], "model": "test", "total_ms": 1})
    page.wait_for_function("() => document.querySelector('#go').disabled === false")
    assert posted[0]["state"] == "first"
    assert posted[1]["state"] == "second"
    page.locator("#state").fill("keyboard")
    page.keyboard.press("Control+Enter")
    page.wait_for_function("async () => await window.explainCount() === 3")
    assert posted[2]["state"] == "keyboard"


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
    page.mouse.up()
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
    page.expose_function("statusCallCount", lambda: len(status_calls))
    page.route("**/api/status", lambda route: (status_calls.append(route.request.url), route.continue_()))
    page.route(
        "**/api/load",
        lambda route: route.fulfill(status=503, json={"detail": "expected load failure"}),
    )
    page.evaluate("() => {refreshSeconds=1; showView('dashboard',true)}")
    page.wait_for_function("async () => await window.statusCallCount() > 0")
    baseline = len(status_calls)
    page.evaluate("() => loadModel('missing-model')")
    page.wait_for_function("async baseline => await window.statusCallCount() > baseline", arg=baseline)
    page.wait_for_function(
        "async baseline => await window.statusCallCount() > baseline + 1", arg=baseline, timeout=10000
    )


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
