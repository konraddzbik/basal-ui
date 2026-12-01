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
