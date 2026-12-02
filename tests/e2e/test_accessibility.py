"""Browser regressions for focus, ARIA state, and focus retention without model weights."""

import socket
import threading
import time

import pytest
import uvicorn

from basal_ui import catalog, settings
from basal_ui.app import create_app

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def accessibility_page(tmp_path, monkeypatch):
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
        base = f"http://127.0.0.1:{sock.getsockname()[1]}"
        with sync_api.sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            context = browser.new_context(viewport={"width": 1280, "height": 900}, service_workers="block")
            context.route_web_socket("**/*", lambda ws: ws.close())
            context.route(
                "**/*", lambda route: route.continue_() if route.request.url.startswith(base + "/") else route.abort()
            )
            page = context.new_page()
            page.set_default_timeout(5000)
            page.route(
                "**/api/serve",
                lambda route: route.fulfill(
                    json={
                        "settings": {
                            "enabled": False,
                            "host": "127.0.0.1",
                            "port": 8000,
                            "require_key": False,
                            "max_len": 2048,
                            "cors_origins": [],
                            "log_decisions": "",
                            "mcp": False,
                        },
                        "mcp_available": False,
                        "mcp_hint": "",
                        "keys": [],
                        "auto_load": False,
                    }
                ),
            )
            page.route(
                "**/api/mcp/tools",
                lambda route: route.fulfill(json={"tools": [{"name": "conflict", "description": "A test tool"}]}),
            )
            page.route(
                "**/api/logs*",
                lambda route: route.fulfill(
                    json={"sources": [{"id": "basal-ui", "state": "running"}], "lines": [], "generation": "test"}
                ),
            )
            page.goto(base + "/#api")
            page.locator("#connectTabs [data-connect]").first.wait_for()
            yield page
            context.close()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(20)
        sock.close()
        assert not thread.is_alive()


def test_connect_tabs_follow_roving_tab_keyboard_pattern(accessibility_page):
    page = accessibility_page
    errors = []
    page.on(
        "pageerror", lambda error: errors.append(str(error))
    )  # a key press before /api/serve answered must not throw
    tabs = page.locator("#connectTabs [role=tab]")
    tabs.first.focus()
    page.keyboard.press("ArrowRight")
    assert page.evaluate("document.activeElement.dataset.connect") == "python"
    assert page.evaluate("document.activeElement.tabIndex") == 0
    assert page.locator("#connectPanelPython").get_attribute("role") == "tabpanel"
    assert page.locator("#connectTabPython").get_attribute("aria-controls") == "connectPanelPython"
    page.keyboard.press("End")
    assert page.evaluate("document.activeElement.dataset.connect") == "litellm"
    page.keyboard.press("Home")
    assert page.evaluate("document.activeElement.dataset.connect") == "curl"
    assert errors == []


def test_manager_layout_and_outline_actions_keep_shared_styles(accessibility_page):
    styles = accessibility_page.evaluate("""() => {
      const fixture = document.createElement('div');
      fixture.innerHTML = '<div class="manager-fields"><label class="manager-field">Field <input type="text"></label><label><input id="calStrict" type="checkbox"></label></div><button class="outline-action" type="button">Action</button>';
      document.body.append(fixture);
      const read = selector => getComputedStyle(fixture.querySelector(selector));
      const checkbox = read('#calStrict'), action = read('.outline-action');
      const expected = ['--line', '--white', '--ink'].map(token => {
        const swatch = document.createElement('span'); swatch.style.color = `var(${token})`; document.body.append(swatch);
        const value = getComputedStyle(swatch).color; swatch.remove(); return value;
      });
      return {
        managerFields: read('.manager-fields').display,
        managerField: read('.manager-field').display,
        checkbox: [checkbox.width, checkbox.height],
        action: [action.display, action.gap, action.borderTopColor, action.backgroundColor, action.color],
        expected
      };
    }""")
    assert styles["managerFields"] == "grid"
    assert styles["managerField"] == "grid"
    assert styles["checkbox"] == ["16px", "16px"]
    assert styles["action"] == ["inline-flex", "7px", *styles["expected"]]


def test_theme_focus_ring_and_password_time_control_borders(accessibility_page):
    page = accessibility_page
    for theme, skin in (("light", "green"), ("dark", "green"), ("dark", "orange")):
        page.evaluate(
            "([theme, skin]) => { document.documentElement.dataset.theme = theme; document.documentElement.dataset.skin = skin; }",
            [theme, skin],
        )
        for view, selector in (("api", "#servePort"), ("history", "#historySearch")):
            page.evaluate("view => showView(view)", view)
            page.locator(selector).focus()
            result = page.evaluate("""() => {
              const style = getComputedStyle(document.activeElement);
              const color = value => { const node = document.createElement('span'); node.style.color = value; document.body.append(node); const resolved = getComputedStyle(node).color; node.remove(); return resolved.match(/[\\d.]+/g).slice(0, 3).map(Number); };
              const lum = value => color(value).map(x => { x /= 255; return x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4; }).reduce((sum, x, i) => sum + x * [.2126, .7152, .0722][i], 0);
              const ring = lum(style.outlineColor), surfaces = ['--paper', '--white'].map(token => lum(getComputedStyle(document.documentElement).getPropertyValue(token)));
              return { visible: style.outlineStyle === 'solid' && parseFloat(style.outlineWidth) >= 2, ratios: surfaces.map(surface => (Math.max(ring, surface) + .05) / (Math.min(ring, surface) + .05)) };
            }""")
            assert result["visible"]
            assert min(result["ratios"]) >= 3
        page.evaluate("document.querySelector('.mcp-dialog').showModal()")
        page.locator("#mcp-url").focus()
        focus = page.evaluate("""() => {
          const style = getComputedStyle(document.activeElement);
          const color = value => { const node = document.createElement('span'); node.style.color = value; document.body.append(node); const resolved = getComputedStyle(node).color; node.remove(); return resolved.match(/[\\d.]+/g).slice(0, 3).map(Number); };
          const lum = value => color(value).map(x => { x /= 255; return x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4; }).reduce((sum, x, i) => sum + x * [.2126, .7152, .0722][i], 0);
          const ring = lum(style.outlineColor), surfaces = ['--paper', '--white'].map(token => lum(getComputedStyle(document.documentElement).getPropertyValue(token)));
          return { visible: style.outlineStyle === 'solid' && parseFloat(style.outlineWidth) >= 2, ratios: surfaces.map(surface => (Math.max(ring, surface) + .05) / (Math.min(ring, surface) + .05)) };
        }""")
        assert focus["visible"] and min(focus["ratios"]) >= 3
        borders = page.evaluate("""() => {
          const color = value => { const node = document.createElement('span'); node.style.color = value; document.body.append(node); const resolved = getComputedStyle(node).color; node.remove(); return resolved.match(/[\\d.]+/g).slice(0, 3).map(Number); };
          const lum = value => color(value).map(x => { x /= 255; return x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4; }).reduce((sum, x, i) => sum + x * [.2126, .7152, .0722][i], 0);
          const root = getComputedStyle(document.documentElement);
          const swatch = document.createElement('span'); swatch.style.color = 'var(--control-border)'; document.body.append(swatch);
          const border = getComputedStyle(swatch).color; swatch.remove();
          const surfaces = ['--paper', '--white'].map(token => root.getPropertyValue(token));
          return ['#servePort', '#historySearch', '#mcp-url', '#mcp-token', '#scheduleDaily'].map(selector => {
            const actual = getComputedStyle(document.querySelector(selector)).borderTopColor;
            const ratio = (first, second) => { const a = lum(first), b = lum(second); return (Math.max(a, b) + .05) / (Math.min(a, b) + .05); };
            return { selector, actual, border, ratios: surfaces.map(surface => ratio(actual, surface)) };
          });
        }""")
        assert all(result["actual"] == result["border"] and min(result["ratios"]) >= 3 for result in borders), borders
        page.emulate_media(forced_colors="active")
        page.locator("#mcp-url").focus()
        assert page.evaluate("getComputedStyle(document.activeElement).outlineColor !== 'rgba(0, 0, 0, 0)'")
        page.emulate_media(forced_colors="none")
        page.keyboard.press("Escape")


def test_exposure_history_and_switch_states_are_announced(accessibility_page):
    page = accessibility_page
    page.locator("#serveLan").click()
    assert page.locator("#serveLan").get_attribute("aria-pressed") == "true"
    assert page.locator("#serveLoopback").get_attribute("aria-pressed") == "false"
    page.evaluate("showView('history')")
    page.locator('#historySource [data-source="api"]').click()
    assert page.locator('#historySource [data-source="api"]').get_attribute("aria-pressed") == "true"
    page.evaluate("showView('logs')")
    page.locator('#logSources [data-logsource="basal-ui"]').wait_for()
    assert page.locator("#logSources").get_attribute("role") == "group"
    assert page.locator('#logSources [data-logsource="basal-ui"]').get_attribute("aria-pressed") == "true"
    page.evaluate("showView('models')")
    page.locator("#allModelsTab").click()
    toggle = page.locator("#olderToggle")
    toggle.check()
    assert toggle.get_attribute("role") == "switch"
    assert toggle.get_attribute("aria-checked") == "true"


def test_choice_editor_add_remove_and_move_keep_focus(accessibility_page):
    page = accessibility_page
    page.evaluate("showView('playground')")
    page.locator("#playgroundForm").evaluate("form => { form.disabled = false; }")
    page.evaluate(
        "addQuestion('focus-choice', {type: 'choice', instructions: '', criteria: {first: 'First', second: 'Second'}})"
    )
    editor = page.locator(".choice-editor").last
    first_move = editor.locator(".choice-editor-row").nth(0).locator('[data-direction="1"]')
    first_move.click()
    assert page.evaluate("document.activeElement.classList.contains('choice-editor-key')")
    assert page.evaluate("document.activeElement.value") == "first"
    page.locator("#addQuestion").focus()
    editor.locator(".choice-editor-add").click()
    assert page.evaluate("document.activeElement.classList.contains('choice-editor-key')")
    assert page.evaluate("document.activeElement.getAttribute('aria-invalid')") == "true"
    editor.locator(".choice-editor-row").last.locator(".choice-editor-remove").click()
    assert page.evaluate("document.activeElement.classList.contains('choice-editor-key')")


def test_mcp_checkbox_toggle_keeps_node_and_clears_name_clash(accessibility_page):
    page = accessibility_page
    page.evaluate("showView('playground')")
    page.locator("#playgroundForm").evaluate("form => { form.disabled = false; }")
    page.evaluate("""() => {
      addQuestion('mcp-focus', {type: 'tool', instructions: 'test', tools: []});
      const extra = document.querySelector('.question:last-child [data-extra]');
      extra.dataset.extra = 'conflict'; extra.checked = true;
    }""")
    page.locator(".question:last-child .mcp-open").click()
    page.locator("#mcp-import").click()
    checkbox = page.locator('#mcp-list input[type="checkbox"]')
    checkbox.wait_for()
    sync_api.expect(page.locator("#mcp-error")).to_contain_text("clashes")
    page.evaluate("window.mcpCheckbox = document.querySelector('#mcp-list input[type=checkbox]')")
    status_before = page.locator("#mcp-status").inner_text()
    assert page.locator("#mcp-apply").is_disabled()
    checkbox.uncheck()
    assert page.evaluate("document.activeElement === document.querySelector('#mcp-list input[type=checkbox]')")
    assert page.evaluate("window.mcpCheckbox === document.querySelector('#mcp-list input[type=checkbox]')")
    assert page.locator("#mcp-status").inner_text() != status_before
    assert page.locator("#mcp-apply").is_enabled()
    sync_api.expect(page.locator("#mcp-error")).to_be_empty()


def test_backend_status_updates_keep_disclosures_and_focused_actions(accessibility_page):
    page = accessibility_page
    page.evaluate("showView('backends')")
    page.evaluate("""() => {
      ensureAddonSection();
      addonInventoryMarkup = null;
      addonInventory = {environment: {}, extras: [{id:'test-extra', name:'Test extra', installed:false, compatible:true, reason:'Available', version:'1', source:'test', command:'install'}]};
      renderAddons();
      const details = document.querySelector('#addonInventory details'); details.open = true;
      document.querySelector('[data-addon-install]').focus();
      addonInventory.extras[0].reason = 'Still available'; renderAddons();
    }""")
    assert page.evaluate("document.activeElement.matches('[data-addon-install]')")
    assert page.locator("#addonInventory details").evaluate("node => node.open")
    page.evaluate(
        "renderBackendTests([{id:'job-1',backend:'Backend',mode:'local',model:'model',status:'starting',stopped_models:[],restoring:false}])"
    )
    page.locator('[data-backend-cancel="job-1"]').focus()
    page.evaluate(
        "renderBackendTests([{id:'job-1',backend:'Backend',mode:'local',model:'model',status:'restoring',stopped_models:[],restoring:true}])"
    )
    assert page.evaluate("document.activeElement.matches('[data-backend-cancel]')")


def test_element_box_selection_and_deletion_keep_focus_and_pressed_state(accessibility_page):
    page = accessibility_page
    page.evaluate("showView('playground')")
    page.evaluate("""() => {
      const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC';
      selectedMedia = [{kind:'image', file:new File([], 'test.png', {type:'image/png'}), data:`data:image/png;base64,${png}`}];
      openElementsEditor(0);
    }""")
    page.locator(".elements-dialog canvas:not([hidden])").wait_for()
    add = page.locator(".elements-add")
    add.click()
    select = page.locator(".element-label-row [data-select]")
    assert select.get_attribute("aria-pressed") == "true"
    select.click()
    assert select.get_attribute("aria-pressed") == "true"
    page.locator(".element-label-row [data-delete]").click()
    assert page.evaluate("document.activeElement.matches('.elements-add')")


def test_choice_editor_repeated_enter_keeps_moving_the_option(accessibility_page):
    page = accessibility_page
    page.evaluate("showView('playground')")
    # the boot loads (settings, models, examples, status, serve) re-render the Playground: let them finish first
    page.wait_for_function("() => typeof initialLoading !== 'undefined' && !initialLoading")
    page.evaluate(
        """() => {
          // No model is loaded in this harness: every status poll would disable the Playground form again.
          refreshStatus = () => {};
          statusCache = {...statusCache, models: [{id: 'm1', state: 'ready', kind: 'model', health: {reachable: true, running: 0, queued: 0}, entry: {}, options: {}, media: []}]};
          renderStatus(statusCache);
          addQuestion('repeat-move', {type: 'choice', instructions: '', criteria: {first: 'First', second: 'Second', third: 'Third'}});
        }"""
    )
    editor = page.locator(".choice-editor").last
    # renderStatus re-renders the Playground cards on a later frame: settle, then focus the button that is in the
    # document now (the locator's node may already be detached)
    focused = page.evaluate(
        """() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => {
          const editor = [...document.querySelectorAll('.choice-editor')].pop();
          const button = editor.querySelector('.choice-editor-row [data-direction="1"]');
          button.focus();
          resolve(document.activeElement === button);
        })))"""
    )
    assert focused, "the move button must hold focus before the key presses"
    page.keyboard.press("Enter")
    assert page.evaluate("document.activeElement.matches('.choice-editor-move[data-direction=\"1\"]')")
    page.keyboard.press("Enter")
    keys = editor.locator(".choice-editor-key").evaluate_all("(inputs) => inputs.map(input => input.value)")
    assert keys == ["second", "third", "first"]
    assert page.evaluate(
        "document.activeElement.matches('.choice-editor-key') && document.activeElement.value === 'first'"
    )


def test_elements_canvas_selection_synchronizes_pressed_state_before_delete(accessibility_page):
    page = accessibility_page
    page.evaluate("showView('playground')")
    page.evaluate("""() => {
      const source = document.createElement('canvas');
      source.width = source.height = 100;
      const data = source.toDataURL('image/png');
      selectedMedia = [{kind: 'image', file: new File([], 'test.png', {type: 'image/png'}), data}];
      openElementsEditor(0);
    }""")
    page.locator(".elements-dialog canvas:not([hidden])").wait_for()
    page.evaluate("""() => {
      const canvas = document.querySelector('.elements-dialog canvas');
      canvas.setPointerCapture = () => {};
      const rect = canvas.getBoundingClientRect();
      const event = (x, y, pointerId) => ({clientX: rect.left + x * rect.width, clientY: rect.top + y * rect.height, pointerId});
      const draw = (x1, y1, x2, y2, pointerId) => {
        canvas.onpointerdown(event(x1, y1, pointerId));
        canvas.onpointermove(event(x2, y2, pointerId));
        canvas.onpointerup(event(x2, y2, pointerId));
      };
      draw(.1, .1, .3, .3, 1);
      draw(.6, .6, .8, .8, 2);
    }""")
    page.locator('[data-label="0"]').fill("box one")
    page.locator('[data-label="1"]').fill("box two")
    page.locator('[data-select="1"]').click()
    page.evaluate("""() => {
      const canvas = document.querySelector('.elements-dialog canvas'), rect = canvas.getBoundingClientRect();
      canvas.setPointerCapture = () => {};
      const event = {clientX: rect.left + .2 * rect.width, clientY: rect.top + .2 * rect.height, pointerId: 3};
      canvas.onpointerdown(event);
      canvas.onpointerup(event);
    }""")
    assert page.locator('[data-select="0"]').get_attribute("aria-pressed") == "true"
    assert page.locator('[data-select="1"]').get_attribute("aria-pressed") == "false"
    page.evaluate("""() => {
      const dialog = document.querySelector('.elements-dialog');
      dialog.dispatchEvent(new KeyboardEvent('keydown', {key: 'Delete', bubbles: true, cancelable: true}));
    }""")
    assert page.locator(".element-label-row [data-label]").count() == 1
    assert page.locator('[data-label="0"]').input_value() == "box two"


def test_backend_disclosure_follows_identity_when_filtering_and_reordering(accessibility_page):
    page = accessibility_page
    page.evaluate("""() => {
      document.querySelector('#backends').hidden = false;
      const backend = (id, name, compatible) => ({
        id, name, compatible, status: 'not_installed', setup: {note: 'Install the backend', command: 'install'},
        versions: {}, modes: [], models: [], documentation: 'https://example.test/docs'
      });
      backendInventory = {backends: [backend('mlx', 'MLX', false), backend('llama-cpp', 'llama.cpp', true)], tests: []};
      renderBackends();
      const cards = [...document.querySelectorAll('#backendInventory .backend-card')];
      cards.find(card => card.querySelector('h3').textContent === 'llama.cpp').querySelector('details').open = true;
    }""")
    page.locator("#showUnavailableBackends").check()
    states = page.evaluate("""() => {
      const cards = [...document.querySelectorAll('#backendInventory .backend-card')];
      const details = name => cards.find(card => card.querySelector('h3').textContent === name).querySelector('details');
      return [details('llama.cpp').open, details('MLX').open];
    }""")
    assert states == [True, False]
    page.evaluate("backendInventory.backends.reverse(); renderBackends()")
    reordered = page.evaluate("""() => {
      const cards = [...document.querySelectorAll('#backendInventory .backend-card')];
      const details = name => cards.find(card => card.querySelector('h3').textContent === name).querySelector('details');
      return [details('llama.cpp').open, details('MLX').open];
    }""")
    assert reordered == [True, False]


def test_backend_same_shape_reorder_matches_setup_disclosures_by_id(accessibility_page):
    page = accessibility_page
    page.evaluate("""() => {
      document.querySelector('#backends').hidden = false;
      const backend = (id, name) => ({
        id, name, compatible: true, status: 'not_installed', setup: {note: 'Install the backend', command: 'install'},
        versions: {}, modes: [], models: [], documentation: 'https://example.test/docs'
      });
      backendInventory = {backends: [backend('llama-cpp', 'llama.cpp'), backend('mlx', 'MLX')], tests: []};
      renderBackends();
      document.querySelector('#backendInventory .backend-card details').open = true;
      backendInventory.backends.reverse();
      renderBackends();
    }""")
    states = page.evaluate("""() => {
      const cards = [...document.querySelectorAll('#backendInventory .backend-card')];
      const details = name => cards.find(card => card.querySelector('h3').textContent === name).querySelector('details');
      return [details('llama.cpp').open, details('MLX').open];
    }""")
    assert states == [True, False]
