import asyncio
import io
import json
import socket
import sys

import pytest
from fastapi.testclient import TestClient

from basal_ui import fetch
from basal_ui.app import create_app
from tests.test_ui_app import HW, make_fleet


def manager_with_worker_stdout(monkeypatch, stdout, worker_module="basal_ui.fetch"):
    class Process:
        returncode = 0
        stdin = stdout = stderr = None

        async def communicate(self, *_args):
            return stdout, b""

        async def wait(self):
            return self.returncode

    async def spawn(*_args, **_kwargs):
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return fetch.FetchManager(worker_module)


@pytest.mark.parametrize(
    "address,allowed",
    [
        ("8.8.8.8", True),
        ("2606:4700:4700::1111", True),
        ("127.0.0.1", False),
        ("10.0.0.1", False),
        ("100.64.0.1", False),
        ("169.254.169.254", False),
        ("224.0.0.1", False),
        ("240.0.0.1", False),
        ("::1", False),
        ("ff02::1", False),
        ("::ffff:127.0.0.1", False),
        ("64:ff9b::7f00:1", False),
        ("2002:7f00:1::", False),
        ("2001:db8::1", False),
        ("fd00:ec2::254", False),
    ],
)
def test_public_address(address, allowed):
    assert fetch.public_address(address) is allowed


def test_dns_rejects_mixed_answers_and_bad_urls(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 80)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80)),
        ],
    )
    for url in ("http://example.com", "http://user@example.com", "http://example.com:99999", "http://x/\n"):
        with pytest.raises(fetch.FetchError):
            fetch.checked_url(url)


def test_html_and_json_content():
    state, truncated = fetch._content(
        b"<title>Report</title><nav>noise</nav><h1>Heading</h1><p>Text</p><ul><li>Item</li></ul>"
        b"<table><tr><td>one</td><td>two</td></tr><tr><td>three</td><td>four</td></tr></table>"
        b"<script>hidden</script>",
        "text/html",
    )
    assert state == "Title: Report\nHeading\nText\nItem\n| one | two\n| three | four"
    assert not truncated
    assert fetch._content(b"null", "application/json") == (None, False)
    with pytest.raises(fetch.FetchError) as exc:
        fetch._content(b"null", "application/json; charset=rot13", presets=True)
    assert (exc.value.code, exc.value.status) == ("fetch_unsupported_encoding", 415)
    assert fetch._content(b'"hello"', "application/json") == ("hello", False)
    assert fetch._content(b'{"items":[1,true]}', "application/json")[0] == {"items": [1, True]}
    assert fetch._content(b"x" * (fetch.MAX_TEXT_CHARS + 1), "text/plain") == ("x" * fetch.MAX_TEXT_CHARS, True)
    for data in (b"NaN", b"1e999", b"{", b'"\\ud800"', b'"' + b"x" * fetch.MAX_TEXT_CHARS + b'"'):
        with pytest.raises(fetch.FetchError):
            fetch._content(data, "application/json")
    with pytest.raises(fetch.FetchError):
        fetch._content(b"pdf", "application/pdf")


def test_non_text_json_charset_is_rejected_for_presets_and_falls_back_for_state():
    assert fetch._content(b'{"ok":true}', "application/json; charset=base64") == ({"ok": True}, False)
    with pytest.raises(fetch.FetchError) as error:
        fetch._content(b'{"ok":true}', "application/json; charset=base64", presets=True)
    assert error.value.code == "fetch_unsupported_encoding"


def test_article_header_and_json_precision_at_fetch_boundary(monkeypatch):
    class Response:
        status = 200
        body = b""
        content_type = "text/html"

        def getheader(self, name, default=None):
            return {"Content-Type": self.content_type}.get(name, default)

        def read(self, limit):
            return self.body[:limit]

    class Connection:
        def __init__(self, *args):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(fetch, "checked_url", lambda url: (fetch.urlsplit(url), "example.com", 80, []))
    monkeypatch.setattr(fetch, "PinnedConnection", Connection)
    Response.body = (
        b"<title>Site</title><nav>Links</nav><article><header><h1>Recall details</h1>"
        b"<p>Published today</p></header><p>Product recalled.</p></article>"
    )
    result = fetch.fetch("http://example.com/")
    assert result["state"] == "Title: Site\nRecall details\nPublished today\nProduct recalled."
    Response.content_type = "application/json"
    for raw in (
        b"9007199254740993",
        b"-9007199254740992.0",
        b"9.007199254740993e15",
        b"1.0000000000000001",
        b"1e-400",
        b"-0.0",
    ):
        Response.body = b'{"nested":[' + raw + b"]}"
        with pytest.raises(fetch.FetchError) as error:
            fetch.fetch("http://example.com/")
        assert error.value.code == "fetch_json_precision"
    Response.body = b'{"id":"9007199254740993","max":9007199254740991,"min":-9007199254740991,"small":0.1,"exp":1e-7}'
    state = fetch.fetch("http://example.com/")["state"]
    import json

    assert json.loads(json.dumps(state)) == {
        "id": "9007199254740993",
        "max": 9007199254740991,
        "min": -9007199254740991,
        "small": 0.1,
        "exp": 1e-7,
    }


def test_checked_socket_host_and_tls_hostname(monkeypatch):
    sent, connected, sni = [], [], []

    class FakeSocket:
        def __init__(self, family, kind):
            assert family == socket.AF_INET and kind == socket.SOCK_STREAM

        def settimeout(self, timeout):
            pass

        def connect(self, address):
            connected.append(address)

        def sendall(self, data):
            sent.append(data)

        def makefile(self, *args, **kwargs):
            return io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4\r\n\r\nnull")

        def close(self):
            pass

    class TLS:
        def wrap_socket(self, sock, server_hostname):
            sni.append(server_hostname)
            return sock

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", port)),
        ],
    )
    monkeypatch.setattr(socket, "socket", FakeSocket)
    monkeypatch.setattr(fetch.ssl, "create_default_context", TLS)
    result = fetch.fetch("https://example.com/path")
    assert connected == [("8.8.8.8", 443)]
    assert sni == ["example.com"]
    assert b"Host: example.com\r\n" in b"".join(sent)
    assert result == {
        "url": "https://example.com/path",
        "final_url": "https://example.com/path",
        "content_type": "application/json",
        "bytes": 4,
        "truncated": False,
        "state": None,
    }


def test_redirect_is_revalidated_before_connect(monkeypatch):
    resolutions = []

    def resolve(host, port, **kwargs):
        resolutions.append(host)
        address = "127.0.0.1" if host == "internal.example" else "8.8.8.8"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    class Connection:
        def __init__(self, *args):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            class Response:
                status = 302

                def getheader(self, key, default=None):
                    return "//internal.example/private"

            return Response()

        def close(self):
            pass

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(fetch, "PinnedConnection", Connection)
    with pytest.raises(fetch.FetchError, match="non-public"):
        fetch.fetch("http://example.com/")
    assert resolutions == ["example.com", "internal.example"]


def test_worker_deadline_disconnect_and_shutdown_reap(monkeypatch):
    original = asyncio.create_subprocess_exec
    children = []

    async def exercise():
        ready = asyncio.Event()

        async def spawn(*args, **kwargs):
            child = await original(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
            children.append(child)
            ready.set()
            return child

        class Request:
            disconnected = False

            async def is_disconnected(self):
                return self.disconnected

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(fetch, "TIMEOUT_S", 2)
        manager = fetch.FetchManager()
        task = asyncio.create_task(manager.run("http://example.com", Request()))
        await asyncio.wait_for(ready.wait(), 5)
        with pytest.raises(fetch.FetchError) as error:
            await task
        assert error.value.code == "fetch_timeout" and children[-1].returncode is not None
        monkeypatch.setattr(fetch, "TIMEOUT_S", 5)
        ready.clear()
        request = Request()
        task = asyncio.create_task(manager.run("http://example.com", request))
        await asyncio.wait_for(ready.wait(), 5)
        request.disconnected = True
        with pytest.raises(fetch.FetchError) as error:
            await task
        assert error.value.code == "fetch_cancelled" and children[-1].returncode is not None
        ready.clear()
        task = asyncio.create_task(manager.run("http://example.com", Request()))
        await asyncio.wait_for(ready.wait(), 5)
        await manager.close()
        assert task.done() and children[-1].returncode is not None and not manager.tasks

    asyncio.run(exercise())


def test_delayed_spawn_timeout_disconnect_and_shutdown_cancel_creation(monkeypatch):
    async def exercise():
        started = asyncio.Event()
        cancelled = []
        launched = []

        async def delayed_spawn(*args, **kwargs):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            launched.append(True)

        class Request:
            disconnected = False

            async def is_disconnected(self):
                return self.disconnected

        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
        monkeypatch.setattr(fetch, "TIMEOUT_S", 0.05)
        manager = fetch.FetchManager()
        with pytest.raises(fetch.FetchError) as error:
            await manager.run("http://example.com", Request())
        assert error.value.code == "fetch_timeout" and not manager.tasks
        request = Request()
        request.disconnected = True
        with pytest.raises(fetch.FetchError) as error:
            await manager.run("http://example.com", request)
        assert error.value.code == "fetch_cancelled" and not manager.tasks
        started.clear()
        task = asyncio.create_task(manager.run("http://example.com", Request()))
        await started.wait()
        await manager.close()
        assert task.done() and not manager.tasks
        await asyncio.sleep(0)
        assert len(cancelled) == 2 and not launched

    asyncio.run(exercise())


def test_local_route_and_shutdown_use_injected_manager(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))

    class Manager:
        closed = False
        calls = []

        async def run(self, url, request):
            self.calls.append(url)
            if url == "bad":
                raise fetch.FetchError("Refused", "fetch_address_refused", 400)
            return {"state": {"value": 1}, "url": url}

        async def close(self):
            self.closed = True

    manager = Manager()
    fleet = make_fleet(tmp_path)
    app = create_app(
        catalog_fn=lambda **_: ([], "hub"),
        hardware_fn=lambda: HW,
        fleet=fleet,
        stats=fleet.stats,
        history=fleet.history,
        fetch_manager=manager,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/fetch", json={"url": "https://example.com"}).json()["state"] == {"value": 1}
        response = client.post("/api/fetch", json={"url": "bad"})
        assert response.status_code == 400 and response.json()["code"] == "fetch_address_refused"
        response = client.post("/api/fetch", json={"url": 23})
        assert response.status_code == 400 and response.json()["code"] == "fetch_address_refused"
    assert manager.calls == ["https://example.com", "bad"]
    assert manager.closed


def test_response_limit_and_content_encoding(monkeypatch):
    monkeypatch.setattr(fetch, "checked_url", lambda url: (fetch.urlsplit(url), "example.com", 80, []))

    class Response:
        status = 200
        encoding = "identity"
        body = b"x" * (fetch.MAX_BYTES + 1)

        def getheader(self, name, default=None):
            return {"Content-Encoding": self.encoding, "Content-Type": "text/plain"}.get(name, default)

        def read(self, limit):
            return self.body[:limit]

    class Connection:
        def __init__(self, *args):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(fetch, "PinnedConnection", Connection)
    with pytest.raises(fetch.FetchError) as error:
        fetch.fetch("http://example.com")
    assert error.value.code == "fetch_too_large"
    Response.encoding = "gzip"
    with pytest.raises(fetch.FetchError) as error:
        fetch.fetch("http://example.com")
    assert error.value.code == "fetch_unsupported_encoding"


def test_decision_history_records_source_but_child_receives_only_native_body(tmp_path, monkeypatch, child):
    from basal_ui.fleet import Runner
    from basal_ui.history import History

    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    fleet = make_fleet(tmp_path)
    runner = Runner()
    runner.state, runner.model, runner.base_url = "ready", "mini", child.url
    runner.models_entry = {"early_exit": []}
    fleet.runners["mini"] = runner
    app = create_app(
        catalog_fn=lambda **_: ([], "hub"),
        hardware_fn=lambda: HW,
        fleet=fleet,
        stats=fleet.stats,
        history=fleet.history,
    )
    request = {
        "model": "mini",
        "source_url": "https://example.com/final",
        "state": {"source_url": "inside state", "items": [1, None]},
        "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}},
    }
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/decide", json=request).status_code == 200
        record_id = client.get("/api/history").json()["items"][0]["id"]
        record = client.get(f"/api/history/{record_id}").json()
        assert record["request"] == request
        assert record["replay_request"] == request
        assert client.post("/api/decide", json={**request, "source_url": 42}).status_code == 400
    assert child.seen == [("/v1/systemone", {"state": request["state"], "questions": request["questions"]})]
    assert History(fleet.history.path).get(record_id)["request"] == request


def test_worker_capacity_refuses_before_starting_another_worker(monkeypatch):
    async def exercise():
        started = asyncio.Event()

        async def spawn(*args, **kwargs):
            started.set()
            await asyncio.Future()

        class Request:
            async def is_disconnected(self):
                return False

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        manager = fetch.FetchManager()
        tasks = [asyncio.create_task(manager.run("https://example.com", Request())) for _ in range(4)]
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            with pytest.raises(fetch.FetchError) as error:
                await manager.run("https://example.com", Request())
            assert (error.value.code, error.value.status) == ("fetch_busy", 429)
        finally:
            await manager.close()
        assert all(task.done() for task in tasks)

    asyncio.run(exercise())


def test_malformed_worker_json_is_a_structured_fetch_error(monkeypatch):
    async def exercise():
        manager = manager_with_worker_stdout(monkeypatch, b'{"result":')

        class Request:
            async def is_disconnected(self):
                return False

        with pytest.raises(fetch.FetchError) as error:
            await manager.run("https://example.com", Request())
        assert (error.value.code, error.value.status) == ("fetch_failed", 502)

    asyncio.run(exercise())


@pytest.mark.parametrize("stdout", [b"{}", b'{"result":null}', b'{"result":{}}'])
def test_fetch_worker_result_shape_errors_are_typed(monkeypatch, stdout):
    async def exercise():
        manager = manager_with_worker_stdout(monkeypatch, stdout)

        class Request:
            async def is_disconnected(self):
                return False

        with pytest.raises(fetch.FetchError) as error:
            await manager.run("https://example.com", Request())
        assert (error.value.code, error.value.status) == ("fetch_failed", 502)

    asyncio.run(exercise())


def test_preset_import_worker_result_without_state_is_typed(monkeypatch):
    async def exercise():
        manager = manager_with_worker_stdout(monkeypatch, b'{"result":{}}', "basal_ui.preset_fetch")

        class Request:
            async def is_disconnected(self):
                return False

        with pytest.raises(fetch.FetchError) as error:
            await manager.run("https://example.com", Request())
        assert (error.value.code, error.value.status) == ("fetch_failed", 502)

    asyncio.run(exercise())


def test_worker_error_envelope_requires_typed_status(monkeypatch):
    async def exercise():
        output = json.dumps({"error": "invalid", "code": "fetch_failed", "status": "502"}).encode()
        manager = manager_with_worker_stdout(monkeypatch, output)

        class Request:
            async def is_disconnected(self):
                return False

        with pytest.raises(fetch.FetchError) as error:
            await manager.run("https://example.com", Request())
        assert (error.value.code, error.value.status) == ("fetch_failed", 502)

    asyncio.run(exercise())


def test_deeply_nested_worker_json_is_a_typed_fetch_error(monkeypatch):
    async def exercise():
        stdout = b"[" * 10_000 + b"0" + b"]" * 10_000
        manager = manager_with_worker_stdout(monkeypatch, stdout)

        class Request:
            async def is_disconnected(self):
                return False

        with pytest.raises(fetch.FetchError) as error:
            await manager.run("https://example.com", Request())
        assert (error.value.code, error.value.status) == ("fetch_failed", 502)

    asyncio.run(exercise())


def test_pending_worker_exchange_is_cancelled_after_early_exit(monkeypatch):
    async def exercise():
        exchange_started, exchange_cancelled = asyncio.Event(), asyncio.Event()

        class Process:
            returncode = 1
            stdin = stdout = stderr = None

            async def wait(self):
                return self.returncode

            async def communicate(self, *_args):
                exchange_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    exchange_cancelled.set()
                    raise

        async def spawn(*_args, **_kwargs):
            return Process()

        class Request:
            async def is_disconnected(self):
                return exchange_started.is_set()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        manager = fetch.FetchManager()
        with pytest.raises(fetch.FetchError) as error:
            await manager.run("https://example.com", Request())
        assert error.value.code == "fetch_cancelled"
        assert exchange_cancelled.is_set()

    asyncio.run(exercise())


def test_cancelled_worker_with_backpressured_stdout_is_reaped(monkeypatch, tmp_path):
    async def exercise():
        original_spawn = asyncio.create_subprocess_exec
        ready = tmp_path / "stdout-backpressured"
        paused = asyncio.Event()
        script = (
            "import os, signal, sys\n"
            "os.set_blocking(1, False)\n"
            "while True:\n"
            "    try:\n"
            "        os.write(1, b'x' * 65536)\n"
            "    except BlockingIOError:\n"
            "        open(sys.argv[1], 'w').close()\n"
            "        signal.pause()\n"
        )
        children = []

        class Process:
            def __init__(self, process):
                self.process = process
                self.stdin, self.stdout, self.stderr = process.stdin, process.stdout, process.stderr

            @property
            def returncode(self):
                return self.process.returncode

            async def communicate(self, data):
                self.stdin.write(data)
                await self.stdin.drain()
                self.stdin.close()
                await self.stdout.read(1)
                await asyncio.Future()

            def kill(self):
                self.process.kill()

            async def wait(self):
                return await self.process.wait()

        async def spawn(*_args, **kwargs):
            kwargs["limit"] = 1024
            process = await original_spawn(sys.executable, "-c", script, str(ready), **kwargs)
            wrapped = Process(process)
            children.append(wrapped)
            return wrapped

        class Request:
            async def is_disconnected(self):
                if children and ready.exists() and children[0].stdout._paused:
                    paused.set()
                    return True
                return False

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        manager = fetch.FetchManager(timeout=8)
        task = asyncio.create_task(manager.run("https://example.com", Request()))
        done, _ = await asyncio.wait({task}, timeout=5)
        cleaned_in_time = bool(done)
        if not done:
            process = children[0]
            process.kill()
            await process.stdout.read()
            await process.wait()
            await asyncio.gather(task, return_exceptions=True)
        assert cleaned_in_time and paused.is_set() and ready.exists()
        with pytest.raises(fetch.FetchError) as error:
            await task
        assert error.value.code == "fetch_cancelled"
        assert await asyncio.wait_for(children[0].stdout.read(), timeout=2) == b""

    asyncio.run(exercise())


def test_preset_import_route_returns_typed_error_for_missing_worker_state(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    manager = manager_with_worker_stdout(monkeypatch, b'{"result":{}}', "basal_ui.preset_fetch")
    fleet = make_fleet(tmp_path)
    app = create_app(
        catalog_fn=lambda **_: ([], "hub"),
        hardware_fn=lambda: HW,
        fleet=fleet,
        stats=fleet.stats,
        history=fleet.history,
        preset_fetch_manager=manager,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/presets/import-url", json={"url": "https://example.com/presets.json"})
    assert response.status_code == 502
    assert response.json()["code"] == "preset_fetch_failed"  # #191: Preset imports carry their own code family
