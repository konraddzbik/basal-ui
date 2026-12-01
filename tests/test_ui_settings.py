import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from huggingface_hub.constants import HF_HUB_CACHE

from basal_ui import settings, storage
from basal_ui.auth import ApiKeys


def test_interprocess_lock_context_runs_the_wrapped_function(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    called = []
    locked = storage.locked(lambda: called.append("inside"))
    locked()
    assert called == ["inside"]


def test_storage_resolves_fallback_from_settings_after_import_order(tmp_path):
    script = """
import os
from pathlib import Path

os.environ["BASAL_UI_CONFIG"] = str(Path.home() / "early-settings.json")
from basal_ui import storage
os.environ.pop("BASAL_UI_CONFIG")
from basal_ui import settings

expected = settings.SETTINGS_PATH
assert storage.sibling("stats.json") == expected.with_name(f"{expected.stem}.stats.json")

@storage.locked
def locked_call():
    return None

locked_call()
assert Path(str(expected) + ".lock").exists()
"""
    environment = {**os.environ, "HOME": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_set_and_reset_models_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    target = tmp_path / "models"

    assert settings.set_models_dir(str(target)) == target
    assert target.is_dir()
    assert settings.models_dir() == target
    assert settings.set_models_dir(None) == Path(HF_HUB_CACHE)
    assert settings.models_dir() == Path(HF_HUB_CACHE)


def test_set_models_dir_rejects_unwritable_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    target = tmp_path / "readonly"
    target.mkdir()
    target.chmod(0o500)
    try:
        with pytest.raises(ValueError, match="is not writable"):
            settings.set_models_dir(str(target))
    finally:
        target.chmod(0o700)


def test_invalid_json_shape_uses_default_and_relative_path_is_absolute(tmp_path, monkeypatch):
    config = tmp_path / "settings.json"
    monkeypatch.setenv("BASAL_UI_CONFIG", str(config))
    monkeypatch.chdir(tmp_path)
    config.write_text("[]")
    assert settings.models_dir() == Path(HF_HUB_CACHE)
    config.unlink()
    stored = settings.set_models_dir("relative-models-dir")
    assert stored == (tmp_path / "relative-models-dir").resolve()
    assert settings.load()["models_dir"] == str(stored)


@pytest.mark.parametrize("text", ["{not json", "[]"])
def test_a_corrupt_settings_file_is_read_as_empty_but_never_overwritten(tmp_path, monkeypatch, text):
    config = tmp_path / "settings.json"
    monkeypatch.setenv("BASAL_UI_CONFIG", str(config))
    config.write_text(text)
    with pytest.raises(settings.CorruptSettings, match="not valid JSON"):
        settings.set_auto_load(True)
    assert config.read_text() == text
    assert settings.load() == {}


def test_serve_settings_validation_and_api_key_file(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    assert settings.serve_settings()["enabled"] is False
    for patch, message in (
        ({"port": 80}, "port"),
        ({"host": "example.com"}, "host"),
        ({"max_len": 256}, "max_len"),
        ({"cors_origins": ["not-an-origin"]}, "cors_origins"),
    ):
        with pytest.raises(ValueError, match=message):
            settings.update_serve(patch)
    settings.update_serve({"enabled": True, "cors_origins": ["https://example.com"]})
    record, secret = settings.create_key("laptop")
    assert secret.startswith("bsl_") and record["prefix"] == secret[:8]
    owner = settings.KeyFileOwner()
    path = settings.keys_file("a" * 64, owner=owner)
    content = __import__("json").loads(path.read_text())
    assert content["keys"] == [
        {"name": "laptop", "sha256": __import__("hashlib").sha256(secret.encode()).hexdigest(), "admin": False},
        {"name": "basal-ui", "sha256": "a" * 64, "admin": True},
    ]
    assert path.stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "settings.json").stat().st_mode & 0o777 == 0o600
    settings.delete_key("laptop", owner=owner)
    assert settings.keys() == []


def test_serve_settings_reject_invalid_fields_and_normalize_log_path(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    invalid = (
        ({"enabled": "yes"}, "enabled"),
        ({"require_key": 1}, "require_key"),
        ({"mcp": 0}, "mcp"),
        ({"host": "10.0.0.1"}, "host"),
        ({"port": 80}, "port"),
        ({"port": 70000}, "port"),
        ({"max_len": 100}, "max_len"),
        ({"max_len": 131073}, "max_len"),
        ({"cors_origins": ["not-an-origin"]}, "cors_origins"),
        ({"cors_origins": ["https://example.com/path"]}, "cors_origins"),
    )
    for patch, field in invalid:
        with pytest.raises(ValueError, match=field):
            settings.update_serve(patch)
    with pytest.raises(ValueError, match="decision log path is a directory"):
        settings.update_serve({"log_decisions": str(tmp_path)})
    with pytest.raises(ValueError, match="decision log directory"):
        settings.update_serve({"log_decisions": str(tmp_path / "missing" / "decisions.jsonl")})
    log_path = tmp_path / "decisions.jsonl"
    settings.update_serve({"log_decisions": str(log_path)})
    assert settings.serve_settings()["log_decisions"] == str(log_path.resolve())


def test_mcp_setting_requires_available_extra(tmp_path, monkeypatch):
    from basal import mcp_server

    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    monkeypatch.setattr(mcp_server, "available", lambda: "install basal[mcp]")
    with pytest.raises(ValueError, match="install basal"):
        settings.update_serve({"mcp": True})


def test_api_key_names_are_unique_validated_and_revocable(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    for name in ("", "a" * 65, ".", "..", " x", ".hidden"):
        with pytest.raises(ValueError, match="name must"):
            settings.create_key(name)
    record, _ = settings.create_key("a.b")
    assert record["name"] == "a.b"
    with pytest.raises(ValueError, match="already exists"):
        settings.create_key("a.b")
    settings.delete_key("a.b")
    record, _secret = settings.create_key("laptop")
    with pytest.raises(ValueError, match="already exists"):
        settings.create_key("laptop")
    assert settings.keys() == [{**record, "sha256": settings.load()["api_keys"][0]["sha256"]}]
    owner = settings.KeyFileOwner()
    own = settings.keys_file("a" * 64, owner=owner)
    assert own.name == f"settings.keys-{os.getpid()}.json"
    first = own.read_text()
    settings.delete_key("laptop", owner=owner)
    second = own.read_text()
    assert "laptop" in first and "laptop" not in second
    with pytest.raises(ValueError, match="unknown API key"):
        settings.delete_key("laptop", owner=owner)


def test_key_changes_reach_every_live_instance_and_drop_dead_ones(tmp_path, monkeypatch):
    """Two basal-ui processes share one settings file: each keeps its own internal key, both see revocations."""
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    other, dead = os.getppid(), 2**22 + 12345  # a live process and a pid that is not running
    other_file, dead_file = (tmp_path / f"settings.keys-{other}.json", tmp_path / f"settings.keys-{dead}.json")
    unrelated_file = tmp_path / "other.keys-999999.json"
    unrelated_file.write_text(json.dumps({"keys": []}))
    other_internal = {"name": "basal-ui", "sha256": "b" * 64, "admin": True}
    other_file.write_text(json.dumps({"keys": [other_internal]}))
    owner = settings.KeyFileOwner()
    settings.keys_file("a" * 64, owner=owner)
    _record, _secret = settings.create_key("laptop", owner=owner)
    other_keys = json.loads(other_file.read_text())["keys"]
    assert [k["name"] for k in other_keys] == ["laptop", "basal-ui"] and other_internal in other_keys
    assert not dead_file.exists()
    settings.delete_key("laptop", owner=owner)
    assert json.loads(other_file.read_text())["keys"] == [other_internal]
    own = json.loads((tmp_path / f"settings.keys-{os.getpid()}.json").read_text())["keys"]
    assert own == [{"name": "basal-ui", "sha256": "a" * 64, "admin": True}]
    settings.remove_keys_file()
    assert not (tmp_path / f"settings.keys-{os.getpid()}.json").exists() and other_file.exists()
    assert not dead_file.exists() and unrelated_file.exists()


@pytest.mark.parametrize("filename", ["settings.json", "settings[dev].json", "settings*.json", "settings?.json"])
def test_key_create_and_revoke_sync_only_the_exact_settings_stem(tmp_path, monkeypatch, filename):
    config = tmp_path / filename
    monkeypatch.setenv("BASAL_UI_CONFIG", str(config))
    admin_secret = "internal-test-key"
    owner = settings.KeyFileOwner()
    own = settings.keys_file(hashlib.sha256(admin_secret.encode()).hexdigest(), owner=owner)
    unrelated = tmp_path / f"{config.stem}X.keys-{os.getpid()}.json"
    unrelated.write_text(json.dumps({"keys": [{"name": "other", "sha256": "b" * 64}]}))
    api_keys = ApiKeys(own)

    _record, secret = settings.create_key("laptop", owner=owner)
    assert api_keys.check(secret)["name"] == "laptop"
    assert api_keys.check(admin_secret)["admin"] is True
    assert json.loads(unrelated.read_text())["keys"][0]["name"] == "other"

    settings.delete_key("laptop", owner=owner)
    assert api_keys.check(secret) is None
    assert api_keys.check(admin_secret)["admin"] is True
    assert json.loads(unrelated.read_text())["keys"][0]["name"] == "other"


def test_auto_load_setting_requires_boolean(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    assert settings.set_auto_load(True) is True
    assert settings.load()["auto_load"] is True
    with pytest.raises(ValueError, match="auto_load must be a boolean"):
        settings.set_auto_load("yes")


def test_loaded_models_keep_load_order_update_media_and_migrate_the_single_model(tmp_path, monkeypatch):
    config = tmp_path / "settings.json"
    monkeypatch.setenv("BASAL_UI_CONFIG", str(config))
    config.write_text(json.dumps({"last_model": {"id": "old", "media": True}, "auto_load": True}))
    assert settings.last_models() == [{"id": "old", "media": True}]
    settings.remember_loaded("new", False)
    settings.remember_loaded("old", False)
    assert settings.last_models() == [{"id": "old", "media": False}, {"id": "new", "media": False}]
    assert "last_model" not in json.loads(config.read_text())
    settings.forget_loaded("old")
    settings.forget_loaded("never-loaded")
    assert settings.last_models() == [{"id": "new", "media": False}]


def test_memory_settings_validate_budget_and_reserve(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    assert settings.memory_settings() == {
        "budget_bytes": None,
        "reserve_bytes": 2 * 1024**3,
        "idle_unload_minutes": None,
    }
    for patch in (
        {"budget_bytes": 1024**3 - 1},
        {"budget_bytes": "8G"},
        {"reserve_bytes": -1},
        {"reserve_bytes": 1.5},
        {"swap": 1},
        *({"idle_unload_minutes": v} for v in (0, -1, 1.5, "1", True, 2**53, 10**309)),
    ):
        with pytest.raises(ValueError):
            settings.update_memory(patch)
    assert settings.update_memory({"budget_bytes": 1024**3, "reserve_bytes": 0}) == {
        "budget_bytes": 1024**3,
        "reserve_bytes": 0,
        "idle_unload_minutes": None,
    }
    assert settings.update_memory({"budget_bytes": None})["budget_bytes"] is None
    assert settings.memory_settings() == {"budget_bytes": None, "reserve_bytes": 0, "idle_unload_minutes": None}
    settings.save({"memory": {"idle_unload_minutes": 2**53}})
    assert settings.memory_settings()["idle_unload_minutes"] is None


def test_cross_process_settings_updates_do_not_lose_keys(tmp_path, monkeypatch):
    config = tmp_path / "settings.json"
    monkeypatch.setenv("BASAL_UI_CONFIG", str(config))
    env = {**os.environ, "BASAL_UI_CONFIG": str(config)}
    code = "from basal_ui import settings\nimport sys\nfor i in range(20): settings.create_key(f'{sys.argv[1]}-{i}')"
    workers = [subprocess.Popen([sys.executable, "-c", code, prefix], env=env) for prefix in ("first", "second")]
    assert [worker.wait(timeout=20) for worker in workers] == [0, 0]
    assert len(settings.keys()) == 40


def test_cross_process_revoke_is_not_undone_by_creates(tmp_path, monkeypatch):
    config = tmp_path / "settings.json"
    monkeypatch.setenv("BASAL_UI_CONFIG", str(config))
    env = {**os.environ, "BASAL_UI_CONFIG": str(config)}
    settings.create_key("revoke-me")
    start = tmp_path / "start"
    code = (
        "from basal_ui import settings\n"
        "import pathlib, sys, time\n"
        "start = pathlib.Path(sys.argv[1])\n"
        "while not start.exists(): time.sleep(.001)\n"
        "for i in range(100): settings.create_key(f'loop-{i}')\n"
    )
    creator = subprocess.Popen([sys.executable, "-c", code, str(start)], env=env)
    revoker = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "from basal_ui import settings\n"
                "import pathlib, sys, time\n"
                "start = pathlib.Path(sys.argv[1])\n"
                "while not start.exists(): time.sleep(.001)\n"
                "settings.delete_key('revoke-me')"
            ),
            str(start),
        ],
        env=env,
    )
    start.touch()
    assert creator.wait(timeout=30) == 0
    assert revoker.wait(timeout=30) == 0
    assert all(record["name"] != "revoke-me" for record in settings.keys())  # noqa: SIM118 — keys() returns records


def test_presets_and_update_settings_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    assert settings.presets() == {"load": {}, "request": {}}
    settings.set_preset("load", "fast", {"mode": "eager"})
    settings.set_preset("request", "demo", {"questions": {"q": {"type": "choice"}}})
    assert settings.presets() == {
        "load": {"fast": {"mode": "eager"}},
        "request": {"demo": {"questions": {"q": {"type": "choice"}}}},
    }
    settings.set_preset("load", "fast", None)
    assert settings.presets()["load"] == {}
    assert settings.check_updates() is True
    settings.set_check_updates(False)
    assert settings.check_updates() is False


def test_the_first_catalog_check_reports_no_new_models_then_only_new_ones(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    assert settings.update_seen_ids(["a", "b"]) == []  # a fresh install: everything is the starting catalog
    assert settings.update_seen_ids(["a", "b", "c"]) == ["c"]
    settings.mark_models_seen(["c"])
    assert settings.update_seen_ids(["a", "b", "c"]) == []


def test_load_option_migration_is_atomic_and_covers_legacy_and_presets(tmp_path, monkeypatch):
    from basal_ui import engine, options

    monkeypatch.setattr(engine, "serve_option", lambda _: (("auto", "on", "off"), "auto"))
    monkeypatch.setitem(options.DEFAULTS, "long_lane", "auto")
    monkeypatch.setitem(options.CHOICES, "long_lane", ("auto", "on", "off"))
    config = tmp_path / "settings.json"
    monkeypatch.setenv("BASAL_UI_CONFIG", str(config))
    config.write_text(
        json.dumps(
            {
                "load_options": {
                    "on": {"long_lane": True, "soam": True},
                    "off": {"long_lane": False, "soam": False},
                    "empty": {},
                },
                "presets": {"load": {"old": {"long_lane": False, "soam": False}, "empty": {}}, "request": {}},
                "last_model": {"id": "old", "options": {"long_lane": True, "soam": True}},
            }
        )
    )
    data = settings.load()
    assert data["load_options"] == {
        "on": {"long_lane": "on", "soam": "auto"},
        "off": {"soam": "off"},
        "empty": {},
    }
    assert data["presets"]["load"]["old"] == {"soam": "off"}
    assert data["last_models"][0]["options"] == {"long_lane": "on", "soam": "auto"}
    persisted = json.loads(config.read_text())
    assert persisted["last_model"]["options"] == {"long_lane": "on", "soam": "auto"}
    assert config.stat().st_mode & 0o777 == 0o600
    assert settings.load() == data
    assert options.validate({"long_lane": False})["long_lane"] == "auto"
    assert options.validate(settings.load_options("off"))["long_lane"] == "auto"
    assert "--long-lane" not in options.args(settings.load_options("off"))
    assert options.args({"long_lane": "off"}) == ["--long-lane", "off"]

    monkeypatch.setitem(options.DEFAULTS, "long_lane", "off")
    monkeypatch.setitem(options.CHOICES, "long_lane", ("on", "off"))
    assert options.validate(settings.load_options("off"))["long_lane"] == "off"
    assert options.validate({"long_lane": "auto"})["long_lane"] == "off"


def test_cascades_validate_shape_and_store_secrets_owner_only(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    base = {"name": "tri", "kind": "escalate", "levels": [{"model": "a/one", "below": 0.8}, {"model": "b/two"}]}
    with pytest.raises(ValueError, match="at least two"):
        settings.set_cascade({**base, "levels": [{"model": "a/one", "below": 0.8}]})
    with pytest.raises(ValueError, match="blend weights"):
        settings.set_cascade(
            {**base, "kind": "blend", "levels": [{"model": "a/one"}, {"model": "b/two"}], "weights": [1]}
        )
    spec = settings.set_cascade(
        {**base, "fallback": {"url": "https://example.test/v1", "model": "chat", "key": "secret"}}
    )
    assert spec["levels"] == base["levels"]
    assert "key" not in spec["fallback"]
    assert settings.decision_secret("cascade:tri") == "secret"
    assert storage.sibling("decision-secrets.json").stat().st_mode & 0o777 == 0o600
    assert "secret" not in json.dumps(settings.cascades())
    settings.delete_cascade("tri")
    assert settings.decision_secret("cascade:tri") is None


def test_cascade_rejects_invalid_numbers_and_urls_and_preserves_secrets_on_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    base = {"name": "route", "kind": "blend", "levels": [{"model": "a"}, {"model": "b"}], "weights": [1, 2]}
    for weights in ([1, float("inf")], [True, 2], [1, float("nan")]):
        with pytest.raises(ValueError):
            settings.set_cascade({**base, "weights": weights})
    base = {"name": "route", "kind": "escalate", "levels": [{"model": "a", "below": 0.8}, {"model": "b"}]}
    for fallback in (
        {"url": "https://user:pass@example.test/v1", "model": "chat"},
        {"url": "https://example.test/v1", "model": "chat", "max_tokens": 1.5},
        {"url": "https://example.test/v1", "model": "chat", "timeout": float("inf")},
    ):
        with pytest.raises(ValueError):
            settings.set_cascade({**base, "fallback": fallback})
    fallback = {"url": "https://example.test/v1", "model": "chat", "key": "original"}
    settings.set_cascade({**base, "fallback": fallback})
    monkeypatch.setattr(settings, "save", lambda _: (_ for _ in ()).throw(OSError("write failed")))
    with pytest.raises(OSError, match="write failed"):
        settings.set_cascade({**base, "fallback": {**fallback, "key": "replacement"}}, replace=True)
    assert settings.decision_secret("cascade:route") == "original"
    assert settings.cascades()[0]["fallback"]["model"] == "chat"


def test_cascade_secret_corruption_is_not_treated_as_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    storage.sibling("decision-secrets.json").write_text("{")
    with pytest.raises(ValueError):
        settings.decision_secret("cascade:route")


def test_cascade_key_retained_only_for_same_fallback_origin(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    base = {"name": "route", "kind": "escalate", "levels": [{"model": "a", "below": 0.8}, {"model": "b"}]}
    fallback = {"url": "https://example.test/v1", "model": "chat", "key": "secret"}
    settings.set_cascade({**base, "fallback": fallback})
    settings.set_cascade({**base, "fallback": {"url": "https://example.test:443/new", "model": "chat"}}, replace=True)
    assert settings.decision_secret("cascade:route") == "secret"
    settings.set_cascade({**base, "fallback": {"url": "https://other.test/v1", "model": "chat"}}, replace=True)
    assert settings.decision_secret("cascade:route") is None


def test_blend_fallback_rejected_before_saving(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    spec = {
        "name": "route",
        "kind": "blend",
        "levels": [{"model": "a"}, {"model": "b"}],
        "weights": [1, 2],
        "fallback": {"url": "https://example.test/v1", "model": "chat", "key": "secret"},
    }
    with pytest.raises(ValueError, match="Blend cannot use"):
        settings.set_cascade(spec)
    assert settings.cascades() == []
    assert not storage.sibling("decision-secrets.json").exists()


def test_private_writer_rejects_symlink_temp_and_uses_private_atomic_file(tmp_path, monkeypatch):
    import stat

    target = tmp_path / "target"
    target.write_text("untouched")
    destination = tmp_path / "settings.json"
    syncs = []
    monkeypatch.setattr(storage.os, "fsync", lambda fd: syncs.append(stat.S_ISDIR(storage.os.fstat(fd).st_mode)))
    tokens = iter(["a" * 32, "b" * 32])
    monkeypatch.setattr(storage.secrets, "token_hex", lambda _length: next(tokens))
    (tmp_path / f".{destination.name}.{'a' * 32}.tmp").symlink_to(target)

    storage.write_private(destination, "replacement")

    assert target.read_text() == "untouched"
    assert destination.read_text() == "replacement"
    assert destination.stat().st_mode & 0o777 == 0o600
    assert syncs == [False, True]


def test_invalid_nonpositive_key_file_pids_are_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    files = [tmp_path / "settings.keys-0.json", tmp_path / "settings.keys--1.json"]
    for path in files:
        path.write_text("untouched")
    monkeypatch.setattr(settings, "_alive", lambda _pid: pytest.fail("invalid PID was probed"))
    settings.create_key("test")

    assert [path.read_text() for path in files] == ["untouched", "untouched"]


def test_read_only_saved_option_migration_does_not_break_load(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setenv("BASAL_UI_CONFIG", str(path))
    path.write_text(json.dumps({"load_options": {"model": {"long_lane": True}}}))
    monkeypatch.setattr(storage, "write_private", lambda *_: (_ for _ in ()).throw(PermissionError("read only")))

    loaded = settings.load(strict=True)

    assert loaded["load_options"]["model"]["long_lane"] == "on"


def test_decision_server_rejects_empty_url_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    with pytest.raises(ValueError, match="without credentials"):
        settings.add_decision_server("server", "https://@example.test", True)


def test_schedule_recovery_keeps_publication_on_transient_lstat_error(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    output = tmp_path / "output.jsonl"
    temporary = tmp_path / ".basal-ui-schedule-pending.jsonl"
    temporary.write_text("pending")
    row = {"run_id": "run", "schedule": "schedule", "output": str(output)}
    settings.begin_schedule_publication({"id": "schedule"}, row, temporary)
    monkeypatch.setattr(settings, "_alive", lambda _pid: False)
    lstat = Path.lstat

    def fail_entries(path):
        if path == output:
            raise PermissionError("temporarily unavailable")
        return lstat(path)

    monkeypatch.setattr(Path, "lstat", fail_entries)

    settings.recover_schedule_publications()

    assert "run" in settings.load().get("schedule_publications", {})
    assert temporary.exists()


@pytest.mark.parametrize("sidecar", ["not-json", '{"keys":[null]}'])
def test_key_owner_preserves_local_admin_digest_when_sidecar_is_corrupt(tmp_path, monkeypatch, sidecar):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    owner = settings.KeyFileOwner()
    path = settings.keys_file("a" * 64, owner=owner)
    path.write_text(sidecar)

    settings.create_key("laptop", owner=owner)

    records = json.loads(path.read_text())["keys"]
    assert {"name": "basal-ui", "sha256": "a" * 64, "admin": True} in records
    assert any(record["name"] == "laptop" and not record["admin"] for record in records)


@pytest.mark.parametrize("sidecar", ["{}", "not-json", '{"keys":[null]}'])
def test_ownerless_key_mutations_preserve_admin_digest_after_sidecar_corruption(tmp_path, monkeypatch, sidecar):
    monkeypatch.setenv("BASAL_UI_CONFIG", str(tmp_path / "settings.json"))
    path = settings.keys_file("a" * 64)

    path.write_text(sidecar)
    settings.create_key("laptop")
    records = json.loads(path.read_text())["keys"]
    assert {"name": "basal-ui", "sha256": "a" * 64, "admin": True} in records

    path.write_text(sidecar)
    settings.delete_key("laptop")
    records = json.loads(path.read_text())["keys"]
    assert {"name": "basal-ui", "sha256": "a" * 64, "admin": True} in records
