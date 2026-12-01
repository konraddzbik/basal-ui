"""Persistent basal-ui settings: the models directory, the API server and its keys, the loaded models, the memory budget.

Every change is a read-modify-write of one JSON file under a thread and inter-process lock, written atomically (a private
temp file renamed over the old one), so concurrent requests and processes never lose each other's changes. The file and
the basal-serve key file hold SHA-256 digests of API keys only and are readable by the owner alone (0600)."""

import errno
import functools
import hashlib
import json
import math
import os
import re
import secrets
import sys
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

from huggingface_hub.constants import HF_HUB_CACHE

DEFAULT_SERVE = {
    "enabled": False,
    "host": "127.0.0.1",
    "port": 8000,
    "require_key": False,
    "max_len": 4096,
    "cors_origins": [],
    "log_decisions": "",
    "mcp": False,
}
KEY_NAME = re.compile(r"[\w][\w .-]{0,63}\Z")
_internal_sha256 = None
_LOCK = threading.RLock()
_LOCK_STATE = threading.local()

SETTINGS_PATH = Path(os.environ.get("BASAL_UI_CONFIG", "~/.config/basal-ui/settings.json")).expanduser()


def _settings_path() -> Path:
    return Path(os.environ.get("BASAL_UI_CONFIG", SETTINGS_PATH)).expanduser()


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _LOCK:
            depth = getattr(_LOCK_STATE, "depth", 0)
            if depth:
                _LOCK_STATE.depth = depth + 1
                try:
                    return fn(*args, **kwargs)
                finally:
                    _LOCK_STATE.depth -= 1
            path = _settings_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if os.name == "posix":
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX)
                elif os.name == "nt":
                    import msvcrt

                    if os.fstat(fd).st_size == 0:
                        os.write(fd, b"\0")
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                _LOCK_STATE.depth = 1
                try:
                    return fn(*args, **kwargs)
                finally:
                    _LOCK_STATE.depth = 0
                    if os.name == "posix":
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    elif os.name == "nt":
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            finally:
                os.close(fd)

    return wrapper


def check_updates() -> bool:
    return load().get("check_updates", True) is not False


@_locked
def set_check_updates(enabled: bool) -> bool:
    if not isinstance(enabled, bool):
        raise ValueError("check_updates must be a boolean")
    data = load()
    data["check_updates"] = enabled
    save(data)
    return enabled


class HistoryAudioPolicyError(OSError):
    """The saved audio policy cannot be read or changed safely."""


def _read_settings_object(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Settings are not an object.")
    return value


def _audio_policy_data():
    try:
        value = _read_settings_object(_settings_path())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, UnicodeError) as exc:
        raise HistoryAudioPolicyError("History audio policy unavailable") from exc
    if "keep_history_audio" in value and not isinstance(value["keep_history_audio"], bool):
        raise HistoryAudioPolicyError("History audio policy unavailable")
    return value


def keep_history_audio() -> bool:
    from . import history_audio

    if not history_audio.supported():
        return False
    try:
        return _locked(lambda: _audio_policy_data().get("keep_history_audio", False))()
    except OSError as exc:
        raise HistoryAudioPolicyError("History audio policy unavailable") from exc


def set_keep_history_audio(enabled: bool) -> bool:
    from . import history_audio

    if not isinstance(enabled, bool):
        raise ValueError("keep_history_audio must be a boolean")
    if enabled and not history_audio.supported():
        raise ValueError("History audio retention is unavailable on this platform")

    def update():
        data = _audio_policy_data()
        data["keep_history_audio"] = enabled
        save(data)
        return enabled

    try:
        return _locked(update)()
    except (OSError, CorruptSettings) as exc:
        raise HistoryAudioPolicyError("History audio policy unavailable") from exc


def presets(*, strict=False, require_file=False) -> dict:
    value = load(strict=strict, require_file=require_file).get("presets")
    value = value if isinstance(value, dict) else {}
    return {kind: value.get(kind) if isinstance(value.get(kind), dict) else {} for kind in ("load", "request")}


@_locked
def set_preset(kind: str, name: str, value) -> None:
    if kind not in ("load", "request"):
        raise ValueError("kind must be load or request")
    if not isinstance(name, str) or not 1 <= len(name) <= 64 or name[0] in ". ":
        raise ValueError("name must be 1..64 characters and not start with dot or space")
    data = load()
    saved = data.get("presets") if isinstance(data.get("presets"), dict) else {}
    entries = saved.get(kind) if isinstance(saved.get(kind), dict) else {}
    if value is None:
        entries.pop(name, None)
    else:
        entries[name] = value
    saved[kind] = entries
    data["presets"] = saved
    save(data)


@_locked
def mark_models_seen(model_ids) -> None:
    data = load()
    seen = data.get("seen_models", [])
    data["seen_models"] = sorted((set(seen) if isinstance(seen, list) else set()) | set(model_ids))
    save(data)


def seen_models() -> set[str]:
    value = load().get("seen_models", [])
    return set(x for x in value if isinstance(x, str)) if isinstance(value, list) else set()


def update_seen_ids(model_ids) -> list[str]:
    """The ids not seen before; the first check (no seen list yet) marks the whole catalog seen and reports none."""
    model_ids = set(model_ids)
    if not isinstance(load().get("seen_models"), list):
        mark_models_seen(model_ids)
        return []
    return sorted(model_ids - seen_models())


def _write_private(path: Path, text: str) -> None:
    """Replace path with text atomically; the file is created 0600, never briefly readable by others."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(10):
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(16)}.tmp")
        try:
            fd = os.open(tmp, flags, 0o600)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError("Could not create a unique private temporary file")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                try:
                    os.fsync(directory_fd)
                except OSError as exc:
                    if exc.errno not in (errno.EBADF, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                        raise
            finally:
                os.close(directory_fd)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read(*, strict=False, require_file=False) -> dict:
    try:
        return _read_settings_object(_settings_path())
    except FileNotFoundError:
        if strict and require_file:
            raise
        return {}
    except (OSError, ValueError) as exc:
        if strict:
            raise OSError("Could not read settings.") from exc
        return {}


def _migrate_options(value):
    groups = [
        value.get("load_options"),
        (value.get("presets") or {}).get("load") if isinstance(value.get("presets"), dict) else None,
    ]
    entries = [item for group in groups if isinstance(group, dict) for item in group.values() if isinstance(item, dict)]
    models = value.get("last_models") if isinstance(value.get("last_models"), list) else []
    if isinstance(value.get("last_model"), dict):
        models = [*models, value["last_model"]]
    entries += [item["options"] for item in models if isinstance(item, dict) and isinstance(item.get("options"), dict)]
    changed = False
    for item in entries:
        if isinstance(item.get("long_lane"), bool):
            if item["long_lane"]:
                item["long_lane"] = "on"
            else:
                item.pop("long_lane")  # inherit the installed Engine's default
            changed = True
        if isinstance(item.get("soam"), bool):
            item["soam"] = "auto" if item["soam"] else "off"
            changed = True
    return changed


@_locked
def _migrate_saved_options(*, strict=False, require_file=False):
    value = _read(strict=strict, require_file=require_file)
    if _migrate_options(value):
        save(value)
    return value


def load(*, strict=False, require_file=False) -> dict:
    value = _read(strict=strict, require_file=require_file)
    if _migrate_options(value):
        with suppress(OSError):
            value = _migrate_saved_options(strict=strict, require_file=require_file)
    legacy = value.pop("last_model", None)  # one model before basal-ui loaded several
    if isinstance(legacy, dict) and "last_models" not in value:
        value["last_models"] = [legacy]
    return value


class CorruptSettings(ValueError):
    """The settings file exists but is not a JSON object: saving would replace what the user may still recover."""


@_locked
def save(settings: dict) -> None:
    path = _settings_path()
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        current = {}
    except ValueError:
        current = None
    if not isinstance(current, dict):
        raise CorruptSettings(
            f"{path} is not valid JSON (a settings object); fix or delete it before changing settings"
        )
    _write_private(path, json.dumps(settings, indent=2))


def models_dir() -> Path:
    configured = load().get("models_dir")
    return Path(configured).expanduser() if configured else Path(HF_HUB_CACHE)


@_locked
def set_models_dir(path: str | None) -> Path:
    if path is None:
        value = load()
        value.pop("models_dir", None)
        save(value)
        return Path(HF_HUB_CACHE)
    directory = Path(path).expanduser().resolve()
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"{directory} is not writable") from exc
    if not os.access(directory, os.W_OK):
        raise ValueError(f"{directory} is not writable")
    value = load()
    value["models_dir"] = str(directory)
    save(value)
    return directory


def serve_settings() -> dict:
    value = load().get("serve", {})
    return {**DEFAULT_SERVE, **(value if isinstance(value, dict) else {})}


@_locked
def update_serve(patch: dict) -> dict:
    """Validate a partial update of the API server settings and save it; ValueError names the offending field."""
    allowed = set(DEFAULT_SERVE)
    unknown = set(patch) - allowed
    if unknown:
        raise ValueError(f"unknown serve setting: {min(unknown)}")
    value = {**serve_settings(), **patch}
    for name in ("enabled", "require_key", "mcp"):
        if not isinstance(value[name], bool):
            raise ValueError(f"{name} must be a boolean")  # noqa: TRY004 — setting validation uses ValueError
    if value["host"] not in ("127.0.0.1", "0.0.0.0"):
        raise ValueError("host must be 127.0.0.1 or 0.0.0.0")
    if type(value["port"]) is not int or not 1024 <= value["port"] <= 65535:
        raise ValueError("port must be between 1024 and 65535")
    if type(value["max_len"]) is not int or not 512 <= value["max_len"] <= 131072:
        raise ValueError("max_len must be between 512 and 131072")
    origins = value["cors_origins"]
    if not isinstance(origins, list) or any(
        not isinstance(origin, str) or (origin != "*" and not re.fullmatch(r"https?://[^/\s]+", origin))
        for origin in origins
    ):
        raise ValueError("cors_origins must contain * or origins like https://example.com")
    log_path = value["log_decisions"]
    if not isinstance(log_path, str):
        raise ValueError("log_decisions must be a path or empty")  # noqa: TRY004 — setting validation uses ValueError
    if log_path:
        path = Path(log_path).expanduser().resolve()
        if path.is_dir():
            raise ValueError("decision log path is a directory")
        if not path.parent.is_dir() or not os.access(path.parent, os.W_OK):
            raise ValueError(f"decision log directory is not writable: {path.parent}")
        value["log_decisions"] = str(path)
    if value["mcp"]:
        from basal.mcp_server import available

        message = available()
        if message:
            raise ValueError(message)
    data = load()
    data["serve"] = value
    save(data)
    return value


@_locked
def set_auto_load(enabled: bool) -> bool:
    if not isinstance(enabled, bool):
        raise ValueError("auto_load must be a boolean")  # noqa: TRY004 — setting validation uses ValueError
    data = load()
    data["auto_load"] = enabled
    save(data)
    return enabled


@_locked
def remember_loaded(model_id: str, media: bool, options: dict | None = None) -> None:
    """A model that reached ready, for auto-load at the next start (load order kept), with the load options it was
    started with (only the ones that differ from basal-serve's defaults)."""
    data = load()
    entries = last_models(data)
    entry = {"id": model_id, "media": bool(media), **({"options": options} if options else {})}
    if any(e["id"] == model_id for e in entries):
        entries = [entry if e["id"] == model_id else e for e in entries]
    else:
        entries.append(entry)
    data["last_models"] = entries
    save(data)


def load_options(model_id: str) -> dict:
    """The load options remembered for a model ({} = basal-serve's defaults)."""
    value = (load().get("load_options") or {}).get(model_id)
    return value if isinstance(value, dict) else {}


@_locked
def set_load_options(model_id: str, options: dict | None) -> None:
    data = load()
    saved = data.get("load_options") if isinstance(data.get("load_options"), dict) else {}
    if options:
        saved[model_id] = options
    else:
        saved.pop(model_id, None)
    data["load_options"] = saved
    save(data)


@_locked
def forget_loaded(model_id: str) -> None:
    data = load()
    data["last_models"] = [e for e in last_models(data) if e["id"] != model_id]
    save(data)


def last_models(data: dict | None = None) -> list[dict]:
    value = (load() if data is None else data).get("last_models")
    return [e for e in value if isinstance(e, dict) and isinstance(e.get("id"), str)] if isinstance(value, list) else []


DEFAULT_RESERVE = 2 * 1024**3
MAX_IDLE_UNLOAD_MINUTES = 2**53 - 1


def memory_settings() -> dict:
    value = load().get("memory")
    value = value if isinstance(value, dict) else {}
    budget, reserve = value.get("budget_bytes"), value.get("reserve_bytes", DEFAULT_RESERVE)
    return {
        "budget_bytes": budget if type(budget) is int else None,
        "reserve_bytes": reserve if type(reserve) is int and reserve >= 0 else DEFAULT_RESERVE,
        "idle_unload_minutes": value.get("idle_unload_minutes")
        if type(value.get("idle_unload_minutes")) is int
        and 1 <= value["idle_unload_minutes"] <= MAX_IDLE_UNLOAD_MINUTES
        else None,
    }


@_locked
def with_idle_unload_state(callback):
    data = load()
    revision = data.get("_idle_unload_revision", 0)
    revision = revision if type(revision) is int and revision >= 0 else 0
    return callback(memory_settings()["idle_unload_minutes"], revision)


@_locked
def update_memory(patch: dict) -> dict:
    """budget_bytes: null (the hardware budget) or at least 1 GiB; reserve_bytes: kept free, >= 0."""
    unknown = set(patch) - {"budget_bytes", "reserve_bytes", "idle_unload_minutes"}
    if unknown:
        raise ValueError(f"unknown memory setting: {min(unknown)}")
    previous = memory_settings()
    value = {**previous, **patch}
    if value["budget_bytes"] is not None and (
        type(value["budget_bytes"]) is not int or value["budget_bytes"] < 1024**3
    ):
        raise ValueError("budget_bytes must be null or at least 1 GiB")
    if type(value["reserve_bytes"]) is not int or value["reserve_bytes"] < 0:
        raise ValueError("reserve_bytes must be a non-negative integer")
    idle = value["idle_unload_minutes"]
    if idle is not None and (type(idle) is not int or not 1 <= idle <= MAX_IDLE_UNLOAD_MINUTES):
        raise ValueError(f"idle_unload_minutes must be null or an integer from 1 to {MAX_IDLE_UNLOAD_MINUTES}")
    data = load()
    if idle != previous["idle_unload_minutes"]:
        revision = data.get("_idle_unload_revision", 0)
        data["_idle_unload_revision"] = (revision if type(revision) is int and revision >= 0 else 0) + 1
    data["memory"] = value
    save(data)
    return value


def _sibling(suffix: str) -> Path:
    path = _settings_path()
    return path.with_name(f"{path.stem}.{suffix}")


def stats_path() -> Path:
    return _sibling("stats.json")


def history_path() -> Path:
    return _sibling("history.jsonl")


def _decision_secrets() -> dict:
    path = _sibling("decision-secrets.json")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


@_locked
def decision_secret(server_id: str) -> str | None:
    value = _decision_secrets().get(server_id)
    if value is not None and not isinstance(value, str):
        raise ValueError("stored decision secret must be a string")
    return value


def cascades() -> list[dict]:
    value = load().get("cascades", [])
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


@_locked
def cascade_launch(name: str) -> tuple[dict, str | None]:
    spec = next((row for row in cascades() if row["name"] == name), None)
    if spec is None:
        raise KeyError(name)
    key = decision_secret(f"cascade:{name}") if spec.get("fallback") else None
    return spec, key


@_locked
def set_cascade(spec: dict, replace: bool = False) -> dict:
    if not isinstance(spec, dict):
        raise ValueError("cascade must be an object")
    name = spec.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", name):
        raise ValueError("name must match ^[a-z0-9][a-z0-9-]{0,39}$")
    if not replace and name in {x.get("name") for x in cascades()}:
        raise ValueError(f"cascade {name!r} already exists")
    kind, levels = spec.get("kind"), spec.get("levels")
    if kind not in ("escalate", "blend"):
        raise ValueError("kind must be escalate or blend")
    if (
        not isinstance(levels, list)
        or len(levels) < 2
        or any(not isinstance(x, dict) or not isinstance(x.get("model"), str) or not x["model"] for x in levels)
    ):
        raise ValueError("levels must contain at least two model ids")
    if kind == "escalate":
        if spec.get("weights") is not None:
            raise ValueError("escalation cannot use blend weights")
        for level in levels[:-1]:
            below = level.get("below")
            if isinstance(below, bool) or not isinstance(below, (int, float)) or not 0 < below <= 1:
                raise ValueError("each non-final escalate level needs below in (0, 1]")
        normalized = {
            "name": name,
            "kind": kind,
            "levels": [
                {"model": x["model"], **({"below": x["below"]} if i < len(levels) - 1 else {})}
                for i, x in enumerate(levels)
            ],
            "weights": None,
        }
    else:
        if any("below" in level for level in levels):
            raise ValueError("blend cannot use escalation thresholds")
        weights = spec.get("weights")
        if (
            not isinstance(weights, list)
            or len(weights) != len(levels)
            or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
                for x in weights
            )
        ):
            raise ValueError("blend weights must be positive and match the levels")
        normalized = {"name": name, "kind": kind, "levels": [{"model": x["model"]} for x in levels], "weights": weights}
    fallback = spec.get("fallback")
    if kind == "blend" and fallback is not None:
        raise ValueError("Blend cannot use an LLM fallback")
    secret_id = f"cascade:{name}"
    old_secrets = _decision_secrets()
    new_secrets = dict(old_secrets)
    if fallback is not None:
        if not isinstance(fallback, dict):
            raise ValueError("fallback must be an object or null")
        url = fallback.get("url")
        try:
            parts = urlsplit(url) if isinstance(url, str) else None
            if (
                not parts
                or parts.scheme not in ("http", "https")
                or not parts.hostname
                or parts.username is not None
                or parts.password is not None
                or parts.query
                or parts.fragment
            ):
                raise ValueError("fallback.url must be an http(s) URL without credentials")
            _ = parts.port
        except ValueError as exc:
            raise ValueError(
                "fallback.url must be an http(s) URL without credentials, query or fragment and with a valid port"
            ) from exc
        if not isinstance(fallback.get("model"), str) or not fallback["model"].strip():
            raise ValueError("fallback.model must be a non-empty string")
        for field, default in (("below", 0.5), ("timeout", 60)):
            value = fallback.get(field, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
                or (field == "below" and value > 1)
            ):
                raise ValueError(f"fallback.{field} is out of range")
        tokens = fallback.get("max_tokens", 8192)
        if type(tokens) is not int or tokens < 1:
            raise ValueError("fallback.max_tokens must be a positive integer")
        normalized["fallback"] = {
            k: fallback[k] for k in ("url", "model", "below", "timeout", "max_tokens") if k in fallback
        }
        previous = next((x for x in cascades() if x.get("name") == name), None)
        previous_url = (previous or {}).get("fallback") or {}
        previous_url = previous_url.get("url")
        if previous_url:
            old = urlsplit(previous_url)
            old_origin = (old.scheme.lower(), old.hostname, old.port or (443 if old.scheme.lower() == "https" else 80))
            new_origin = (
                parts.scheme.lower(),
                parts.hostname,
                parts.port or (443 if parts.scheme.lower() == "https" else 80),
            )
            if old_origin != new_origin:
                new_secrets.pop(secret_id, None)
        if fallback.get("key") is not None:
            if not isinstance(fallback["key"], str) or not fallback["key"].strip():
                raise ValueError("fallback.key must be a non-empty string")
            new_secrets[secret_id] = fallback["key"]
    else:
        normalized["fallback"] = None
        new_secrets.pop(secret_id, None)
    data = load()
    data["cascades"] = [x for x in cascades() if x.get("name") != name] + [normalized]
    if new_secrets != old_secrets:
        _write_private(_sibling("decision-secrets.json"), json.dumps(new_secrets, indent=2))
    try:
        save(data)
    except BaseException:
        if new_secrets != old_secrets:
            _write_private(_sibling("decision-secrets.json"), json.dumps(old_secrets, indent=2))
        raise
    return normalized


@_locked
def delete_cascade(name: str) -> None:
    data = load()
    old_secrets = _decision_secrets()
    new_secrets = dict(old_secrets)
    new_secrets.pop(f"cascade:{name}", None)
    data["cascades"] = [x for x in cascades() if x.get("name") != name]
    if new_secrets != old_secrets:
        _write_private(_sibling("decision-secrets.json"), json.dumps(new_secrets, indent=2))
    try:
        save(data)
    except BaseException:
        if new_secrets != old_secrets:
            _write_private(_sibling("decision-secrets.json"), json.dumps(old_secrets, indent=2))
        raise


def decision_servers() -> list[dict]:
    value = load().get("decision_servers", [])
    return [x for x in value if isinstance(x, dict)] if isinstance(value, list) else []


@_locked
def add_decision_server(name: str, url: str, consent: bool, key: str | None = None) -> dict:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    if not isinstance(url, str):
        raise ValueError("url must be an http(s) URL")
    parsed = urlsplit(url.strip())
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("url must be an http(s) URL without credentials, query or fragment")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("url must have a valid port") from exc
    if not isinstance(consent, bool):
        raise ValueError("consent must be a boolean")
    if key is not None and (not isinstance(key, str) or not key.strip()):
        raise ValueError("key must be a non-empty string")
    record = {"id": uuid.uuid4().hex, "name": name.strip(), "url": url.strip().rstrip("/"), "consent": consent}
    data = load()
    data["decision_servers"] = [*decision_servers(), record]
    secrets = _decision_secrets()
    if key:
        _write_private(_sibling("decision-secrets.json"), json.dumps({**secrets, record["id"]: key}, indent=2))
    try:
        save(data)
    except BaseException:
        if key:
            _write_private(_sibling("decision-secrets.json"), json.dumps(secrets, indent=2))
        raise
    return record


@_locked
def remove_decision_server(server_id: str) -> bool:
    data = load()
    servers = decision_servers()
    if not any(x.get("id") == server_id for x in servers):
        return False
    secrets = _decision_secrets()
    if server_id in secrets:
        _write_private(
            _sibling("decision-secrets.json"),
            json.dumps({k: v for k, v in secrets.items() if k != server_id}, indent=2),
        )
    data["decision_servers"] = [x for x in servers if x.get("id") != server_id]
    try:
        save(data)
    except BaseException:
        if server_id in secrets:
            _write_private(_sibling("decision-secrets.json"), json.dumps(secrets, indent=2))
        raise
    return True


def calibrations_dir(model_id: str) -> Path:
    """Where basal-ui writes the calibration files it fits for a model."""

    return _settings_path().parent / "calibrations" / model_id.replace("/", "--")


def calibration_selection() -> dict:
    """{model id: calibration file basal-serve is started with}; a model without an entry uses its shipped file."""
    value = load().get("calibration")
    return {k: v for k, v in value.items() if isinstance(v, str)} if isinstance(value, dict) else {}


def attached_models() -> list[dict]:
    value = load().get("attached", [])
    return [record for record in value if isinstance(record, dict)] if isinstance(value, list) else []


def finetune_results() -> list[dict]:
    value = load().get("finetune", [])
    return [record for record in value if isinstance(record, dict)] if isinstance(value, list) else []


@_locked
def put_finetune(record: dict) -> None:
    data = load()
    records = data.get("finetune", [])
    if not isinstance(records, list):
        raise ValueError("fine-tune registry is corrupt")
    key = (record["id"], record["name"])
    data["finetune"] = [r for r in records if not isinstance(r, dict) or (r.get("id"), r.get("name")) != key] + [record]
    save(data)


@_locked
def remove_finetune(model_id: str, name: str) -> None:
    data = load()
    records = data.get("finetune", [])
    if not isinstance(records, list):
        raise ValueError("fine-tune registry is corrupt")
    data["finetune"] = [
        r for r in records if not isinstance(r, dict) or (r.get("id"), r.get("name")) != (model_id, name)
    ]
    save(data)


@_locked
def add_attached(record: dict) -> None:
    required = ("id", "base", "revision", "out_dir", "format", "created")
    if not isinstance(record, dict) or any(key not in record for key in required):
        raise ValueError("attached model record is incomplete")
    data = load()
    attached = data.get("attached")
    attached = attached if isinstance(attached, list) else []
    if any(item.get("id") == record["id"] for item in attached if isinstance(item, dict)):
        raise ValueError(f"attached model {record['id']!r} already exists")
    data["attached"] = [*attached, record]
    save(data)


@_locked
def remove_attached(model_id: str) -> dict:
    data = load()
    attached = data.get("attached")
    attached = attached if isinstance(attached, list) else []
    record = next((item for item in attached if isinstance(item, dict) and item.get("id") == model_id), None)
    if record is None:
        raise ValueError(f"unknown attached model {model_id!r}")
    data["attached"] = [item for item in attached if item is not record]
    selection = data.get("calibration")
    if isinstance(selection, dict):
        selection.pop(model_id, None)
    save(data)
    return record


@_locked
def select_calibration(model_id: str, path: str | None) -> None:
    """Use `path` for the model from its next start; None returns it to the shipped calibration."""
    data = load()
    selection = calibration_selection() | ({model_id: path} if path else {})
    if not path:
        selection.pop(model_id, None)
    data["calibration"] = selection
    save(data)


def keys() -> list[dict]:
    value = load().get("api_keys", [])
    return value if isinstance(value, list) else []


@_locked
def create_key(name: str) -> tuple[dict, str]:
    """A new API key -> (its public record, the secret). Only the secret's SHA-256 is stored: the secret is returned
    this once."""
    if not isinstance(name, str) or not KEY_NAME.fullmatch(name):
        raise ValueError("name must be 1–64 letters, digits, spaces, dots, underscores or hyphens")
    if name == "basal-ui":
        raise ValueError("basal-ui is reserved for the app's own key")
    data = load()
    records = data.get("api_keys", [])
    if any(record.get("name") == name for record in records):
        raise ValueError(f"API key {name!r} already exists")
    secret = "bsl_" + secrets.token_urlsafe(32)
    record = {
        "name": name,
        "sha256": hashlib.sha256(secret.encode()).hexdigest(),
        "prefix": secret[:8],
        "created": int(time.time()),
    }
    data["api_keys"] = [*records, record]
    save(data)
    _sync_key_files(data)
    return {k: v for k, v in record.items() if k != "sha256"}, secret


@_locked
def delete_key(name: str) -> None:
    """Revoke a key: a running basal-serve re-reads the key file on its next request."""
    data = load()
    records = data.get("api_keys", [])
    remaining = [record for record in records if record.get("name") != name]
    if len(remaining) == len(records):
        raise ValueError(f"unknown API key {name!r}")
    data["api_keys"] = remaining
    save(data)
    _sync_key_files(data)


# Each basal-ui process writes a key file next to the settings file: <stem>.keys-<pid>.json holds the user's keys
# (shared, from the settings) plus that process's internal admin key; the API server reads it. Two basal-ui instances
# on one settings file therefore never overwrite each other's internal key, and key changes reach each file.
def _keys_path(pid: int | None = None) -> Path:
    settings_path = _settings_path()
    return settings_path.with_name(f"{settings_path.stem}.keys-{os.getpid() if pid is None else pid}.json")


def _user_records(data: dict) -> list[dict]:
    return [{"name": record["name"], "sha256": record["sha256"], "admin": False} for record in data.get("api_keys", [])]


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        try:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel.WaitForSingleObject.restype = wintypes.DWORD
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel.CloseHandle.restype = wintypes.BOOL
            handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            if not handle:
                return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such process
            try:
                return kernel.WaitForSingleObject(handle, 0) != 0  # WAIT_OBJECT_0: process exited
            finally:
                kernel.CloseHandle(handle)
        except (AttributeError, OSError):
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _sync_key_files(data: dict) -> None:
    """Rewrite every live instance's key file with the current user keys; drop the files of dead processes."""
    settings_path = _settings_path()
    prefix = f"{settings_path.stem}.keys-"
    for path in settings_path.parent.iterdir():
        if not path.name.startswith(prefix) or not path.name.endswith(".json"):
            continue
        try:
            pid = int(path.name[len(prefix) : -len(".json")])
        except ValueError:
            continue
        if pid <= 0:
            continue
        if not _alive(pid):
            path.unlink(missing_ok=True)
            continue
        if pid == os.getpid():
            internal = [{"name": "basal-ui", "sha256": _internal_sha256, "admin": True}] if _internal_sha256 else []
        else:
            try:
                internal = [r for r in json.loads(path.read_text(encoding="utf-8"))["keys"] if r.get("admin")]
            except (OSError, ValueError, KeyError, TypeError):
                internal = []
        _write_private(path, json.dumps({"keys": _user_records(data) + internal}, indent=2))


@_locked
def keys_file(internal_sha256: str) -> Path:
    """This process's API server key file (format: basal_ui/auth.py): the user's keys and this app's own admin key."""
    global _internal_sha256
    _internal_sha256 = internal_sha256
    path = _keys_path()
    records = _user_records(load()) + [{"name": "basal-ui", "sha256": internal_sha256, "admin": True}]
    _write_private(path, json.dumps({"keys": records}, indent=2))
    return path


@_locked
def remove_keys_file() -> None:
    """Called when basal-ui exits: its API server is gone, so is its key file."""
    _keys_path().unlink(missing_ok=True)


def _schedule_settings() -> dict:
    """Read scheduling state without treating unreadable or corrupt settings as absent."""
    path = _settings_path()
    try:
        return _read_settings_object(path)
    except FileNotFoundError:
        if path.is_symlink():
            raise CorruptSettings(f"{path} points to a missing settings file") from None
        return {}
    except (ValueError, UnicodeDecodeError) as exc:
        raise CorruptSettings(f"{path} is not valid JSON (a settings object)") from exc


@_locked
def schedules() -> list[dict]:
    value = _schedule_settings().get("schedules", [])
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError("invalid schedules in settings")
    return value


@_locked
def update_schedules(change, reset_state_id=None):
    data = _schedule_settings()
    rows = data.get("schedules", [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("invalid schedules in settings")
    before = {row.get("id") for row in rows}
    result = change(rows)
    data["schedules"] = rows
    states = data.get("schedule_state")
    if isinstance(states, dict):
        for schedule_id in before - {row.get("id") for row in rows}:
            states.pop(schedule_id, None)
        if reset_state_id is not None:
            states.setdefault(reset_state_id, {})["failures"] = 0
            states[reset_state_id].pop("scan", None)
    save(data)
    return result


def try_schedule_lock():
    """Take an exclusive scheduler lease, released on close or process exit."""
    path = _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path) + ".scheduler.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name == "posix":
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            raise RuntimeError("scheduled Batch requires OS file locking")
        return os.fdopen(fd, "rb")
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return None
        raise
    except BaseException:
        os.close(fd)
        raise


@_locked
def reserve_schedule(spec, start):
    """Reserve a job only while its persisted definition still matches."""
    rows = _schedule_settings().get("schedules", [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("invalid schedules in settings")
    if not any(row == spec for row in rows):
        return None
    return start()


@_locked
def complete_schedule_scan(spec, scan):
    data = _schedule_settings()
    if spec not in data.get("schedules", []):
        return
    state = data.get("schedule_state", {}).get(spec["id"], {})
    if state.get("scan") == scan:
        state["last_scan"] = scan["at"]
        state.pop("scan")
        save(data)


def schedule_history_path() -> Path:
    path = _settings_path()
    return path.with_name(f"{path.stem}.schedules.jsonl")


@_locked
def _schedule_history() -> list[dict]:
    path = schedule_history_path()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"invalid schedule history: {path}")
    return rows


def _write_schedule_history(rows):
    encoded = [json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in rows]
    if encoded and len(encoded[-1].encode("utf-8")) > 1024 * 1024:
        raise ValueError("schedule history record exceeds the rotation limit")
    size, kept = 0, []
    for line in reversed(encoded):
        size += len(line.encode("utf-8"))
        if size > 1024 * 1024:
            break
        kept.append(line)
    _write_private(schedule_history_path(), "".join(reversed(kept)))


@_locked
def schedule_history() -> list[dict]:
    rows = _schedule_history()
    data = _schedule_settings()
    pending = data.get("schedule_history_pending")
    if pending is not None:
        if not isinstance(pending, dict) or not isinstance(pending.get("run_id"), str):
            raise ValueError("invalid pending schedule history")
        if not any(row.get("run_id") == pending["run_id"] for row in rows):
            _write_schedule_history([*rows, pending])
            rows = _schedule_history()
        data.pop("schedule_history_pending")
        save(data)
    return rows


@_locked
def schedule_runs(schedule_id: str, cursor: int = 0) -> dict:
    rows = [row for row in reversed(schedule_history()) if row.get("schedule") == schedule_id]
    return {"runs": rows[cursor : cursor + 100], "next_cursor": cursor + 100 if cursor + 100 < len(rows) else None}


@_locked
def schedule_state(schedule_id: str) -> dict:
    states = _schedule_settings().get("schedule_state", {})
    if not isinstance(states, dict) or not isinstance(states.get(schedule_id, {}), dict):
        raise ValueError("invalid schedule state in settings")
    return states.get(schedule_id, {})


@_locked
def update_schedule_state(schedule_id: str, change, expected_spec=None) -> bool:
    data = _schedule_settings()
    if expected_spec is not None and expected_spec not in data.get("schedules", []):
        return False
    states = data.get("schedule_state", {})
    if not isinstance(states, dict) or not isinstance(states.get(schedule_id, {}), dict):
        raise ValueError("invalid schedule state in settings")
    state = states.setdefault(schedule_id, {})
    change(state)
    data["schedule_state"] = states
    save(data)
    return True


@_locked
def append_schedule_run(row: dict, spec: dict, checkpoint: bool = False) -> None:
    row = dict(row)
    matched = row.pop("_matched", None)
    if len((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")) > 1024 * 1024:
        raise ValueError("schedule history record exceeds the rotation limit")
    current = schedule_history()
    if any(item.get("run_id") == row["run_id"] for item in current):
        data = _schedule_settings()
        publications = data.get("schedule_publications")
        if isinstance(publications, dict) and row["run_id"] in publications:
            publications.pop(row["run_id"])
            save(data)
        return
    data = _schedule_settings()
    definitions = data.get("schedules", [])
    live = next((item for item in definitions if item.get("id") == spec["id"]), None)
    if live is not None and live.get("_token") == spec.get("_token"):
        states = data.setdefault("schedule_state", {})
        state = states.setdefault(spec["id"], {})
        scan = state.get("scan")
        if live == spec and isinstance(scan, dict) and scan.get("spec") == spec and matched in scan.get("items", []):
            scan["items"].remove(matched)
        if checkpoint:
            state.setdefault("processed", {})[row["file"]] = [row["size"], row["mtime"]]
        if row.get("error") and live == spec:
            state["failures"] = state.get("failures", 0) + 1
            if state["failures"] >= 3:
                live.update(
                    paused=True,
                    paused_reason="paused after three consecutive failed runs",
                    paused_reason_code="schedule_auto_paused",
                )
        elif live == spec and not row.get("skipped") and not row.get("cancelled"):
            state["failures"] = 0
    publications = data.get("schedule_publications")
    if isinstance(publications, dict):
        publications.pop(row["run_id"], None)
    if row.get("skipped") in ("model not loaded", "model not ready"):
        latest = next(
            (
                entry
                for entry in reversed(current)
                if entry.get("schedule") == row["schedule"] and entry.get("file") == row.get("file")
            ),
            None,
        )
        if latest is not None and all(latest.get(key) == row.get(key) for key in ("model", "size", "mtime", "skipped")):
            save(data)
            return
    data["schedule_history_pending"] = row
    save(data)
    _write_schedule_history([*current, row])
    data.pop("schedule_history_pending")
    save(data)


@_locked
def begin_schedule_publication(spec: dict, row: dict, temporary: Path) -> None:
    stat = temporary.stat()
    data = _schedule_settings()
    publications = data.setdefault("schedule_publications", {})
    if not isinstance(publications, dict):
        raise ValueError("invalid schedule publication state")
    publications[row["run_id"]] = {
        "spec": spec,
        "row": row,
        "temporary": str(temporary),
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "owner_pid": os.getpid(),
    }
    save(data)


@_locked
def recover_schedule_publications() -> None:
    data = _schedule_settings()
    publications = data.get("schedule_publications", {})
    if not isinstance(publications, dict):
        raise ValueError("invalid schedule publication state")
    for run_id, intent in list(publications.items()):
        if (
            not isinstance(intent, dict)
            or not isinstance(intent.get("row"), dict)
            or not isinstance(intent.get("spec"), dict)
        ):
            raise ValueError("invalid schedule publication state")
        row, spec = intent["row"], intent["spec"]
        owner = intent.get("owner_pid")
        if type(owner) is not int or owner <= 0:
            raise ValueError("invalid schedule publication owner")
        if _alive(owner):
            continue
        temporary = Path(intent["temporary"])
        output = Path(row["output"])
        if temporary.parent != output.parent or not temporary.name.startswith(".basal-ui-schedule-"):
            raise ValueError("invalid schedule publication temporary path")
        try:
            output_stat = output.lstat()
            published = (output_stat.st_dev, output_stat.st_ino) == (intent["device"], intent["inode"])
        except FileNotFoundError:
            published = False
        except OSError:
            continue
        if published:
            recovered = {**row, "duration": None, "reason": "recovered after interruption"}
            append_schedule_run(recovered, spec, checkpoint=True)
        else:
            data = _schedule_settings()
            data["schedule_publications"].pop(run_id, None)
            save(data)
        try:
            stat = temporary.lstat()
            if (stat.st_dev, stat.st_ino) == (intent["device"], intent["inode"]):
                temporary.unlink()
        except OSError:
            pass
