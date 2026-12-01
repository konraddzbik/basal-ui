"""Traversal and redaction helpers for nested History media contexts."""

import re

_REDACTED = re.compile(r"<\d+ bytes>")


def walk_media(value, context=None, path=()):
    """Yield media fields as ``(path, context, kind, value)`` in document order."""
    if isinstance(value, dict):
        kind = value.get("type")
        for key, item in value.items():
            child = (*path, key)
            if isinstance(item, str) and (
                (context == "native" and key == "data")
                or (context == "alias" and key == "data")
                or (context == "payload" and key in ("data", "url"))
                or (
                    context == "decision"
                    and kind in ("input_image", "input_audio")
                    and key in ("data", "image_url", "audio_url", "content")
                )
            ):
                yield child, context, kind, item
                continue
            child_context = None
            if not path and key == "media":
                child_context = "native"
            elif not path and key in ("images", "audio"):
                child_context = "alias"
            elif not path and key == "input":
                child_context = "decision"
            elif (
                context == "decision"
                and kind in ("input_image", "input_audio")
                and key in ("input_audio", "image_url", "audio_url")
            ):
                child_context = "payload"
            next_context = child_context if child_context is not None else "decision" if context == "decision" else None
            yield from walk_media(item, next_context, child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if context == "alias" and isinstance(item, str):
                yield (*path, index), context, None, item
            else:
                yield from walk_media(item, context, (*path, index))
    elif context == "alias" and isinstance(value, str):
        yield path, context, None, value


def strip_media(value):
    """Replace recognized media strings with their character count."""
    replacements = {path: f"<{len(item)} bytes>" for path, _context, _kind, item in walk_media(value)}

    def replace(node, path=()):
        if isinstance(node, dict):
            return {key: replacements.get((*path, key), replace(item, (*path, key))) for key, item in node.items()}
        if isinstance(node, list):
            return [replacements.get((*path, index), replace(item, (*path, index))) for index, item in enumerate(node)]
        return node

    return replace(value)


def contains_redacted_media(value):
    """Return whether any recognized media field already contains a redaction marker."""
    return any(_REDACTED.fullmatch(item) is not None for _path, _context, _kind, item in walk_media(value))


def audio_paths(value, context=None, path=()):
    """Yield audio payload paths and values using the shared context traversal."""
    for media_path, media_context, kind, item in walk_media(value, context, path):
        if (media_context == "native" and kind == "audio" and media_path[-1] == "data") or (
            media_context == "alias" and media_path[0] == "audio"
        ):
            yield media_path, item
        elif media_context == "payload" and media_path[-1] in ("data", "url"):
            # Audio payload contexts are entered only through input_audio/audio_url below.
            parent = media_path[:-1]
            # The walker also visits image_url payloads, which History audio does not retain.
            if "audio" in parent:
                yield media_path, item
        elif (
            media_context == "decision" and kind == "input_audio" and media_path[-1] in ("data", "audio_url", "content")
        ):
            yield media_path, item
