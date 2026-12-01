"""Traversal and redaction helpers for nested History media contexts."""

import re

_REDACTED = re.compile(r"<\d+ bytes>")


def walk_media(value, context=None, path=(), audio_context=None):
    """Yield ``(path, context, kind, value, is_audio, is_redacted)`` media fields."""
    if isinstance(value, dict):
        kind = value.get("type")
        for key, item in value.items():
            child = (*path, key)
            redacted = (
                (context == "native" and key == "data")
                or (context == "alias" and key == "data")
                or (context == "payload" and key in ("data", "url"))
                or (
                    context == "decision"
                    and kind in ("input_image", "input_audio")
                    and key in ("data", "image_url", "audio_url", "content")
                )
            )
            audio = (
                (audio_context == "native" and kind == "audio" and key == "data")
                or (audio_context == "alias" and key == "data")
                or (audio_context == "audio_payload" and key in ("data", "url"))
                or (audio_context == "decision" and kind == "input_audio" and key in ("data", "audio_url", "content"))
            )
            if isinstance(item, str) and (redacted or audio):
                yield child, context, kind, item, audio, redacted
                continue

            next_context = None
            next_audio_context = None
            if not path and key == "media":
                next_context, next_audio_context = "native", "native"
            elif not path and key == "images":
                next_context = "alias"
            elif not path and key == "audio":
                next_context, next_audio_context = "alias", "alias"
            elif not path and key == "input":
                next_context, next_audio_context = "decision", "decision"
            elif (
                context == "decision"
                and kind in ("input_image", "input_audio")
                and key in ("input_audio", "image_url", "audio_url")
            ):
                next_context = "payload"
            if audio_context == "decision" and kind == "input_audio" and key in ("input_audio", "audio_url"):
                next_audio_context = "audio_payload"

            child_context = next_context if next_context is not None else "decision" if context == "decision" else None
            child_audio_context = (
                next_audio_context
                if next_audio_context is not None
                else "decision"
                if audio_context == "decision"
                else None
            )
            yield from walk_media(item, child_context, child, child_audio_context)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if context == "alias" and isinstance(item, str):
                yield (*path, index), context, None, item, audio_context == "alias", True
            else:
                yield from walk_media(item, context, (*path, index), audio_context)
    elif context == "alias" and isinstance(value, str):
        is_audio = audio_context == "alias" and path and isinstance(path[-1], int)
        yield path, context, None, value, is_audio, True


def strip_media(value):
    """Replace recognized media strings with their character count."""
    replacements = {
        path: f"<{len(item)} bytes>" for path, _context, _kind, item, _audio, redacted in walk_media(value) if redacted
    }

    def replace(node, path=()):
        if isinstance(node, dict):
            out = {}
            for key, item in node.items():
                child = (*path, key)
                out[key] = replacements[child] if child in replacements else replace(item, child)
            return out
        if isinstance(node, list):
            out = []
            for index, item in enumerate(node):
                child = (*path, index)
                out.append(replacements[child] if child in replacements else replace(item, child))
            return out
        return node

    return replace(value)


def contains_redacted_media(value):
    """Return whether any recognized media field already contains a redaction marker."""
    return any(
        _REDACTED.fullmatch(item) is not None
        for _path, _context, _kind, item, _audio, redacted in walk_media(value)
        if redacted
    )


def audio_paths(value, context=None, path=()):
    """Yield retained audio payload paths and values from the shared media traversal."""
    for media_path, _context, _kind, item, is_audio, _redacted in walk_media(value, context, path):
        if is_audio:
            yield media_path, item
