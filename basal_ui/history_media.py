"""Traversal and redaction helpers for nested History media contexts."""

import re

_REDACTED = re.compile(r"<\d+ bytes>")


def walk_media(value, context=None, path=(), audio_context=None):
    """Yield ``(path, context, kind, value, is_audio, is_redacted)`` media fields."""
    pending = [("visit", value, context, path, audio_context)]
    while pending:
        entry = pending.pop()
        if entry[0] == "field":
            yield entry[1:]
            continue

        _, node, node_context, node_path, node_audio_context = entry
        if isinstance(node, dict):
            kind = node.get("type")
            for key, item in reversed(node.items()):
                child = (*node_path, key)
                redacted = (
                    (node_context == "native" and key == "data")
                    or (node_context == "alias" and key == "data")
                    or (node_context == "payload" and key in ("data", "url"))
                    or (
                        node_context == "decision"
                        and kind in ("input_image", "input_audio")
                        and key in ("data", "image_url", "audio_url", "content")
                    )
                )
                audio = (
                    (node_audio_context == "native" and kind == "audio" and key == "data")
                    or (node_audio_context == "alias" and key == "data")
                    or (node_audio_context == "audio_payload" and key in ("data", "url"))
                    or (
                        node_audio_context == "decision"
                        and kind == "input_audio"
                        and key in ("data", "audio_url", "content")
                    )
                )
                if isinstance(item, str) and (redacted or audio):
                    pending.append(("field", child, node_context, kind, item, audio, redacted))
                    continue

                next_context = None
                next_audio_context = None
                if not node_path and key == "media":
                    next_context, next_audio_context = "native", "native"
                elif not node_path and key == "images":
                    next_context = "alias"
                elif not node_path and key == "audio":
                    next_context, next_audio_context = "alias", "alias"
                elif not node_path and key == "input":
                    next_context, next_audio_context = "decision", "decision"
                elif (
                    node_context == "decision"
                    and kind in ("input_image", "input_audio")
                    and key in ("input_audio", "image_url", "audio_url")
                ):
                    next_context = "payload"
                if node_audio_context == "decision" and kind == "input_audio" and key in ("input_audio", "audio_url"):
                    next_audio_context = "audio_payload"

                child_context = (
                    next_context if next_context is not None else "decision" if node_context == "decision" else None
                )
                child_audio_context = (
                    next_audio_context
                    if next_audio_context is not None
                    else "decision"
                    if node_audio_context == "decision"
                    else None
                )
                pending.append(("visit", item, child_context, child, child_audio_context))
        elif isinstance(node, list):
            for index in reversed(range(len(node))):
                item = node[index]
                child = (*node_path, index)
                if node_context == "alias" and isinstance(item, str):
                    pending.append(("field", child, node_context, None, item, node_audio_context == "alias", True))
                else:
                    pending.append(("visit", item, node_context, child, node_audio_context))
        elif node_context == "alias" and isinstance(node, str):
            is_audio = node_audio_context == "alias" and node_path and isinstance(node_path[-1], int)
            yield node_path, node_context, None, node, is_audio, True


def strip_media(value):
    """Replace recognized media strings with their character count."""
    replacements = {
        path: f"<{len(item)} bytes>" for path, _context, _kind, item, _audio, redacted in walk_media(value) if redacted
    }
    if isinstance(value, dict):
        result = {}
    elif isinstance(value, list):
        result = [None] * len(value)
    else:
        return value

    pending = [(value, result, ())]
    while pending:
        source, target, path = pending.pop()
        if isinstance(source, dict):
            for key, item in source.items():
                child = (*path, key)
                if child in replacements:
                    target[key] = replacements[child]
                elif isinstance(item, dict):
                    target[key] = {}
                    pending.append((item, target[key], child))
                elif isinstance(item, list):
                    target[key] = [None] * len(item)
                    pending.append((item, target[key], child))
                else:
                    target[key] = item
        else:
            for index, item in enumerate(source):
                child = (*path, index)
                if child in replacements:
                    target[index] = replacements[child]
                elif isinstance(item, dict):
                    target[index] = {}
                    pending.append((item, target[index], child))
                elif isinstance(item, list):
                    target[index] = [None] * len(item)
                    pending.append((item, target[index], child))
                else:
                    target[index] = item

    return result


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
