"""System One request validation and OpenAI Decisions translation for basal-ui's API server."""

import base64
import math
import re
import time
import uuid

import httpx
from starlette.responses import JSONResponse

DECISIONS = ("/v1/decisions", "/decisions")
STATUS_CODES = {422: "INVALID_REQUEST", 503: "OUT_OF_MEMORY", 500: "INTERNAL_ERROR"}  # basal-serve's http_status


def openai_error_body(status, message, code, param=None):
    typ = "authentication_error" if status == 401 else "server_error" if status >= 500 else "invalid_request_error"
    return {"error": {"message": message, "type": typ, "param": param, "code": code}}


def openai_error(status, message, code, param=None):
    return JSONResponse(openai_error_body(status, message, code, param), status_code=status)


def systemone_error_body(status, message, code):
    data = {"error": message, "code": code}
    if status == 422:
        data["detail"] = [{"loc": ["body"], "msg": message, "type": "value_error"}]
    return data


def _error_args(e):
    """(status, message, code, param) of a refused request: the ValueError((status, message, code[, param])) raised
    here, else 422 INVALID_REQUEST with the exception's text."""
    error = (
        e.args[0]
        if isinstance(e, ValueError) and e.args and isinstance(e.args[0], tuple)
        else (422, str(e), "INVALID_REQUEST")
    )
    return error[0], error[1], error[2], error[3] if len(error) > 3 else None


def _child_error(response):
    """(status, message, code) of a failed basal-serve reply: {"error": message} with its http_status (2.4.1), plus
    the engine's own "code" (2.5.0), which wins over the code derived from the status."""
    try:
        data = response.json()
        message = data["error"]
    except (ValueError, KeyError, TypeError):
        data, message = {}, response.text
    status = response.status_code
    code = data.get("code") if isinstance(data, dict) else None
    return status, str(message), code if isinstance(code, str) and code else STATUS_CODES.get(status, "UPSTREAM_ERROR")


def child_request(path, body):
    """A request basal-ui answers on `path` (System One, or OpenAI Decisions on DECISIONS) as (the body for the
    basal-serve child's /v1/systemone, reply), reply(child response) being the answer in the path's shape with typed
    errors; an invalid request is (None, the error reply) and never reaches the child."""
    if path in DECISIONS:
        try:
            internal, spec, values = decision_body(body)
        except (ValueError, KeyError, TypeError) as e:
            status, message, code, param = _error_args(e)
            return None, httpx.Response(status, json=openai_error_body(status, message, code, param))

        def decisions_reply(response):
            if response.status_code != 200:
                status, message, code = _child_error(response)
                headers = {"Retry-After": response.headers["Retry-After"]} if "Retry-After" in response.headers else {}
                return httpx.Response(status, json=openai_error_body(status, message, code), headers=headers)
            try:
                return httpx.Response(200, json=decision_response(response.json(), spec, values))
            except (AttributeError, KeyError, TypeError, ValueError):
                return httpx.Response(502, json=openai_error_body(502, "invalid decision response", "UPSTREAM_ERROR"))

        return internal, decisions_reply
    try:
        validate_systemone(body)
        internal = systemone_media(body)
    except (ValueError, KeyError, TypeError) as e:
        status, message, code, _ = _error_args(e)
        return None, httpx.Response(status, json=systemone_error_body(status, message, code))

    def systemone_reply(response):
        if response.status_code == 200:
            return response
        status, message, code = _child_error(response)
        headers = {"Retry-After": response.headers["Retry-After"]} if "Retry-After" in response.headers else {}
        return httpx.Response(status, json=systemone_error_body(status, message, code), headers=headers)

    return internal, systemone_reply


MAX_MEDIA_BYTES = 20 * 1024 * 1024  # basal/media.py MAX_BYTES


def _decoded_size(encoded, status, what):
    """Bytes a base64 string decodes to; the length bound is checked first so an oversized item never gets decoded."""
    if len(encoded) > ((MAX_MEDIA_BYTES + 2) // 3) * 4:
        raise ValueError((status, "media item exceeds 20 MiB", "INVALID_REQUEST"))
    try:
        size = len(base64.b64decode(encoded, validate=True))
    except Exception:
        raise ValueError((status, f"{what} must be valid base64", "INVALID_REQUEST")) from None
    if size > MAX_MEDIA_BYTES:
        raise ValueError((status, "media item exceeds 20 MiB", "INVALID_REQUEST"))
    return size


def _data_url(value, expected_type, status=400):
    """(mime, base64 payload, decoded size) of a data URL with the expected MIME type; remote URLs are refused."""
    if not isinstance(value, str):
        raise ValueError((status, "media URL must be a data URL", "INVALID_REQUEST"))
    if value.startswith(("http://", "https://")):
        raise ValueError((status, "only data: URLs are accepted; basal does not fetch remote media", "INVALID_REQUEST"))
    match = re.fullmatch(r"data:([^;,]+);base64,(.+)", value, re.DOTALL)
    if not match:
        raise ValueError((status, "media must be a base64 data URL", "INVALID_REQUEST"))
    mime, data = match.group(1), match.group(2)
    if not mime.lower().startswith(f"{expected_type}/"):
        raise ValueError((422, f"media data URL must have {expected_type} MIME type", "INVALID_REQUEST"))
    return mime, data, _decoded_size(data, status, "media data URL")


def systemone_media(body):
    """The vLLM-style `images` / `audio` data-URL arrays folded into basal's `media` items, every item validated."""
    out = dict(body)
    media_value = out.get("media")
    if media_value is not None and not isinstance(media_value, list):
        raise ValueError((422, "media must be an array", "INVALID_REQUEST"))
    media = list(media_value or [])
    image_values, audio_values = out.get("images", []), out.get("audio", [])
    if not isinstance(image_values, list):
        raise ValueError((422, "images must be an array", "INVALID_REQUEST"))
    if not isinstance(audio_values, list):
        raise ValueError((422, "audio must be an array", "INVALID_REQUEST"))
    if len(media) + len(image_values) + len(audio_values) > 8:
        raise ValueError((422, "at most 8 media items", "INVALID_REQUEST"))
    for item in media:
        if (
            not isinstance(item, dict)
            or item.get("type") not in ("image", "audio")
            or not isinstance(item.get("data"), str)
        ):
            raise ValueError((422, "invalid media item", "INVALID_REQUEST"))
        value = item["data"]
        if value.startswith("data:"):
            _data_url(value, item["type"], 422)
        else:
            _decoded_size(value, 422, "media data")
    for field, kind, values in (("images", "image", image_values), ("audio", "audio", audio_values)):
        out.pop(field, None)
        for value in values:
            _, data, _ = _data_url(value, kind, 422)
            media.append({"type": kind, "data": data})
    if media:
        out["media"] = media
    return out


def validate_systemone(body):
    """Shape checks of a System One request before it reaches basal-serve, including the values basal-serve 2.4.1
    answers with a 500 from inside the engine (a non-numeric max_error, set bounds that are not integers)."""
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty object")
    for name, question in questions.items():
        if not isinstance(question, dict):
            raise ValueError(f"question {name!r} must be an object")
        if "type" in question and not isinstance(question["type"], str):
            raise ValueError(f"question {name!r}: type must be a string")
        for field in ("criteria", "levels"):
            value = question.get(field)
            if value is not None and not isinstance(value, (dict, list)):
                raise ValueError(f"question {name!r}: {field} must be an object or array")
        if question.get("max_error") is not None:
            try:
                float(question["max_error"])
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"question {name!r}: max_error must be a number") from None
        if question.get("type") == "multi" or question.get("multi") is True:
            for field in ("min", "max"):
                if question.get(field) is not None:
                    try:
                        int(question[field])
                    except (TypeError, ValueError, OverflowError):
                        raise ValueError(
                            f"question {name!r}: {field} must convert to an integer, got {question[field]!r}"
                        ) from None


def decision_body(body):
    allowed = {"model", "input", "questions", "safety_identifier", "metadata", "store"}
    extra = set(body) - allowed
    if extra:
        raise ValueError((400, f"unsupported parameter: {sorted(extra)[0]}", "unsupported_parameter", sorted(extra)[0]))
    source = body.get("input")
    state, media = "", []
    if isinstance(source, str):
        state = source
    elif isinstance(source, list):
        texts = []
        for msg in source:
            if not isinstance(msg, dict) or msg.get("role", "user") != "user":
                raise ValueError((400, "input messages must have role user", "INVALID_REQUEST"))
            content = msg.get("content", "")
            parts = [{"type": "input_text", "text": content}] if isinstance(content, str) else content
            if not isinstance(parts, list):
                raise ValueError((400, "message content must be text or a list of parts", "INVALID_REQUEST"))
            for part in parts:
                if not isinstance(part, dict):
                    raise ValueError((400, "invalid input part", "INVALID_REQUEST"))
                if part.get("type") == "input_text" and isinstance(part.get("text"), str):
                    texts.append(part["text"])
                elif part.get("type") == "input_image":
                    _, data, size = _data_url(part.get("image_url"), "image")
                    if size > 20 * 1024 * 1024:
                        raise ValueError((400, "media item exceeds 20 MiB", "INVALID_REQUEST"))
                    media.append({"type": "image", "data": data})
                else:
                    raise ValueError((400, "unsupported input part", "INVALID_REQUEST"))
        state = "\n\n".join(texts)
    else:
        raise ValueError((400, "input must be a string or a list of user messages", "INVALID_REQUEST"))
    questions = body.get("questions")
    if not isinstance(questions, list) or not 1 <= len(questions) <= 200:
        raise ValueError((400, "questions must contain 1 to 200 entries", "INVALID_REQUEST"))
    converted, names, values, spec = {}, set(), {}, []
    for i, question in enumerate(questions):
        if not isinstance(question, dict):
            raise ValueError((400, "each question must be an object", "INVALID_REQUEST"))
        permitted = {"type", "name", "instructions", "choices", "levels"}
        if set(question) - permitted:
            field = sorted(set(question) - permitted)[0]
            raise ValueError(
                (400, f"unsupported question field: {field}", "unsupported_parameter", f"questions[{i}].{field}")
            )
        kind, instructions, name = question.get("type"), question.get("instructions"), question.get("name")
        if (
            not isinstance(instructions, str)
            or not instructions.strip()
            or kind not in ("predicate", "choice", "score")
        ):
            raise ValueError((400, "question needs a supported type and non-empty instructions", "INVALID_REQUEST"))
        if name is not None and (not isinstance(name, str) or name in names):
            raise ValueError((400, "question names must be unique strings", "INVALID_REQUEST"))
        if name == "":
            raise ValueError((400, "question names must not be empty", "INVALID_REQUEST"))
        if name is not None:
            names.add(name)
        key = name or f"q{i}"
        while key in converted:
            key = "_" + key
        if kind == "predicate":
            converted[key] = {"type": "noul", "instructions": instructions}
        elif kind == "choice":
            choices = question.get("choices")
            if not isinstance(choices, list) or not 2 <= len(choices) <= 255:
                raise ValueError((400, "choices must contain 2 to 255 entries", "INVALID_REQUEST"))
            crit, vals = {}, []
            for choice in choices:
                if not isinstance(choice, dict) or not isinstance(choice.get("value"), (str, bool)):
                    raise ValueError((400, "choice value must be a string or boolean", "INVALID_REQUEST"))
                value = choice["value"]
                k = str(value).lower() if isinstance(value, bool) else value
                if k in crit:
                    raise ValueError((400, "choice values must be unique after string conversion", "INVALID_REQUEST"))
                crit[k] = choice.get("description")
                vals.append(value)
            converted[key] = {"type": "choice", "instructions": instructions, "criteria": crit}
            values[key] = vals
        else:
            levels = question.get("levels")
            if (
                not isinstance(levels, list)
                or not 2 <= len(levels) <= 10
                or any(not isinstance(x, dict) or not isinstance(x.get("label"), str) for x in levels)
            ):
                raise ValueError((400, "levels must contain 2 to 10 labeled entries", "INVALID_REQUEST"))
            labels = [x["label"] for x in levels]
            if len(set(labels)) != len(labels):
                raise ValueError((400, "score level labels must be unique", "INVALID_REQUEST"))
            criteria = (
                {x["label"]: x.get("description") for x in levels}
                if any(x.get("description") is not None for x in levels)
                else labels
            )
            score_keys = list(criteria) if isinstance(criteria, dict) else [str(i) for i in range(len(criteria))]
            converted[key] = {"type": "score", "instructions": instructions, "criteria": criteria}
            values[key] = {"labels": [x["label"] for x in levels], "keys": score_keys}
        spec.append((name, kind, key))
    internal = {"state": state, "questions": converted}
    if media:
        if len(media) > 8:
            raise ValueError((400, "at most 8 media items", "INVALID_REQUEST"))
        internal["media"] = media
    return internal, spec, values


def decision_response(result, spec, values):
    answers = []
    for name, typ, key in spec:
        ans = result["answers"][key]
        if typ == "predicate":
            answers.append({"type": typ, "name": name, "probability": ans["noul"]})
        elif typ == "choice":
            probabilities = ans["probabilities"]
            fallback = ans.get("answered_by") == "fallback"
            if fallback and ans.get("calibrated") is not False:
                raise ValueError("fallback answer must be uncalibrated")
            choices = {str(v).lower() if isinstance(v, bool) else str(v): v for v in values[key]}
            if probabilities is None:
                if not fallback or ans["confidence"] is not None:
                    raise ValueError("missing choice probabilities")
                probs = None
            else:
                probs = [
                    {"value": v, "probability": probabilities[str(v).lower() if isinstance(v, bool) else str(v)]}
                    for v in values[key]
                ]
            if fallback:
                if ans.get("choice") not in choices:
                    raise ValueError("choice is not in the request")
                chosen = choices[ans["choice"]]
            else:
                chosen = max(probs, key=lambda p: p["probability"])["value"]
            answers.append(
                {"type": typ, "name": name, "choice": chosen, "probabilities": probs, "confidence": ans["confidence"]}
            )
        else:
            probs = [
                {"value": i, "label": label, "probability": ans["probabilities"][values[key]["keys"][i]]}
                for i, label in enumerate(values[key]["labels"])
            ]
            answers.append(
                {
                    "type": typ,
                    "name": name,
                    "score": ans["score"],
                    "probabilities": probs,
                    "confidence": ans["confidence"],
                }
            )
        answers[-1].update(
            {field: ans[field] for field in ("answered_by", "level", "model", "calibrated") if field in ans}
        )
    usage = result.get("usage", {})
    total = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
    return {
        "id": "dec_" + uuid.uuid4().hex,
        "object": "decision",
        "created": int(time.time()),
        "model": result["model"],
        "answers": answers,
        "usage": {
            "input_tokens": usage.get("input_tokens", 0),
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": usage.get("output_tokens", 0),
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": total,
        },
    }


COMPARISON_UNSUPPORTED_TYPES = {"multi", "act", "tool", "classify", "verify", "compress", "extract"}
COMPARISON_UNSUPPORTED_FIELDS = {
    "facts",
    "evidence",
    "max_error",
    "coverage",
    "ask_if",
    "depends_on",
    "multi",
    "think",
    "think_text",
    "early_exit",
}


# Allow rounding drift in upstream probability distributions without modifying them.
COMPARISON_PROBABILITY_TOLERANCE = 1e-3


def _comparison_options(question):
    return question.get("criteria") or (question.get("levels") if question.get("type") == "score" else None)


def comparison_request(body, image_input=False, option_limit=26, hosted=False):
    """Validate the comparison subset before forwarding, including the normal System One boundary."""

    def refuse(detail, code="UNSUPPORTED_FOR_COMPARISON", status=400):
        return httpx.Response(status, json={"error": detail, "code": code})

    try:
        validate_systemone(body)
        normalized = systemone_media(body)
    except (TypeError, ValueError, KeyError) as exc:
        status, message, code, _ = _error_args(exc)
        return refuse(message, code, status)
    for field in COMPARISON_UNSUPPORTED_FIELDS:
        if field in body:
            return refuse(f"Comparison models do not support {field}")
    for name, question in body["questions"].items():
        if question.get("type") not in ("choice", "noul", "score"):
            return refuse(f"Comparison models do not support questions.{name}.type")
        for field in COMPARISON_UNSUPPORTED_FIELDS:
            if field in question:
                return refuse(f"Comparison models do not support questions.{name}.{field}")
        options = _comparison_options(question)
        if (
            question.get("type") in ("choice", "score")
            and isinstance(options, (dict, list))
            and len(options) > option_limit
        ):
            return refuse(
                f"questions.{name} has {len(options)} options; this Comparison model's limit is {option_limit}"
            )
    media = normalized.get("media", [])
    if any(item.get("type") == "audio" for item in media):
        return refuse("Comparison models do not support audio")
    if media and not image_input:
        return refuse("This Comparison model does not report image input")
    if hosted:
        try:
            systemone_to_decisions(normalized)
        except (TypeError, ValueError, KeyError) as exc:
            _, message, _, _ = _error_args(exc)
            return refuse(message)
    return None


def comparison_response(data, request, model):
    """Keep supported Decision values only; diagnostics can echo upstream credentials."""

    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
        raise ValueError("invalid answers")
    answers = {}
    for name, question in request["questions"].items():
        answer = data["answers"].get(name)
        kind = question["type"]
        if not isinstance(answer, dict) or answer.get("type", kind) != kind:
            raise ValueError("missing or invalid answer")
        result = {"type": kind, "calibrated": False}
        probabilities = answer.get("probabilities")
        options = _comparison_options(question)
        if kind in ("choice", "score"):
            if isinstance(options, dict):
                keys = set(options)
            elif isinstance(options, list):
                keys = (
                    {str(i) for i in range(len(options))}
                    if kind == "score"
                    else {str(value).lower() if isinstance(value, bool) else str(value) for value in options}
                )
            else:
                raise ValueError("missing options")
            if not keys or any(not isinstance(key, str) for key in keys):
                raise ValueError("invalid options")
        else:
            keys = {"true", "false"}
        if probabilities is not None:
            if (
                not isinstance(probabilities, dict)
                or set(probabilities) != keys
                or any(not number(value) or not 0 <= value <= 1 for value in probabilities.values())
                or not math.isclose(
                    math.fsum(probabilities.values()), 1.0, rel_tol=0.0, abs_tol=COMPARISON_PROBABILITY_TOLERANCE
                )
            ):
                raise ValueError("invalid probabilities")
            result["probabilities"] = probabilities
        if kind == "choice":
            if probabilities is None:
                raise ValueError("missing probabilities")
            choice, alias = answer.get("choice"), answer.get("answer")
            if choice is not None and alias is not None and choice != alias:
                raise ValueError("inconsistent choice")
            choice = choice if choice is not None else alias
            if choice is None:
                highest = max(probabilities.values())
                winners = [key for key, value in probabilities.items() if value == highest]
                if len(winners) != 1:
                    raise ValueError("ambiguous choice")
                choice = winners[0]
            if isinstance(choice, str):
                selected_key = choice
            elif isinstance(options, list) and any(
                type(choice) is type(value) and choice == value for value in options
            ):
                selected_key = str(choice).lower() if isinstance(choice, bool) else str(choice)
            else:
                raise ValueError("invalid choice")
            if selected_key not in keys:
                raise ValueError("invalid choice")
            result["choice"] = choice
        else:
            field = "noul" if kind == "noul" else "score"
            value = answer.get(field)
            if value is None and kind == "noul" and probabilities is not None:
                value = probabilities["true"]
            if not number(value) or (kind == "noul" and not 0 <= value <= 1):
                raise ValueError("invalid answer value")
            if kind == "score" and (probabilities is None or not 0 <= value <= len(keys) - 1):
                raise ValueError("invalid score")
            if (
                kind == "noul"
                and probabilities is not None
                and not math.isclose(
                    value, probabilities["true"], rel_tol=0.0, abs_tol=COMPARISON_PROBABILITY_TOLERANCE
                )
            ):
                raise ValueError("inconsistent noul")
            result[field] = value
        confidence = answer.get("confidence")
        if confidence is not None:
            if not number(confidence) or not 0 <= confidence <= 1:
                raise ValueError("invalid confidence")
            result["confidence"] = confidence
        answers[name] = result
    usage = data.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    fields = (
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "questions",
        "branches",
        "second_order_branches",
        "longest_prompt_tokens",
    )
    clean_usage = {k: usage[k] for k in fields if k in usage and number(usage[k])}
    truncated = usage.get("truncated")
    if truncated is not None and truncated is not False:
        required = ("dropped_tokens", "state_tokens", "head_tokens", "tail_tokens")
        if not isinstance(truncated, dict) or any(
            type(truncated.get(key)) is not int or truncated[key] < 0 for key in required
        ):
            raise ValueError("invalid truncation information")
        clean_usage["truncated"] = {key: truncated[key] for key in required}
    return {"model": model, "answers": answers, "usage": clean_usage}


def systemone_to_decisions(body):
    """Translate only semantics the Decisions API can carry, refusing all other fields."""
    extra = set(body) - {"model", "state", "questions", "media", "detail"}
    if extra:
        raise ValueError(f"Decisions servers cannot preserve {sorted(extra)[0]}")
    if body.get("detail", "default") != "default":
        raise ValueError("Decisions servers cannot preserve detail")
    if not isinstance(body.get("state", ""), str):
        raise ValueError("Decisions servers require a text state")
    questions = []
    for name, question in body["questions"].items():
        allowed = {"type", "instructions", "criteria", "option_keys"}
        if question.get("type") == "score":
            allowed.add("levels")
        extra = set(question) - allowed
        if extra:
            raise ValueError(f"Decisions servers cannot preserve questions.{name}.{sorted(extra)[0]}")
        if "option_keys" in question and question["option_keys"] not in ("show", "hide"):
            raise ValueError(f"Decisions servers cannot preserve questions.{name}.option_keys")
        instructions = question.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError(f"questions.{name}.instructions must be text for a Decisions server")
        kind = question.get("type")
        item = {"name": name, "instructions": instructions}
        criteria = _comparison_options(question) if kind == "score" else question.get("criteria")
        if kind == "choice":
            if question.get("option_keys") == "hide" and isinstance(criteria, dict):
                if any(not isinstance(v, str) or not v for v in criteria.values()) or len(
                    set(criteria.values())
                ) != len(criteria):
                    raise ValueError(f"questions.{name} needs distinct text options for a Decisions server")
                choices = [{"value": v} for v in criteria.values()]
            elif isinstance(criteria, dict):
                choices = [{"value": k, **({"description": v} if v is not None else {})} for k, v in criteria.items()]
            elif isinstance(criteria, list):
                choices = [{"value": v} for v in criteria]
            else:
                raise ValueError(f"questions.{name}.criteria must list choices")
            if any("description" in choice and not isinstance(choice["description"], str) for choice in choices):
                raise ValueError(f"Decisions servers require text descriptions in questions.{name}.criteria")
            item.update(type="choice", choices=choices)
        elif kind == "noul":
            if criteria:
                raise ValueError(f"Decisions servers cannot preserve questions.{name}.criteria")
            item["type"] = "predicate"
        elif kind == "score":
            if isinstance(criteria, dict):
                levels = [{"label": k, **({"description": v} if v is not None else {})} for k, v in criteria.items()]
            elif isinstance(criteria, list):
                levels = [{"label": v} for v in criteria]
            else:
                raise ValueError(f"questions.{name}.criteria must list score levels")
            if any("description" in level and not isinstance(level["description"], str) for level in levels):
                raise ValueError(f"Decisions servers require text descriptions in questions.{name}.criteria")
            item.update(type="score", levels=levels)
        else:
            raise ValueError(f"unsupported comparison question type: {kind}")
        questions.append(item)
    source = body.get("state", "")
    media = body.get("media", [])
    if media:
        parts = [{"type": "input_text", "text": source}]
        for item in media:
            value = item["data"]
            if not value.startswith("data:image/"):
                try:
                    raw = base64.b64decode(value[:16], validate=True)
                except ValueError as exc:
                    raise ValueError("Decisions servers require a base64 image") from exc
                mime = (
                    "image/png"
                    if raw.startswith(b"\x89PNG\r\n\x1a\n")
                    else "image/jpeg"
                    if raw.startswith(b"\xff\xd8\xff")
                    else "image/gif"
                    if raw.startswith((b"GIF87a", b"GIF89a"))
                    else "image/webp"
                    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"
                    else None
                )
                if mime is None:
                    raise ValueError("Decisions servers require a recognized image format")
                value = f"data:{mime};base64,{value}"
            parts.append({"type": "input_image", "image_url": value})
        source = [{"role": "user", "content": parts}]
    result = {"model": body.get("model"), "input": source, "questions": questions}
    decision_body(result)  # share the Decisions boundary's validation
    return result


def decisions_to_systemone(response, original):
    """Convert Decisions answers using the same names and score keys used by decision_body."""
    _, spec, values = decision_body(systemone_to_decisions({**original, "media": []}))
    answers = {}
    by_name = {answer.get("name"): answer for answer in response["answers"]}
    for name, kind, key in spec:
        answer = by_name[name]
        if kind == "predicate":
            probability = answer["probability"]
            answers[key] = {
                "type": "noul",
                "noul": probability,
                "probabilities": {"true": probability, "false": 1 - probability},
                "confidence": max(probability, 1 - probability),
            }
        elif kind == "choice":
            criteria = original["questions"][key].get("criteria")
            hidden = original["questions"][key].get("option_keys") == "hide" and isinstance(criteria, dict)
            reverse = {value: name for name, value in criteria.items()} if hidden else {}

            def choice_key(value, reverse=reverse, hidden=hidden):
                return reverse[value] if hidden else str(value).lower() if isinstance(value, bool) else str(value)

            probabilities = {choice_key(x["value"]): x["probability"] for x in answer["probabilities"]}
            choice = answer.get("choice")
            answers[key] = {
                "type": "choice",
                "choice": choice_key(choice) if choice is not None else None,
                "probabilities": probabilities,
                "confidence": answer.get("confidence"),
            }
        else:
            labels = dict(zip(values[key]["labels"], values[key]["keys"], strict=True))
            probabilities = {labels[x["label"]]: x["probability"] for x in answer["probabilities"]}
            answers[key] = {
                "type": "score",
                "score": answer.get("score"),
                "probabilities": probabilities,
                "confidence": answer.get("confidence"),
            }
    return {"model": response.get("model"), "answers": answers, "usage": response.get("usage", {})}
