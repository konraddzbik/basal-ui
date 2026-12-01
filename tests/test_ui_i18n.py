"""The Polish dictionary of basal-ui (basal_ui/static/i18n.js) against the strings the frontend passes to t() / tp()."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

STATIC = Path(__file__).parents[1] / "basal_ui/static"
JS_STRING = r"""(['"])((?:\\.|(?!\1).)*)\1"""  # a single- or double-quoted JS string literal
ROOT = Path(__file__).parents[1]
CODE_VALUE = re.compile(r"""(?:["']code["']\s*:\s*|\bcode\s*=\s*)(?:f)?["']([^"']+)["']""")
TP_CALL = re.compile(r"(?<![\w.$])tp\(")
NON_MESSAGE_CODES = {"idle_unload"}
MCP_FETCH_CODES = {
    "fetch_address_refused",
    "fetch_dns_error",
    "fetch_busy",
    "fetch_cancelled",
    "fetch_failed",
    "fetch_timeout",
}


def dictionary(name):
    """The `const <name> = {...};` object of i18n.js; duplicate keys are an error."""
    block = re.search(rf"^const {name} = \{{\n(.*?)^\}};", (STATIC / "i18n.js").read_text(), re.DOTALL | re.MULTILINE)
    entries = [line for line in block.group(1).splitlines() if not line.lstrip().startswith("//")]

    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key in {name}: {key}")
            result[key] = value
        return result

    return json.loads("{" + "\n".join(entries).rstrip().rstrip(",") + "}", object_pairs_hook=reject_duplicates)


def literals(pattern):
    """(file, key) of every literal first argument the frontend scripts pass to t( / tp(n, ."""
    out = []
    for f in sorted(STATIC.glob("*.js")):
        if f.name == "i18n.js":
            continue
        for m in re.finditer(pattern + JS_STRING, f.read_text()):
            out.append((f.name, re.sub(r"\\(.)", r"\1", m.group(2))))
    return out


def call_arguments(source, start):
    """Split a JavaScript call's arguments at top-level commas."""
    args = []
    arg_start = start
    depth = 0
    quote = None
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "'\"`":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            if char == ")" and depth == 0:
                args.append(source[arg_start:index].strip())
                return args
            depth -= 1
        elif char == "," and depth == 0:
            args.append(source[arg_start:index].strip())
            arg_start = index + 1
    raise AssertionError("unterminated tp() call")


def plural_calls():
    calls = []
    for path in sorted(STATIC.glob("*.js")):
        if path.name == "i18n.js":
            continue
        source = path.read_text()
        for match in TP_CALL.finditer(source):
            args = call_arguments(source, match.end())
            if len(args) < 3:
                continue
            one = re.fullmatch(rf"\s*{JS_STRING}\s*", args[1])
            other = re.fullmatch(rf"\s*{JS_STRING}\s*", args[2])
            if one and other:
                calls.append(
                    (
                        path.name,
                        re.sub(r"\\(.)", r"\1", one.group(2)),
                        re.sub(r"\\(.)", r"\1", other.group(2)),
                    )
                )
    return calls


def placeholders(text):
    return sorted(re.findall(r"\{(\w+)\}", text))


def test_every_t_key_in_the_frontend_has_a_polish_translation():
    pl = dictionary("PL")
    keys = literals(r"(?<![\w.$])t\(\s*")
    assert len(keys) > 300
    missing = sorted({f"{file}: {key}" for file, key in keys if key not in pl})
    assert not missing, "\n".join(missing)


def test_every_tp_key_has_three_polish_plural_forms():
    plural = dictionary("PL_PLURAL")
    pl = dictionary("PL")
    calls = plural_calls()
    assert calls
    missing = sorted({f"{file}: {one}" for file, one, _ in calls if one not in plural and one not in pl})
    assert not missing, "\n".join(missing)
    for file, one, other in calls:
        if one in plural:
            assert placeholders(other) == placeholders(one), f"{file}: {one} / {other}"
        else:
            assert other in pl, f"{file}: {other}"
    for key, forms in plural.items():
        assert len(forms) == 3, key
        assert all(placeholders(form) == placeholders(key) for form in forms), key


def test_plural_calls_use_singular_english_forms():
    exceptions = set()
    for file, one, other in plural_calls():
        if other.endswith("s"):
            assert one != other or (file, one, other) in exceptions, f"{file}: {one} / {other}"


def test_every_server_message_code_has_a_polish_code_translation():
    pl = dictionary("PL")
    codes = set()
    for path in sorted((ROOT / "basal_ui").glob("*.py")):
        codes.update(CODE_VALUE.findall(path.read_text()))
    codes.difference_update(NON_MESSAGE_CODES)
    missing = sorted(f"code:{code}" for code in codes if "{" not in code and f"code:{code}" not in pl)
    assert not missing, "\n".join(missing)

    fetch_codes = set(re.findall(r"""["'](fetch_[a-z_]+)["']""", (ROOT / "basal_ui/fetch.py").read_text()))
    missing_preset = sorted(f"code:preset_{code}" for code in fetch_codes if f"code:preset_{code}" not in pl)
    assert not missing_preset, "\n".join(missing_preset)
    missing_mcp = sorted(f"code:mcp_{code}" for code in MCP_FETCH_CODES if f"code:mcp_{code}" not in pl)
    assert not missing_mcp, "\n".join(missing_mcp)
    unexpected_mcp = sorted(
        key for key in pl if key.startswith("code:mcp_fetch_") and key.removeprefix("code:mcp_") not in MCP_FETCH_CODES
    )
    assert not unexpected_mcp, "\n".join(unexpected_mcp)


def test_singular_plural_copy_formats_english_and_polish_counts():
    source = (STATIC / "i18n.js").read_text()
    assert "Number(n) === 1 ? one : other" in source
    assert "forms[plForm(Number(n))]" in source

    plural = dictionary("PL_PLURAL")
    expected = {
        "{n} request": ("{n} żądanie", "{n} żądania", "{n} żądań"),
        "{n} error": ("{n} błąd", "{n} błędy", "{n} błędów"),
        "{n} item": ("{n} element", "{n} elementy", "{n} elementów"),
        "{n} decision": ("{n} decyzja", "{n} decyzje", "{n} decyzji"),
    }
    rendered = {
        "{n} request": ("0 żądań", "1 żądanie", "2 żądania", "5 żądań"),
        "{n} error": ("0 błędów", "1 błąd", "2 błędy", "5 błędów"),
        "{n} item": ("0 elementów", "1 element", "2 elementy", "5 elementów"),
        "{n} decision": ("0 decyzji", "1 decyzja", "2 decyzje", "5 decyzji"),
    }
    for key, forms in expected.items():
        assert plural[key] == list(forms)
        assert (
            tuple(forms[index].replace("{n}", str(n)) for n, index in ((0, 2), (1, 0), (2, 1), (5, 2))) == rendered[key]
        )


def test_polish_translations_keep_placeholders_and_are_safe_in_html():
    forbidden = set('<>&"')
    for key, value in dictionary("PL").items():
        if not key.startswith("code:") and not re.search(r"<(?:model|stem)>", key):
            assert placeholders(value) == placeholders(key), key
        assert value.strip(), key
        assert not forbidden & set(value), key
    for key, forms in dictionary("PL_PLURAL").items():
        assert all(form.strip() and not forbidden & set(form) for form in forms), key


def test_request_code_error_names_stay_literal():
    source = (STATIC / "request-code.js").read_text()
    assert "refuse([`state (${t('structured')})`])" in source
    assert "refuse([`detail (${t('other than default')})`])" in source
    assert "refuse([`media (${t('audio or invalid')})`])" in source


def test_attached_calibration_metadata_error_has_a_polish_message():
    assert dictionary("PL")["code:attached_calibration_metadata"]


SAME_IN_POLISH = {  # names, code, paths and keys: translateStatic leaves them as they are
    "basal",
    "basal-viz",
    "API",
    "Python",
    "curl",
    "TypeSafe SDK",
    "OpenAI SDK",
    "LiteLLM",
    "Port",
    "System",
    "/v1/systemone",
    "docs/SERVING.md#inference-on-a-jsonl-file",
    '{"state", "question", "options", "gold"?}',
    "Alt + 0",
    "Alt + 1–9",
    "Ctrl/⌘ + Enter",
    "https://app.example.com",
    "~/basal-decisions.jsonl",
}


class StaticTexts(HTMLParser):
    """The text nodes and title / placeholder / aria-label values translateStatic looks up in index.html."""

    def __init__(self):
        super().__init__()
        self.texts, self.code = set(), 0

    def handle_starttag(self, tag, attrs):
        self.code += tag in ("script", "style")
        self.texts |= {v.strip() for k, v in attrs if k in ("title", "placeholder", "aria-label") and v and v.strip()}

    def handle_endtag(self, tag):
        self.code -= tag in ("script", "style")

    def handle_data(self, data):
        if not self.code and data.strip():
            self.texts.add(data.strip())


def test_every_static_text_of_the_page_has_a_polish_translation():
    page = StaticTexts()
    page.feed((STATIC / "index.html").read_text())
    assert len(page.texts) > 150
    pl = dictionary("PL")
    missing = sorted(t for t in page.texts - SAME_IN_POLISH if t not in pl and re.search(r"[A-Za-z]{2}", t))
    assert not missing, "\n".join(missing)
