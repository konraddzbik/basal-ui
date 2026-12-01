"""Theme token contrast guarantees for accessible status, controls, and focus rings."""

import colorsys
import re
from pathlib import Path

STATIC = Path(__file__).parents[1] / "basal_ui/static"
RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
VARIABLE = re.compile(r"(--[\w-]+):\s*([^;]+)")


def _rules():
    return [
        (selector.strip(), dict(VARIABLE.findall(body)))
        for source in (STATIC / "app.css", STATIC / "studio-shell.css")
        for selector, body in RULE.findall(source.read_text())
    ]


def _theme(skin, theme):
    variables = {}
    rules = _rules()
    for selector, values in rules:
        if selector == ":root":
            variables.update(values)
    selectors = []
    if theme == "dark":
        selectors.append(":root[data-theme=dark]")
    if skin == "orange":
        selectors.append(":root[data-skin=orange]")
    if skin == "orange" and theme == "dark":
        selectors.append(":root[data-theme=dark][data-skin=orange]")
    for selector, values in rules:
        if selector in selectors:
            variables.update(values)
    if variables.get("--focus-ring") == "var(--accent)":
        variables["--focus-ring"] = variables["--accent"]
    return variables


def _rgb(color):
    value = color.removeprefix("#")
    if len(value) == 3:
        value = "".join(component * 2 for component in value)
    assert len(value) == 6, color
    return tuple(int(value[index : index + 2], 16) / 255 for index in (0, 2, 4))


def _luminance(color):
    channels = [
        component / 12.92 if component <= 0.04045 else ((component + 0.055) / 1.055) ** 2.4 for component in _rgb(color)
    ]
    return sum(channel * weight for channel, weight in zip(channels, (0.2126, 0.7152, 0.0722), strict=True))


def _contrast(first, second):
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _hue(color):
    red, green, blue = _rgb(color)
    return colorsys.rgb_to_hsv(red, green, blue)[0] * 360


def test_theme_status_control_and_focus_pairs_meet_wcag_contrast():
    for skin in ("green", "orange"):
        for theme in ("light", "dark"):
            tokens = _theme(skin, theme)
            assert tokens["--green"] != tokens["--error"]
            hue_gap = abs(_hue(tokens["--green"]) - _hue(tokens["--error"]))
            assert min(hue_gap, 360 - hue_gap) >= 15
            assert _contrast(tokens["--green"], tokens["--green-light"]) >= 4.5
            assert _contrast(tokens["--error"], tokens["--error-light"]) >= 4.5
            for surface in (tokens["--paper"], tokens["--white"]):
                assert _contrast(tokens["--control-border"], surface) >= 3
                assert _contrast(tokens["--focus-ring"], surface) >= 3
