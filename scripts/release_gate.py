"""Run and publish commit-bound local release evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from basal_ui import engine

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("cpu", "mlx", "cuda")
NATIVE = "tests/e2e/test_release_gate.py::test_release_profile_inference"
ATTACHED = "tests/e2e/test_release_gate.py::test_attached_model_real_lifecycle"
FINETUNE = "tests/e2e/test_release_gate.py::test_finetune_real_private_lifecycle"
MANDATORY_E2E = {NATIVE, ATTACHED, FINETUNE}
WAIVABLE = {
    "tests/e2e/test_calibration.py::test_conformal_and_kept_thresholds_on_real_model",
    "tests/e2e/test_experimental.py::test_a_thinking_model_reasons_before_hard_decisions",
    "tests/e2e/test_experimental.py::test_early_exit_levels_on_a_fast_exit_model",
}
MARKER = "basal-ui-release-gate-v1"
# shortcut: 60 KiB receipt limit, artifact receipts if E2E evidence outgrows the comment
MAX_RECEIPT = 60 * 1024
CONTEXT = "release/e2e/{}"


def _fail(message):
    raise ValueError(message)


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        _fail(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _clean():
    return not _git("status", "--porcelain", "--untracked-files=all")


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        _fail(f"cannot read JSON {path}: {exc}")


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _engine_identity():
    status = engine.status()
    if status["version"] != engine.PINNED_RELEASE or status["commit"] is not None or status["experimental"]:
        _fail(f"release gate requires pinned Engine {engine.PINNED_RELEASE}; found {status}")
    if os.environ.get(engine.UNCHECKED_ENV) == "1":
        _fail(f"{engine.UNCHECKED_ENV}=1 is forbidden")
    return engine.PINNED_RELEASE


def _outside_checkout(path):
    resolved = Path(path).resolve()
    if resolved == ROOT or ROOT in resolved.parents:
        _fail(f"output must be outside checkout: {resolved}")
    return resolved


def _proof(path, profile):
    proof = _json(path)
    return _validate_proof(proof, profile)


def _validate_proof(proof, profile):
    if not isinstance(proof, dict):
        _fail("native proof must be a JSON object")
    expected = {"cpu": ("eager", "cpu"), "mlx": ("mlx", "mlx"), "cuda": ("eager", "cuda")}[profile]
    if (proof.get("profile"), proof.get("mode"), proof.get("device")) != (profile, *expected):
        _fail(f"native proof does not match {profile} profile")
    if not isinstance(proof.get("model"), str) or not proof["model"].strip():
        _fail("native proof needs a model")
    if not isinstance(proof.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", proof["revision"]):
        _fail("native proof needs the 40-character snapshot revision")
    if type(proof.get("decisions")) is not int or proof["decisions"] < 1:
        _fail("native proof needs at least one real Decision")
    if proof.get("child_processes_after_shutdown") != []:
        _fail("native proof reports a surviving child process")
    return proof


def _waivers(path):
    if not path:
        return {}
    data = _json(path)
    if not isinstance(data, dict) or set(data) - WAIVABLE:
        _fail("waivers must map only explicitly permitted E2E node IDs to nonempty reasons")
    if any(not isinstance(reason, str) or not reason.strip() for reason in data.values()):
        _fail("every waiver needs a nonempty reason")
    return data


def pytest_collection_finish(session):
    path = os.environ.get("BASAL_UI_RELEASE_COLLECTION")
    if path:
        _write_json(path, [item.nodeid for item in session.items])


def _nodeid(classname, name):
    module = classname.replace(".", "/")
    if not module.endswith(".py"):
        module += ".py"
    return f"{module}::{name}"


def _junit(path, collection_path):
    try:
        root = ET.parse(path).getroot()
        collected = _json(collection_path)
    except (OSError, ET.ParseError, ValueError) as exc:
        _fail(f"invalid or missing pytest evidence: {exc}")
    if (
        not isinstance(collected, list)
        or not collected
        or any(not isinstance(node, str) for node in collected)
        or len(collected) != len(set(collected))
    ):
        _fail("pytest collection evidence is empty or duplicated")
    cases = {}
    for case in root.iter("testcase"):
        node = _nodeid(case.get("classname", ""), case.get("name", ""))
        if node not in collected:
            module = case.get("classname", "").split(".")[-1]
            suffix = f"/{module}.py::{case.get('name', '')}"
            matches = [candidate for candidate in collected if candidate.endswith(suffix)]
            if len(matches) == 1:
                node = matches[0]
        if not case.get("name") or node in cases:
            _fail("JUnit contains an unnamed or duplicate testcase")
        failures = case.findall("failure") + case.findall("error")
        skipped = case.findall("skipped")
        if len(failures) > 1 or len(skipped) > 1 or (failures and skipped):
            _fail(f"JUnit has malformed outcome for {node}")
        if failures:
            outcome, detail = "FAIL", (failures[0].get("message") or failures[0].text or "failure").strip()
        elif skipped:
            detail = skipped[0].get("message")
            if not detail or not detail.strip():
                detail = skipped[0].text
            if not detail or not detail.strip():
                _fail(f"JUnit skip has no reason for {node}")
            outcome = "SKIP"
        else:
            outcome, detail = "PASS", ""
        cases[node] = {"outcome": outcome, **({"reason": detail} if detail else {})}
    if not cases or set(cases) != set(collected):
        _fail("JUnit cases do not exactly match pytest collection evidence")
    return cases


def _counts(cases):
    return {
        outcome.lower(): sum(case["outcome"] == outcome for case in cases.values())
        for outcome in ("PASS", "SKIP", "FAIL")
    }


def validate_report(report, repo=None, commit=None, tree=None):
    """Validate consumer-visible report identity, complete suites, skips and native evidence."""
    if not isinstance(report, dict) or report.get("schema") != 1:
        _fail("unsupported release report")
    if repo is not None and report.get("repo") != repo:
        _fail("report repository does not match")
    if commit is not None and report.get("commit") != commit:
        _fail("report commit does not match")
    if tree is not None and report.get("tree") != tree:
        _fail("report tree does not match GitHub commit metadata")
    if report.get("engine") != engine.PINNED_RELEASE or report.get("profile") not in PROFILES:
        _fail("report Engine or profile is invalid")
    if not all(isinstance(report.get(key), str) and report[key].strip() for key in ("python", "platform")):
        _fail("report must record Python and platform")
    for field in ("commit", "tree"):
        if not re.fullmatch(r"[0-9a-f]{40}", str(report.get(field, ""))):
            _fail(f"report {field} must be a full SHA")
    suites = report.get("suites")
    result = report.get("result")
    if result not in ("PASS", "FAIL"):
        _fail("report result is invalid")
    if not isinstance(suites, dict) or set(suites) != {"unit", "e2e"}:
        _fail("report must contain complete unit and E2E suites")
    unit = suites["unit"]
    compact_unit = isinstance(unit, dict) and set(unit) in ({"counts", "sha256"}, {"counts", "sha256", "error"})
    if compact_unit:
        counts = unit["counts"]
        error = unit.get("error")
        if (
            not isinstance(counts, dict)
            or set(counts) != {"pass", "skip", "fail"}
            or any(type(count) is not int or count < 0 for count in counts.values())
            or (sum(counts.values()) < 1 and (result != "FAIL" or not isinstance(error, str) or not error.strip()))
            or (result == "PASS" and counts["fail"] != 0)
            or (result == "PASS" and error is not None)
            or (error is not None and (result != "FAIL" or not isinstance(error, str) or not error.strip()))
            or not re.fullmatch(r"[0-9a-f]{64}", str(unit.get("sha256", "")))
        ):
            _fail("compact unit receipt needs nonempty counts and a SHA-256 case digest")
    for name, suite in suites.items():
        if name == "unit" and compact_unit:
            continue
        incomplete = (
            result == "FAIL"
            and isinstance(suite, dict)
            and isinstance(suite.get("error"), str)
            and bool(suite["error"].strip())
            and suite.get("cases") == {}
            and suite.get("counts") == {"pass": 0, "skip": 0, "fail": 0}
        )
        if incomplete:
            continue
        if isinstance(suite, dict) and "error" in suite:
            _fail("suite errors require an explicitly failed, empty suite")
        if not isinstance(suite, dict) or not isinstance(suite.get("cases"), dict) or not suite["cases"]:
            _fail("suite evidence is empty or malformed")
        allowed = ("PASS", "SKIP", "FAIL") if result == "FAIL" else ("PASS", "SKIP")
        if any(not isinstance(value, dict) or value.get("outcome") not in allowed for value in suite["cases"].values()):
            _fail("suite contains a failure or malformed testcase")
        if suite.get("counts") != _counts(suite["cases"]):
            _fail("suite outcome counts do not match testcase evidence")
    e2e = suites["e2e"]["cases"]
    if result == "PASS" and not set(e2e) >= MANDATORY_E2E:
        _fail("successful E2E collection is missing a mandatory release lifecycle test")
    if result == "PASS" and e2e.get(NATIVE, {}).get("outcome") != "PASS":
        _fail("native release profile test must pass")
    waivers = report.get("waivers", {})
    if (
        not isinstance(waivers, dict)
        or set(waivers) - WAIVABLE
        or any(not isinstance(x, str) or not x.strip() for x in waivers.values())
    ):
        _fail("report has invalid E2E waivers")
    for suite in suites.values():
        for case in suite.get("cases", {}).values():
            if case["outcome"] == "SKIP":
                reason = case.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    _fail("every skipped testcase needs a reason")
    proof = report.get("native_proof")
    if result == "PASS" and not isinstance(proof, dict):
        _fail("report has no native hardware proof")
    profile = report["profile"]
    if proof is not None:
        _validate_proof(proof, profile)
    commands = report.get("commands")
    if (
        not isinstance(commands, list)
        or len(commands) != 5
        or any(not isinstance(c, dict) or type(c.get("returncode")) is not int for c in commands)
    ):
        _fail("report must contain all five release command results")
    if result == "PASS" and any(c["returncode"] != 0 for c in commands):
        _fail("successful report contains a failed release command")
    if result == "FAIL" and not report.get("failure"):
        _fail("failed report needs a failure reason")
    package = report.get("package")
    if result == "PASS" and (not isinstance(package, dict) or package.get("status") != "passed"):
        _fail("successful report has no successful package smoke receipt")
    return report


def _receipt_payload(report):
    keys = (
        "schema",
        "repo",
        "commit",
        "tree",
        "engine",
        "profile",
        "python",
        "platform",
        "suites",
        "waivers",
        "native_proof",
        "commands",
        "package",
        "result",
    )
    receipt = {key: report[key] for key in keys}
    unit = report["suites"]["unit"]
    digest = hashlib.sha256(json.dumps(unit["cases"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    receipt["suites"] = {
        "unit": {"counts": unit["counts"], "sha256": digest},
        "e2e": report["suites"]["e2e"],
    }
    if unit.get("error"):
        receipt["suites"]["unit"]["error"] = unit["error"]
    for key in ("proof_error", "package_error"):
        if report.get(key):
            receipt[key] = report[key]
    if report["result"] == "FAIL":
        receipt["failure"] = report["failure"]
    return receipt


def _run_command(args, env, log):
    try:
        result = subprocess.run(args, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output, code = result.stdout, result.returncode
    except OSError as exc:
        output, code = str(exc), 127
    Path(log).write_text(output)
    return {"command": args, "returncode": code, "log": Path(log).name}


def run_gate(profile, output, waiver_file=None):
    if profile not in PROFILES:
        _fail("profile must be cpu, mlx, or cuda")
    output = _outside_checkout(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        _fail(f"output must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    output.chmod(0o700)
    if not _clean():
        _fail("release gate requires a clean checkout")
    commit, tree, pinned = _git("rev-parse", "HEAD"), _git("rev-parse", "HEAD^{tree}"), _engine_identity()
    waivers = _waivers(waiver_file)
    if os.environ.get("PYTEST_ADDOPTS", "").strip():
        _fail("PYTEST_ADDOPTS is forbidden for release qualification")
    report = {
        "schema": 1,
        "repo": _repo_slug(_git("remote", "get-url", "origin")),
        "commit": commit,
        "tree": tree,
        "engine": pinned,
        "profile": profile,
        "python": sys.version,
        "platform": platform.platform(),
        "suites": {},
        "waivers": waivers,
        "commands": [],
    }
    proof_path = output / "native.json"
    env = os.environ.copy()
    env.update(
        {
            "BASAL_E2E": "1",
            "BASAL_E2E_DOWNLOAD": "0",
            "BASAL_UI_RELEASE_PROFILE": profile,
            "BASAL_UI_RELEASE_PROOF": str(proof_path),
            "BASAL_UI_CONFIG": str(output / "settings.json"),
        }
    )
    env.pop("PYTEST_ADDOPTS", None)
    cmds = [
        ["uv", "run", "--no-sync", "ruff", "check", "."],
        ["uv", "run", "--no-sync", "ruff", "format", "--check", "."],
    ]
    commands = []
    for i, cmd in enumerate(cmds):
        commands.append(_run_command(cmd, env, output / f"lint-{i}.log"))
    for suite, target in (("unit", ["tests", "--ignore=tests/e2e"]), ("e2e", ["tests/e2e"])):
        collected, junit = output / f"{suite}-collection.json", output / f"{suite}.xml"
        suite_env = env.copy()
        suite_env["BASAL_UI_RELEASE_COLLECTION"] = str(collected)
        cmd = [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "pytest",
            "-q",
            "-p",
            "scripts.release_gate",
            f"--junitxml={junit}",
            *target,
        ]
        entry = _run_command(cmd, suite_env, output / f"{suite}.log")
        commands.append(entry)
        try:
            cases = _junit(junit, collected)
            report["suites"][suite] = {"cases": cases, "counts": _counts(cases)}
        except ValueError as exc:
            report["suites"][suite] = {
                "error": str(exc),
                "cases": {},
                "counts": {"pass": 0, "skip": 0, "fail": 0},
            }
    package_dist = output / "dist"
    package_report = output / "package.json"
    cmd = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "scripts/package_smoke.py",
        "--dist",
        str(package_dist),
        "--report",
        str(package_report),
    ]
    commands.append(_run_command(cmd, env, output / "package.log"))
    report["commands"] = commands
    try:
        report["native_proof"] = _proof(proof_path, profile) if proof_path.exists() else None
    except ValueError as exc:
        report["native_proof"], report["proof_error"] = None, str(exc)
    try:
        report["package"] = _json(package_report) if package_report.exists() else None
    except ValueError as exc:
        report["package"], report["package_error"] = None, str(exc)
    report["result"] = "PASS"
    try:
        validate_report(report)
        if any(command["returncode"] for command in commands):
            _fail("one or more release commands failed")
    except ValueError as exc:
        report["result"], report["failure"] = "FAIL", str(exc)
    if not _clean():
        report["result"], report["failure"] = "FAIL", "checkout changed during release gate"
    if _git("rev-parse", "HEAD") != commit or _git("rev-parse", "HEAD^{tree}") != tree:
        report["result"], report["failure"] = "FAIL", "commit or tree changed during release gate"
    _write_json(output / "report.json", report)
    return report["result"] == "PASS"


def _gh(repo, endpoint, method="GET", data=None):
    args = ["gh", "api", endpoint]
    if method != "GET":
        args += ["--method", method]
    if data is not None:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as stream:
            json.dump(data, stream)
            path = stream.name
        args += ["--input", path]
    try:
        result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    finally:
        if data is not None:
            Path(path).unlink(missing_ok=True)
    if result.returncode:
        _fail(f"GitHub API request failed: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout) if result.stdout else None
    except json.JSONDecodeError:
        _fail("GitHub returned malformed JSON")


def _repo_slug(url):
    match = re.search(r"github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?/?$", url)
    if not match:
        _fail("origin must be a GitHub repository")
    return match.group(1)


def _all_pages(repo, endpoint):
    items, page = [], 1
    separator = "&" if "?" in endpoint else "?"
    while True:
        part = _gh(repo, f"{endpoint}{separator}per_page=100&page={page}")
        if not isinstance(part, list):
            _fail("GitHub returned a non-list page")
        items.extend(part)
        if len(part) < 100:
            return items
        page += 1


def _issues_block(repo):
    issues = _all_pages(repo, f"repos/{repo}/issues?state=open&labels=release-blocker")
    if any("pull_request" not in item for item in issues):
        _fail("open release-blocker issue prevents publication")


def submit(report_path, repo):
    data = _json(report_path)
    validate_report(data, repo=repo)
    if not _clean() or _git("rev-parse", "HEAD") != data["commit"] or _git("rev-parse", "HEAD^{tree}") != data["tree"]:
        _fail("checkout is dirty or no longer matches report commit/tree")
    if _repo_slug(_git("remote", "get-url", "origin")) != repo:
        _fail("repo argument differs from checkout origin")
    receipt = _receipt_payload(data)
    receipt_json = json.dumps(receipt, indent=2, sort_keys=True)
    encoded = receipt_json.encode()
    if len(encoded) > MAX_RECEIPT:
        _fail("release receipt exceeds 60 KiB")
    body = f"{MARKER}\n\n```json\n{receipt_json}\n```"
    comment = _gh(repo, f"repos/{repo}/commits/{data['commit']}/comments", "POST", {"body": body})
    if not isinstance(comment, dict) or not isinstance(comment.get("html_url"), str):
        _fail("GitHub did not return the commit comment URL")
    state = "success" if data["result"] == "PASS" else "failure"
    _gh(
        repo,
        f"repos/{repo}/statuses/{data['commit']}",
        "POST",
        {
            "state": state,
            "context": CONTEXT.format(data["profile"]),
            "description": f"Local {data['profile']} release gate {state}",
            "target_url": comment["html_url"],
        },
    )


def _receipt(comment):
    body = comment.get("body", "")
    match = re.search(re.escape(MARKER) + r"\s*```json\s*(\{.*?\})\s*```", body, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def _all_comments(repo, commit):
    return _all_pages(repo, f"repos/{repo}/commits/{commit}/comments")


def _latest_status(statuses, context):
    matches = [(i, status) for i, status in enumerate(statuses) if status.get("context") == context]
    return max(matches, key=lambda item: (item[1].get("created_at", ""), -item[0]))[1] if matches else None


def _validate_profiles(repo, commit, expected_tree=None):
    statuses = _all_pages(repo, f"repos/{repo}/commits/{commit}/statuses")
    comments = _all_comments(repo, commit)
    receipts = {}
    for profile in PROFILES:
        status = _latest_status(statuses, CONTEXT.format(profile))
        if not status or status.get("state") != "success":
            _fail(f"latest {profile} status is missing or not successful")
        target = status.get("target_url", "")
        match = re.fullmatch(rf"https://github\.com/{re.escape(repo)}/commit/{commit}#commitcomment-(\d+)", target)
        if not match:
            _fail("status target is not the expected same-repository commit comment")
        comment = next((c for c in comments if str(c.get("id")) == match.group(1)), None)
        if not comment or not comment.get("body", "").startswith(MARKER):
            _fail("status receipt comment is missing")
        login = status.get("creator", {}).get("login")
        if not login or comment.get("user", {}).get("login") != login:
            _fail("status creator and receipt author differ")
        receipt = _receipt(comment)
        validate_report(receipt, repo=repo, commit=commit, tree=expected_tree)
        if receipt.get("profile") != profile or receipt.get("result") != "PASS":
            _fail("receipt profile or result differs from status")
        receipts[profile] = receipt
    if len({receipt["tree"] for receipt in receipts.values()}) != 1:
        _fail("hardware profile receipts refer to different commit trees")
    collections, passed = [], set()
    for receipt in receipts.values():
        cases = receipt["suites"]["e2e"]["cases"]
        collections.append(set(cases))
        passed.update(node for node, value in cases.items() if value["outcome"] == "PASS")
    if any(nodes != collections[0] for nodes in collections[1:]):
        _fail("E2E collections differ between hardware profiles")
    missing = collections[0] - passed
    uncovered = [
        node
        for node in missing
        if node not in WAIVABLE
        or not any(
            receipt["suites"]["e2e"]["cases"][node]["outcome"] == "SKIP" and receipt["waivers"].get(node, "").strip()
            for receipt in receipts.values()
        )
    ]
    if uncovered:
        _fail(f"E2E cases never passed or explicitly waived: {', '.join(sorted(uncovered))}")
    return receipts


def _latest_run(runs):
    return max(
        runs,
        key=lambda run: (
            run.get("updated_at", ""),
            run.get("run_attempt", 0),
            run.get("created_at", ""),
            run.get("run_number", 0),
            run.get("id", 0),
        ),
    )


def _commit_tree(repo, commit):
    data = _gh(repo, f"repos/{repo}/commits/{commit}")
    if not isinstance(data, dict) or data.get("sha") != commit:
        _fail("GitHub returned metadata for a different commit")
    commit_data = data.get("commit")
    tree_data = commit_data.get("tree") if isinstance(commit_data, dict) else None
    tree = tree_data.get("sha") if isinstance(tree_data, dict) else None
    if not isinstance(tree, str) or not re.fullmatch(r"[0-9a-f]{40}", tree):
        _fail("GitHub commit metadata has no valid tree SHA")
    return tree


def verify(commit, repo, branch="main"):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        _fail("commit must be a full SHA")
    _issues_block(repo)
    tree = _commit_tree(repo, commit)
    endpoint = f"repos/{repo}/actions/workflows/release-ci.yml/runs?head_sha={commit}&branch={branch}&event=push"
    exact, page = [], 1
    while True:
        runs = _gh(repo, f"{endpoint}&per_page=100&page={page}")
        if not isinstance(runs, dict) or not isinstance(runs.get("workflow_runs"), list):
            _fail("GitHub returned malformed release-ci runs")
        part = runs.get("workflow_runs", [])
        exact.extend(
            run
            for run in part
            if run.get("head_sha") == commit and run.get("head_branch") == branch and run.get("event") == "push"
        )
        if len(part) < 100:
            break
        page += 1
    if not exact:
        _fail("no release-ci push run for exact commit and branch")
    latest = _latest_run(exact)
    if latest.get("status") != "completed" or latest.get("conclusion") != "success":
        _fail("latest exact release-ci run is not successful")
    _validate_profiles(repo, commit, expected_tree=tree)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--profile", required=True, choices=PROFILES)
    run.add_argument("--output", required=True)
    run.add_argument("--waivers")
    submit_parser = commands.add_parser("submit")
    submit_parser.add_argument("--report", required=True)
    submit_parser.add_argument("--repo", required=True)
    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--commit", required=True)
    verify_parser.add_argument("--repo", required=True)
    verify_parser.add_argument("--branch", choices=("stage", "main"), default="main")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return 0 if run_gate(args.profile, args.output, args.waivers) else 1
        if args.command == "submit":
            submit(args.report, args.repo)
        else:
            verify(args.commit, args.repo, args.branch)
        return 0
    except (ValueError, OSError, SystemExit) as exc:
        print(f"release gate: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
